import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import {
  api,
  STAGES,
  STAGE_LABEL,
  STATUS_LABEL,
  type DocRow,
  type Health,
  type IndexStatus,
  type ProjectItem,
} from '../api'

const FMT_GROUP: Record<string, string> = {
  pdf: 'PDF', png: '图片', jpg: '图片', jpeg: '图片', docx: 'Word', doc: 'Word', pptx: 'PPT', ppt: 'PPT',
  xlsx: 'Excel', xls: 'Excel', csv: 'CSV', html: 'HTML', htm: 'HTML', mhtml: 'HTML', mht: 'HTML',
  md: 'MD', markdown: 'MD',
}

export function StageStrip({ doc, compact = false }: { doc: DocRow; compact?: boolean }) {
  return (
    <ol className={`stages ${compact ? 'compact' : ''}`} aria-label="处理阶段">
      {STAGES.map((s) => {
        const st = doc.stages?.[s]?.state || 'pending'
        return (
          <li key={s} className={`stage st-${st}`} title={`${STAGE_LABEL[s]}：${doc.stages?.[s]?.info || st}`}>
            <span className="stage-bar" />
            {!compact && <span className="stage-name">{STAGE_LABEL[s]}</span>}
          </li>
        )
      })}
    </ol>
  )
}

function statusTag(d: DocRow) {
  const s = d.running ? 'running' : d.status
  const cls = s === 'done' ? 'ok' : s === 'warn' ? 'warn' : s === 'failed' ? 'fail' : 'run'
  return <span className={`tag ${cls}`}>{STATUS_LABEL[s] || s}</span>
}

const PUB: Record<string, { label: string; cls: string; tip: string }> = {
  passed: { label: '已通过', cls: 'ok', tip: '完整度达到 95%' },
  needs_review: { label: '待复核', cls: 'warn', tip: '完整度低于 95%：已照常发布，请在看板里核对缺失内容' },
  unmeasured: { label: '未测', cls: 'muted', tip: '扫描件或图片没有独立的文本参照，无法自动计算完整度，请对照原文页面确认' },
}

const PAGE_SIZE = 20

function buildPageItems(current: number, total: number): Array<number | 'ellipsis'> {
  if (total <= 7) {
    return Array.from({ length: total }, (_, i) => i + 1)
  }
  const items: Array<number | 'ellipsis'> = [1]
  const start = Math.max(2, current - 1)
  const end = Math.min(total - 1, current + 1)
  if (start > 2) items.push('ellipsis')
  for (let p = start; p <= end; p++) items.push(p)
  if (end < total - 1) items.push('ellipsis')
  items.push(total)
  return items
}

export default function Library({ health }: { health: Health | null }) {
  const [sp, setSp] = useSearchParams()
  const activeProj = sp.get('project') || 'all'
  const rawPageParam = Number.parseInt(sp.get('page') || '1', 10)
  const rawPage = Number.isFinite(rawPageParam) && rawPageParam >= 1 ? rawPageParam : 1

  const [projects, setProjects] = useState<ProjectItem[]>([])
  const [allDocs, setAllDocs] = useState<DocRow[] | null>(null)
  const [idxStatus, setIdxStatus] = useState<IndexStatus | null>(null)
  const [fileFilter, setFileFilter] = useState('')

  const [uploadProjIds, setUploadProjIds] = useState<string[]>(activeProj !== 'all' ? [activeProj] : ['default'])
  const [creatingProj, setCreatingProj] = useState(false)
  const [newProjName, setNewProjName] = useState('')
  const [editingPop, setEditingPop] = useState<{
    docId: string
    left: number
    top?: number
    bottom?: number
  } | null>(null)
  const popRef = useRef<HTMLDivElement>(null)

  const [quickQ, setQuickQ] = useState('')
  const [dir, setDir] = useState('')
  const [msg, setMsg] = useState<{ text: string; err?: boolean } | null>(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const nav = useNavigate()

  const load = useCallback(() => {
    api.projects().then(setProjects).catch(() => {})
    api.docs().then(setAllDocs).catch((e) => setMsg({ text: e.message, err: true }))
    api.indexStatus().then(setIdxStatus).catch(() => {})
  }, [])

  useEffect(() => {
    load()
  }, [load])

  // 切换顶部项目视图时，同步默认导入目标项目
  useEffect(() => {
    if (activeProj !== 'all') {
      setUploadProjIds([activeProj])
    } else if (uploadProjIds.length === 0) {
      setUploadProjIds(['default'])
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeProj])

  const active = allDocs?.some((d) => d.running || d.status === 'queued' || d.status === 'running') || idxStatus?.rebuilding
  useEffect(() => {
    if (!active) return
    const t = setInterval(load, 2000)
    return () => clearInterval(t)
  }, [active, load])

  // 点击浮层外部、按下 Esc 或页面滚动时自动关闭项目选择浮层
  useEffect(() => {
    if (!editingPop) return
    const onPointerDown = (e: PointerEvent) => {
      if (popRef.current?.contains(e.target as Node)) return
      if ((e.target as HTMLElement)?.closest?.('[data-proj-trigger="1"]')) return
      setEditingPop(null)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setEditingPop(null)
    }
    const onScrollOrResize = (e: Event) => {
      if (popRef.current && e.target instanceof Node && popRef.current.contains(e.target)) return
      setEditingPop(null)
    }
    window.addEventListener('pointerdown', onPointerDown)
    window.addEventListener('keydown', onKey)
    window.addEventListener('scroll', onScrollOrResize, true)
    window.addEventListener('resize', onScrollOrResize)
    return () => {
      window.removeEventListener('pointerdown', onPointerDown)
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('scroll', onScrollOrResize, true)
      window.removeEventListener('resize', onScrollOrResize)
    }
  }, [editingPop])

  function openProjectPopover(docId: string, btnEl: HTMLElement) {
    if (editingPop?.docId === docId) {
      setEditingPop(null)
      return
    }
    const cellWrap = btnEl.closest('.proj-tags-wrap') || btnEl
    const r = cellWrap.getBoundingClientRect()
    const estHeight = Math.min(280, 56 + projects.length * 30)
    const spaceBelow = window.innerHeight - r.bottom
    const openUp = spaceBelow < estHeight + 16 && r.top > estHeight
    const left = Math.max(12, Math.min(r.left, window.innerWidth - 240))
    setEditingPop(
      openUp
        ? { docId, left, bottom: window.innerHeight - r.top + 6 }
        : { docId, left, top: r.bottom + 6 },
    )
  }

  const libHeadRef = useRef<HTMLDivElement>(null)

  const updateViewParams = useCallback(
    (nextProj: string, nextPage: number, replace = false) => {
      const next = new URLSearchParams()
      if (nextProj && nextProj !== 'all') next.set('project', nextProj)
      if (nextPage > 1) next.set('page', String(nextPage))
      setSp(next, { replace })
    },
    [setSp],
  )

  const docs =
    allDocs === null
      ? null
      : activeProj === 'all'
        ? allDocs
        : allDocs.filter((d) => (d.project_ids || ['default']).includes(activeProj))

  const filterNorm = fileFilter.trim().toLowerCase()
  const filteredDocs =
    docs === null
      ? null
      : !filterNorm
        ? docs
        : docs.filter((d) => {
            const fname = d.file_name.toLowerCase()
            const title = (d.summary?.title || '').toLowerCase()
            const ftype = (FMT_GROUP[d.file_type] || d.file_type || '').toLowerCase()
            return fname.includes(filterNorm) || title.includes(filterNorm) || ftype.includes(filterNorm)
          })

  const totalFiltered = filteredDocs?.length ?? 0
  const totalPages = Math.max(1, Math.ceil(totalFiltered / PAGE_SIZE))
  const safePage = Math.min(rawPage, totalPages)
  const pageStart = (safePage - 1) * PAGE_SIZE
  const pageDocs = filteredDocs ? filteredDocs.slice(pageStart, pageStart + PAGE_SIZE) : null

  // 当尾页最后一个文件被删除/移出当前项目或筛选缩小总页数时，自动回退页码避免空页
  useEffect(() => {
    if (filteredDocs !== null && rawPage > totalPages) {
      updateViewParams(activeProj, totalPages, true)
    }
  }, [filteredDocs, rawPage, totalPages, activeProj, updateViewParams])

  function goToPage(targetPage: number) {
    const clamped = Math.max(1, Math.min(totalPages, targetPage))
    setEditingPop(null)
    updateViewParams(activeProj, clamped)
    libHeadRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }

  function docBoardHref(docId: string) {
    const q = new URLSearchParams()
    if (activeProj !== 'all') q.set('from_proj', activeProj)
    if (safePage > 1) q.set('from_page', String(safePage))
    const qs = q.toString()
    return qs ? `/doc/${docId}?${qs}` : `/doc/${docId}`
  }

  const activeProjItem = projects.find((p) => p.project_id === activeProj) || null

  function toggleUploadProj(pid: string) {
    setUploadProjIds((cur) => {
      if (cur.includes(pid)) {
        const next = cur.filter((x) => x !== pid)
        return next.length ? next : ['default']
      }
      return [...cur, pid]
    })
  }

  async function handleCreateProject(e: React.FormEvent) {
    e.preventDefault()
    if (!newProjName.trim()) return
    try {
      const p = await api.createProject(newProjName.trim())
      setNewProjName('')
      setCreatingProj(false)
      await load()
      setSp({ project: p.project_id })
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    }
  }

  async function handleRenameProject() {
    if (!activeProjItem || activeProjItem.project_id === 'default') return
    const next = prompt('修改项目名称：', activeProjItem.name)
    if (!next || next.trim() === activeProjItem.name) return
    try {
      await api.updateProject(activeProjItem.project_id, { name: next.trim() })
      load()
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    }
  }

  async function handleDeleteProject() {
    if (!activeProjItem || activeProjItem.project_id === 'default') return
    if (
      !confirm(
        `确定删除项目「${activeProjItem.name}」吗？\n删除后原文件不会被删，仅属于该项目的文件将自动归回「默认项目」。`,
      )
    )
      return
    try {
      await api.deleteProject(activeProjItem.project_id)
      setSp({})
      load()
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    }
  }

  async function toggleDocProject(doc: DocRow, pid: string) {
    const cur = doc.project_ids || ['default']
    let next = cur.includes(pid) ? cur.filter((x) => x !== pid) : [...cur, pid]
    if (!next.length) next = ['default']
    try {
      await api.setDocProjects(doc.doc_id, next)
      load()
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    }
  }

  async function upload(files: File[]) {
    if (!files.length) return
    setBusy(true)
    try {
      const r = await api.upload(files, uploadProjIds)
      const bad = r.filter((x) => x.error)
      const same = r.filter((x) => x.unchanged).length
      const projNames = projects.filter((p) => uploadProjIds.includes(p.project_id)).map((p) => p.name).join('、') || '默认项目'
      setMsg({
        text: `已导入 ${r.length - bad.length} 个文件至「${projNames}」${same ? `（其中 ${same} 个内容相同，已直接共享挂载已有结果）` : ''}${bad.length ? `；${bad.map((b) => `${b.file}：${b.error}`).join('；')}` : ''}`,
        err: bad.length > 0,
      })
      load()
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    } finally {
      setBusy(false)
    }
  }

  async function scan() {
    if (!dir.trim()) return
    setBusy(true)
    try {
      const r = await api.scan(dir.trim(), uploadProjIds)
      const bad = r.filter((x: any) => x.error)
      const same = r.filter((x) => x.unchanged).length
      const ok = r.length - bad.length
      setMsg({
        text: !r.length
          ? '这个目录里没有支持的文件'
          : `扫描到 ${r.length} 个支持的文件：${ok - same} 个加入处理队列${same ? `，${same} 个直接挂载已有结果` : ''}${bad.length ? `；${bad.length} 个无法读取` : ''}`,
        err: bad.length > 0,
      })
      load()
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    } finally {
      setBusy(false)
    }
  }

  async function act(fn: () => Promise<unknown>) {
    try {
      await fn()
      load()
    } catch (e: any) {
      setMsg({ text: e.message, err: true })
    }
  }

  const totals = (docs || []).reduce(
    (a, d) => {
      a.chunks += d.summary?.chunks || 0
      a.gaps += (d.summary?.uncovered || 0) + (d.summary?.needs_left || 0)
      return a
    },
    { chunks: 0, gaps: 0 },
  )

  const editingDoc = editingPop ? (allDocs || []).find((x) => x.doc_id === editingPop.docId) || null : null

  return (
    <div className="page">
      {/* 顶部项目导航与管理栏 */}
      <section className="proj-bar card">
        <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
          <span className="hint" style={{ fontWeight: 600 }}>项目分组：</span>
          <button
            type="button"
            className={`proj-pill ${activeProj === 'all' ? 'on' : ''}`}
            onClick={() => {
              setEditingPop(null)
              updateViewParams('all', 1)
            }}
          >
            全部文件 <em>{allDocs?.length ?? 0}</em>
          </button>
          {projects.map((p) => (
            <button
              key={p.project_id}
              type="button"
              className={`proj-pill ${activeProj === p.project_id ? 'on' : ''}`}
              onClick={() => {
                setEditingPop(null)
                updateViewParams(p.project_id, 1)
              }}
              title={p.description || p.name}
            >
              {p.name} <em>{p.doc_count}</em>
            </button>
          ))}

          {!creatingProj ? (
            <button type="button" className="btn small" onClick={() => setCreatingProj(true)}>
              + 新建项目
            </button>
          ) : (
            <form className="row" style={{ gap: 6 }} onSubmit={handleCreateProject}>
              <input
                className="input"
                style={{ width: 160, height: 26, fontSize: 12.5 }}
                placeholder="输入新项目名称…"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                autoFocus
              />
              <button className="btn small primary" type="submit">创建</button>
              <button type="button" className="btn small ghost" onClick={() => { setCreatingProj(false); setNewProjName('') }}>
                取消
              </button>
            </form>
          )}

          {activeProjItem && activeProjItem.project_id !== 'default' && (
            <div className="row" style={{ marginLeft: 'auto', gap: 6 }}>
              <button type="button" className="btn small ghost" onClick={handleRenameProject}>
                重命名
              </button>
              <button type="button" className="btn small ghost danger" onClick={handleDeleteProject}>
                删除项目
              </button>
            </div>
          )}
        </div>
      </section>

      <section className="intake">
        <div
          className={`drop ${drag ? 'over' : ''}`}
          onDragOver={(e) => {
            e.preventDefault()
            setDrag(true)
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDrag(false)
            upload(Array.from(e.dataTransfer.files))
          }}
        >
          <div>
            <h1 className="intake-title">把文件放进知识库</h1>
            <p className="muted">
              上传文件后自动完成解析、DocTree、结构切分与项目分区索引。同一个文件可同时挂载到多个项目（M:N），不同项目检索与词频统计完全隔离。
            </p>
          </div>

          {projects.length > 0 && (
            <div className="upload-proj-selector">
              <span className="hint">导入归属项目（可多选）：</span>
              <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
                {projects.map((p) => {
                  const checked = uploadProjIds.includes(p.project_id)
                  return (
                    <button
                      key={p.project_id}
                      type="button"
                      className={`proj-chip ${checked ? 'checked' : ''}`}
                      onClick={() => toggleUploadProj(p.project_id)}
                    >
                      {checked ? '✓ ' : '+ '}{p.name}
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          <div className="row">
            <button className="btn primary" disabled={busy} onClick={() => fileRef.current?.click()}>
              选择文件
            </button>
            <span className="hint">或把文件拖到这里 · 支持 {health?.formats.join(' / ') || '…'}</span>
          </div>
          <input
            ref={fileRef}
            type="file"
            multiple
            hidden
            onChange={(e) => {
              upload(Array.from(e.target.files || []))
              e.target.value = ''
            }}
          />
        </div>
        <form
          className="scan"
          onSubmit={(e) => {
            e.preventDefault()
            scan()
          }}
        >
          <label className="field">
            <span>扫描本机目录（包含子目录）</span>
            <input
              className="input mono"
              placeholder={health?.platform?.toLowerCase().startsWith('win') ? 'C:\\Users\\你\\Documents\\资料' : '~/Documents/资料'}
              value={dir}
              onChange={(e) => setDir(e.target.value)}
            />
          </label>
          <button className="btn" disabled={busy || !dir.trim()}>
            扫描并导入至选中项目
          </button>
          <p className="hint">导入时将自动挂载至左侧勾选的项目；上传完成后也可在下方表格中随时增减所属项目（毫秒级生效，无需重解析）。</p>
        </form>
      </section>

      {msg && (
        <p className={msg.err ? 'err' : 'note'} role="status">
          {msg.text}
        </p>
      )}

      <form
        className="lib-quick-search"
        onSubmit={(e) => {
          e.preventDefault()
          const params = new URLSearchParams()
          if (quickQ.trim()) params.set('q', quickQ.trim())
          if (activeProj !== 'all') params.set('project', activeProj)
          const qs = params.toString()
          nav(qs ? `/search?${qs}` : '/search')
        }}
      >
        <input
          className="input"
          placeholder={
            activeProjItem
              ? `在项目「${activeProjItem.name}」的隔离范围内提问或检索型号、表格数值…`
              : '在全部项目的知识库中提问或检索型号、表格数值、图表内容…'
          }
          value={quickQ}
          onChange={(e) => setQuickQ(e.target.value)}
        />
        <button className="btn primary" type="submit">
          {activeProjItem ? `检索「${activeProjItem.name}」` : '知识检索'}
        </button>
      </form>

      <div className="lib-head" ref={libHeadRef}>
        <div className="row" style={{ gap: 10, flexWrap: 'wrap' }}>
          <h2 className="section-title" style={{ margin: 0 }}>
            {activeProjItem ? `项目「${activeProjItem.name}」的文件` : '全部文件'}
          </h2>
          {idxStatus && (() => {
            if (idxStatus.rebuilding) {
              return (
                <span className="tag run">
                  索引构建中（{idxStatus.progress.done}/{idxStatus.progress.total}）…
                </span>
              )
            }
            const isAll = activeProj === 'all'
            const pStat = isAll ? null : idxStatus.project_stats?.[activeProj]
            const idxDocs = isAll ? idxStatus.indexed_docs : (pStat?.indexed_docs ?? 0)
            const totDocs = isAll ? idxStatus.total_docs : (docs?.length ?? activeProjItem?.doc_count ?? 0)
            const idxChunks = isAll ? idxStatus.indexed_chunks : (pStat?.indexed_chunks ?? 0)
            const semOk = isAll ? idxStatus.semantic_complete : Boolean(pStat?.semantic_complete)
            return (
              <span className={`tag ${idxChunks > 0 ? (semOk ? 'ok' : 'warn') : 'muted'}`}>
                {isAll ? '全库索引' : '项目索引'}：{idxDocs}/{totDocs} 文件 · {idxChunks} 块
                {idxChunks > 0 ? (semOk ? '（全文+语义就绪）' : '（全文就绪）') : ''}
              </span>
            )
          })()}
        </div>
        <div className="row" style={{ gap: 10, flexWrap: 'wrap' }}>
          {docs && docs.length > 0 && (
            <div className="lib-filter-box">
              <input
                className="input lib-filter-input"
                placeholder="筛选文件名、标题或格式…"
                aria-label="筛选当前项目文件"
                value={fileFilter}
                onChange={(e) => {
                  setFileFilter(e.target.value)
                  if (rawPage > 1) updateViewParams(activeProj, 1, true)
                }}
              />
              {fileFilter && (
                <button
                  type="button"
                  className="lib-filter-clear"
                  title="清空筛选"
                  onClick={() => {
                    setFileFilter('')
                    if (rawPage > 1) updateViewParams(activeProj, 1, true)
                  }}
                >
                  ×
                </button>
              )}
            </div>
          )}
          {docs && docs.length > 0 && (
            <span className="muted">
              {filterNorm ? `匹配 ${totalFiltered}/${docs.length} 个文件` : `当前视图 ${docs.length} 个文件`}
              {totalPages > 1 ? `（第 ${safePage}/${totalPages} 页）` : ''}
              {' · '}{totals.chunks} 个 chunk
              {totals.gaps > 0 && <span className="tag gap" style={{ marginLeft: 8 }}>{totals.gaps} 处待检查</span>}
            </span>
          )}
          {allDocs && allDocs.length > 0 && (
            <button
              type="button"
              className="btn small"
              disabled={!!idxStatus?.rebuilding || !!active}
              onClick={() => act(() => api.rebuildIndex(false))}
              title="对知识库中所有已完成切分的文件重新构建全文与向量索引"
            >
              {idxStatus?.rebuilding ? '构建索引中…' : '重建索引'}
            </button>
          )}
        </div>
      </div>

      {docs === null ? (
        <p className="muted">正在读取…</p>
      ) : docs.length === 0 ? (
        <div className="empty">
          {activeProjItem ? `项目「${activeProjItem.name}」下还没有文件。可直接拖拽上传，或在「全部文件」视图中将已有文件勾选挂载至本项目。` : '还没有文件。上传文件或扫描一个目录开始。'}
        </div>
      ) : filteredDocs && filteredDocs.length === 0 ? (
        <div className="empty">
          没有匹配「{fileFilter.trim()}」的文件。
          <button
            type="button"
            className="btn small"
            style={{ marginLeft: 10 }}
            onClick={() => setFileFilter('')}
          >
            清空筛选
          </button>
        </div>
      ) : (
        <>
          <div className="table-wrap"><table className="doc-table">
            <thead>
              <tr>
                <th>文件</th>
                <th>所属项目</th>
                <th>状态</th>
                <th>处理进度</th>
                <th className="num">完整度</th>
                <th className="num">chunks</th>
                <th className="num">待检查</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {(pageDocs || []).map((d) => {
                const s = d.summary || {}
                const gaps = (s.uncovered || 0) + (s.needs_left || 0)
                const ready = d.stages?.chunk?.state === 'done' || d.stages?.chunk?.state === 'warn'
                const docProjs = d.projects?.length ? d.projects : [{ project_id: 'default', name: '默认项目' }]
                const isEditing = editingPop?.docId === d.doc_id
                const boardHref = docBoardHref(d.doc_id)
                return (
                  <tr key={d.doc_id} onClick={() => ready && nav(boardHref)} className={ready ? 'clickable' : ''}>
                    <td>
                      <div className="fname">
                        <span className="ftype">{FMT_GROUP[d.file_type] || d.file_type}</span>
                        {ready ? (
                          <Link to={boardHref} onClick={(e) => e.stopPropagation()}>
                            {d.file_name}
                          </Link>
                        ) : (
                          <span>{d.file_name}</span>
                        )}
                      </div>
                      {s.title && s.title !== d.file_name.replace(/\.[^.]+$/, '') && <div className="sub">{s.title}</div>}
                      {d.error && <div className="err sub">{d.error}</div>}
                    </td>
                    <td className="proj-cell" onClick={(e) => e.stopPropagation()}>
                      <div className="proj-tags-wrap">
                        {docProjs.map((p) => (
                          <span key={p.project_id} className="tag">
                            {p.name}
                          </span>
                        ))}
                        <button
                          type="button"
                          data-proj-trigger="1"
                          className="btn small ghost proj-edit-btn"
                          title="调整文件挂载的项目（可多选）"
                          onClick={(e) => openProjectPopover(d.doc_id, e.currentTarget)}
                        >
                          {isEditing ? '完成' : '设置'}
                        </button>
                      </div>
                    </td>
                    <td>{statusTag(d)}</td>
                    <td>
                      <StageStrip doc={d} compact />
                    </td>
                    <td className="num">
                      {s.coverage == null ? <span className="muted">—</span> : `${(s.coverage * 100).toFixed(1)}%`}
                      {s.publish_state && <div><span className={`tag ${PUB[s.publish_state].cls}`} title={PUB[s.publish_state].tip}>{PUB[s.publish_state].label}</span></div>}
                    </td>
                    <td className="num">{s.chunks ?? '—'}</td>
                    <td className="num">{gaps ? <span className="tag gap">{gaps}</span> : <span className="muted">0</span>}</td>
                    <td className="actions" onClick={(e) => e.stopPropagation()}>
                      <button className="btn small ghost" disabled={d.running} onClick={() => act(() => api.run(d.doc_id))}>
                        重新处理
                      </button>
                      <button
                        className="btn small ghost danger"
                        disabled={d.running}
                        onClick={() => confirm(`从知识库删除 ${d.file_name}？本地的解析结果也会一起删除。`) && act(() => api.remove(d.doc_id))}
                      >
                        删除
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table></div>

          {totalFiltered > PAGE_SIZE && (
            <nav className="lib-pagination" aria-label="文件列表分页">
              <span className="hint">
                显示第 {pageStart + 1}–{Math.min(pageStart + PAGE_SIZE, totalFiltered)} 项 · 共 {totalFiltered} 个文件（每页 {PAGE_SIZE} 个）
              </span>
              <div className="lib-page-controls">
                <button
                  type="button"
                  className="btn small"
                  disabled={safePage <= 1}
                  onClick={() => goToPage(safePage - 1)}
                >
                  上一页
                </button>
                {buildPageItems(safePage, totalPages).map((item, idx) =>
                  item === 'ellipsis' ? (
                    <span key={`el-${idx}`} className="lib-page-ellipsis" aria-hidden="true">
                      …
                    </span>
                  ) : (
                    <button
                      key={item}
                      type="button"
                      className={`btn small lib-page-num ${item === safePage ? 'primary' : ''}`}
                      aria-current={item === safePage ? 'page' : undefined}
                      onClick={() => goToPage(item)}
                    >
                      {item}
                    </button>
                  ),
                )}
                <button
                  type="button"
                  className="btn small"
                  disabled={safePage >= totalPages}
                  onClick={() => goToPage(safePage + 1)}
                >
                  下一页
                </button>
              </div>
            </nav>
          )}
        </>
      )}

      {editingPop && editingDoc &&
        createPortal(
          <div
            ref={popRef}
            className="proj-popover"
            role="dialog"
            aria-label="选择所属项目"
            style={{
              left: editingPop.left,
              ...(editingPop.top != null ? { top: editingPop.top } : { bottom: editingPop.bottom }),
            }}
          >
            <div className="proj-popover-head">
              <span className="hint">勾选所属项目（多选即刻生效）</span>
              <button type="button" className="btn small ghost proj-edit-btn" onClick={() => setEditingPop(null)}>
                关闭
              </button>
            </div>
            <div className="proj-popover-list">
              {projects.map((p) => {
                const checked = (editingDoc.project_ids || ['default']).includes(p.project_id)
                return (
                  <label key={p.project_id} className="proj-check-item">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleDocProject(editingDoc, p.project_id)}
                    />
                    <span>{p.name}</span>
                  </label>
                )
              })}
            </div>
          </div>,
          document.body,
        )}
    </div>
  )
}
