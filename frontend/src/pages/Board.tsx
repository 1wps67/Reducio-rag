import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import {
  api, BLOCK_LABEL, CHUNK_LABEL, NODE_LABEL, STAGE_LABEL, STAGES,
  type BoardData, type Block, type Chunk, type TNode,
} from '../api'
import { StageStrip } from './Library'

/* 选中状态：任意一层的一项被选中后，换算成五层各自要高亮的集合 */
type Sel = { lane: 'raw' | 'parse' | 'tree' | 'chunk'; id: string } | null
type Filter = 'all' | 'gaps'

interface Highlight {
  blocks: Set<string>
  nodes: Set<string>
  chunks: Set<string>
  pages: Set<number>
}

function pageOfBlockKey(k: string) {
  return Number(k.split(':')[0])
}

function flatten(nodes: TNode[], depth = 0, out: { n: TNode; depth: number }[] = []) {
  for (const n of nodes) {
    out.push({ n, depth })
    if (n.children?.length) flatten(n.children, depth + 1, out)
  }
  return out
}

export default function Board() {
  const { id = '' } = useParams()
  const [searchParams] = useSearchParams()
  const targetChunk = searchParams.get('chunk') || ''
  const fromQuery = searchParams.get('from_q') || ''
  const fromMode = searchParams.get('from_mode') || 'cascade'
  const fromProj = searchParams.get('from_proj') || ''
  const fromPage = searchParams.get('from_page') || ''
  const backToLibHref = useMemo(() => {
    const p = new URLSearchParams()
    if (fromProj && fromProj !== 'all') p.set('project', fromProj)
    if (fromPage && Number(fromPage) > 1) p.set('page', fromPage)
    const qs = p.toString()
    return qs ? `/?${qs}` : '/'
  }, [fromProj, fromPage])
  const [data, setData] = useState<BoardData | null>(null)
  const [err, setErr] = useState('')
  const [sel, setSel] = useState<Sel>(null)
  const [filter, setFilter] = useState<Filter>('all')
  const [pages, setPages] = useState<{ pages: number; kind: string; error?: string } | null>(null)
  const [parseView, setParseView] = useState<'blocks' | 'markdown'>('blocks')
  const [md, setMd] = useState<string>('')
  const [busy, setBusy] = useState('')
  const [hidden, setHidden] = useState<Record<string, boolean>>({})

  const load = () =>
    api
      .board(id)
      .then((d) => {
        setData(d)
        setErr('')
        if (targetChunk && d.chunks.some((c) => c.chunk_vid === targetChunk)) {
          setSel({ lane: 'chunk', id: targetChunk })
        }
      })
      .catch((e) => setErr(e.message))
  useEffect(() => {
    load()
    api.previewInfo(id).then(setPages).catch(() => setPages({ pages: 0, kind: 'none' }))
    setSel(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])
  useEffect(() => {
    if (parseView === 'markdown' && !md) api.markdown(id).then(setMd).catch(() => setMd(''))
  }, [parseView, id, md])

  const L = data?.lineage
  const flat = useMemo(() => (data?.tree ? flatten(data.tree.body) : []), [data])
  const nodeById = useMemo(() => new Map(flat.map((x) => [x.n.node_id, x.n])), [flat])
  const chunkById = useMemo(() => new Map((data?.chunks || []).map((c) => [c.chunk_vid, c])), [data])
  const gapNodes = useMemo(() => new Set(L?.gaps.nodes_without_chunk || []), [L])
  const gapBlocks = useMemo(() => new Set(L?.gaps.blocks_without_node || []), [L])
  const needsNodes = useMemo(() => new Set(L?.gaps.needs_nodes || []), [L])

  /* 从选中项推导各层高亮 */
  const hl: Highlight = useMemo(() => {
    const h: Highlight = { blocks: new Set(), nodes: new Set(), chunks: new Set(), pages: new Set() }
    if (!sel || !L) return h
    const addNode = (nid: string) => {
      h.nodes.add(nid)
      ;(L.node_blocks[nid] || []).forEach((b) => h.blocks.add(b))
    }
    if (sel.lane === 'parse') {
      h.blocks.add(sel.id)
      ;(L.block_nodes[sel.id] || []).forEach((nid) => {
        h.nodes.add(nid)
        ;(L.node_chunks[nid] || []).forEach((c) => h.chunks.add(c))
      })
    } else if (sel.lane === 'tree') {
      const n = nodeById.get(sel.id)
      const visit = (x: TNode) => {
        addNode(x.node_id)
        x.children?.forEach(visit)
      }
      if (n) visit(n)
      ;(L.node_chunks[sel.id] || []).forEach((c) => h.chunks.add(c))
    } else if (sel.lane === 'chunk') {
      h.chunks.add(sel.id)
      const c = chunkById.get(sel.id)
      c?.node_ids.forEach(addNode)
      ;(L.chunk_blocks[sel.id] || []).forEach((b) => h.blocks.add(b))
    } else if (sel.lane === 'raw') {
      const p = Number(sel.id)
      data?.blocks.filter((b) => b.page_idx === p).forEach((b) => {
        h.blocks.add(b.key)
        ;(L.block_nodes[b.key] || []).forEach((nid) => {
          h.nodes.add(nid)
          ;(L.node_chunks[nid] || []).forEach((c) => h.chunks.add(c))
        })
      })
    }
    h.blocks.forEach((b) => h.pages.add(pageOfBlockKey(b)))
    // 没有 block 的格式（例如 CSV）：用节点的 page / slide 定位
    h.nodes.forEach((nid) => nodeById.get(nid)?.spans.forEach((s) => (s.page || s.slide_no) && h.pages.add((s.page || s.slide_no)! - 1)))
    return h
  }, [sel, L, nodeById, chunkById, data])

  /* 选中后把各栏滚动到第一个高亮项（若通过检索跳转进来，连同 chunk 本栏一起定位） */
  const lanesRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!sel) return
    const root = lanesRef.current
    if (!root) return
    for (const lane of ['raw', 'parse', 'tree', 'split', 'chunk']) {
      if (lane === sel.lane && !targetChunk) continue
      const el = root.querySelector<HTMLElement>(`[data-lane="${lane}"] .sel, [data-lane="${lane}"] .hl`)
      el?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
    }
  }, [sel, hl, targetChunk])

  if (err) return <div className="page"><p className="err">{err}</p><Link to={backToLibHref}>返回文件库</Link></div>
  if (!data) return <div className="page"><p className="muted">正在读取对照数据…</p></div>

  const doc = data.doc
  const s = doc.summary || {}
  const pick = (lane: NonNullable<Sel>['lane'], idv: string) =>
    setSel((cur) => (cur && cur.lane === lane && cur.id === idv ? null : { lane, id: idv }))

  async function rerunVlm(nodeId?: string) {
    setBusy(nodeId || 'all')
    try {
      await api.vlm(id, nodeId, true)
      await load()
    } catch (e: any) {
      alert(e.message)
    } finally {
      setBusy('')
    }
  }

  const blocksShown = data.blocks.filter((b) => filter === 'all' || gapBlocks.has(b.key) || (L?.block_nodes[b.key] || []).some((n) => gapNodes.has(n) || needsNodes.has(n)))
  const treeShown = flat.filter(({ n }) => filter === 'all' || gapNodes.has(n.node_id) || needsNodes.has(n.node_id) || n.noise)
  const chunksShown = data.chunks.filter((c) => filter === 'all' || (c.meta?.needs || []).length > 0)
  const splitData = filter === 'all' ? data : { ...data, chunks: chunksShown }
  const gapCount = (L?.gaps.blocks_without_node.length || 0) + (L?.gaps.nodes_without_chunk.length || 0) + (L?.gaps.needs_nodes.length || 0)

  const isMd = data.preview === 'markdown'
  const mdLineCount = isMd && data.raw_text ? data.raw_text.split('\n').length : 0
  const lanes = [
    { key: 'raw', label: '原文件', sub: isMd ? `${mdLineCount} 行` : pages?.kind === 'image' ? '图片' : pages?.pages ? `${pages.pages} 页` : '' },
    { key: 'parse', label: isMd ? 'Markdown 解析' : 'MinerU 解析', sub: `${data.blocks.length} 个 block${data.parse_mode ? ` · ${data.parse_mode}` : ''}` },
    { key: 'tree', label: 'DocTree', sub: `${flat.length} 个节点` },
    { key: 'split', label: '结构切分', sub: '节点 → chunk' },
    { key: 'chunk', label: 'Chunks', sub: `${data.chunks.length} 个` },
  ]

  return (
    <div className="board">
      <header className="board-head">
        <div className="bh-left">
          <div className="row" style={{ gap: 12 }}>
            <Link to={backToLibHref} className="back">文件库</Link>
            {fromQuery && (
              <Link to={`/search?q=${encodeURIComponent(fromQuery)}&mode=${encodeURIComponent(fromMode)}`} className="back">
                返回检索「{fromQuery.slice(0, 18)}{fromQuery.length > 18 ? '…' : ''}」
              </Link>
            )}
          </div>
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <h1 title={doc.file_name}>{doc.file_name}</h1>
            {doc.projects?.map((p) => (
              <Link key={p.project_id} to={`/?project=${encodeURIComponent(p.project_id)}`} className="tag run" style={{ textDecoration: 'none' }}>
                {p.name}
              </Link>
            ))}
          </div>
          <span className="muted">{s.title && s.title !== doc.file_name ? s.title : ''}</span>
        </div>
        <div className="bh-stats">
          <Stat
            label={'完整度' + (data.gate?.publish_label ? ` · ${data.gate.publish_label}` : '')}
            value={<CoverageValue coverage={s.coverage} missing={data.gate?.missing || []} method={data.gate?.method} />}
            tone={s.publish_state === 'needs_review' ? 'warn' : undefined}
            title={data.gate?.missing.length ? undefined : data.gate?.method + (s.publish_state === 'needs_review' ? '。低于 95%：已照常发布，标为待复核' : s.publish_state === 'unmeasured' ? '。没有独立参照，未测' : '')} />
          <Stat label="未进入 chunk" value={String(L?.gaps.nodes_without_chunk.length ?? 0)} tone={(L?.gaps.nodes_without_chunk.length || 0) > 0 ? 'gap' : undefined} />
          <Stat label="解析结果无对应节点" value={String(L?.gaps.blocks_without_node.length ?? 0)} tone={(L?.gaps.blocks_without_node.length || 0) > 0 ? 'gap' : undefined} />
          <Stat label="待图片补充" value={String(L?.gaps.needs_nodes.length ?? 0)} tone={(L?.gaps.needs_nodes.length || 0) > 0 ? 'gap' : undefined} />
          <Stat label="噪声（不入索引）" value={String(L?.gaps.noise_nodes.length ?? 0)} />
        </div>
        <div className="bh-actions">
          <div className="seg" role="group" aria-label="显示范围">
            <button className={filter === 'all' ? 'on' : ''} onClick={() => setFilter('all')}>全部</button>
            <button className={filter === 'gaps' ? 'on' : ''} onClick={() => setFilter('gaps')} disabled={!gapCount && !L?.gaps.noise_nodes.length}>
              只看待检查{gapCount ? `（${gapCount}）` : ''}
            </button>
          </div>
          <button className="btn small" disabled={!!busy || doc.running} onClick={() => rerunVlm()}>
            {busy === 'all' ? '补充中…' : '重做图片补充'}
          </button>
          <button className="btn small" disabled={doc.running} onClick={() => api.run(id).then(load)}>重新处理</button>
        </div>
      </header>

      <div className="board-meta">
        <StageStrip doc={doc} />
        <div className="stage-notes">
          {STAGES.map((st) => doc.stages?.[st]?.info && (
            <span key={st}><b>{STAGE_LABEL[st]}</b> {doc.stages[st].info}</span>
          ))}
        </div>
        {sel && (
          <div className="sel-bar">
            已选中：{laneName(sel.lane)} · 关联 {hl.blocks.size} 个 block / {hl.nodes.size} 个节点 / {hl.chunks.size} 个 chunk
            <button className="btn small ghost" onClick={() => setSel(null)}>取消选择</button>
          </div>
        )}
      </div>

      <div className="lanes" ref={lanesRef} style={{ gridTemplateColumns: lanes.map((l) => (hidden[l.key] ? '36px' : l.key === 'split' ? 'minmax(150px,.55fr)' : 'minmax(240px,1fr)')).join(' ') }}>
        {lanes.map((l) => (
          <section key={l.key} className={`lane lane-${l.key} ${hidden[l.key] ? 'folded' : ''}`} data-lane={l.key} aria-label={l.label}>
            <div className="lane-head">
              <button className="lane-toggle" onClick={() => setHidden((h) => ({ ...h, [l.key]: !h[l.key] }))} title={hidden[l.key] ? '展开' : '收起'}>
                <span className="lane-swatch" />
                <span className="lane-title">{l.label}</span>
              </button>
              {!hidden[l.key] && <span className="lane-sub">{l.sub}</span>}
              {!hidden[l.key] && l.key === 'parse' && data.markdown_available && (
                <div className="seg mini">
                  <button className={parseView === 'blocks' ? 'on' : ''} onClick={() => setParseView('blocks')}>block</button>
                  <button className={parseView === 'markdown' ? 'on' : ''} onClick={() => setParseView('markdown')}>markdown</button>
                </div>
              )}
            </div>
            {!hidden[l.key] && (
              <div className="lane-body">
                {l.key === 'raw' && <RawLane id={id} data={data} pages={pages} hl={hl} sel={sel} pick={pick} />}
                {l.key === 'parse' && (parseView === 'markdown'
                  ? <pre className="md-view">{md || '（没有 markdown 输出）'}</pre>
                  : <ParseLane id={id} blocks={blocksShown} hl={hl} sel={sel} pick={pick} gapBlocks={gapBlocks} blockNodes={L?.block_nodes || {}} />)}
                {l.key === 'tree' && <TreeLane id={id} items={treeShown} data={data} hl={hl} sel={sel} pick={pick} gapNodes={gapNodes} needsNodes={needsNodes} rerun={rerunVlm} busy={busy} />}
                {l.key === 'split' && (splitData.chunks.length ? <SplitLane data={splitData} hl={hl} sel={sel} pick={pick} nodeById={nodeById} /> : <p className="muted pad">没有待检查的切分。</p>)}
                {l.key === 'chunk' && <ChunkLane id={id} chunks={chunksShown} hl={hl} sel={sel} pick={pick} assets={data.tree?.assets || {}} />}
              </div>
            )}
          </section>
        ))}
      </div>

    </div>
  )
}

function laneName(l: string) {
  return { raw: '原文件', parse: 'MinerU 解析', tree: 'DocTree', chunk: 'Chunks' }[l] || l
}

/** 完整度：99.8% + （1）。（1）为红色，鼠标悬停或键盘聚焦时显示缺失内容 */
function CoverageValue({ coverage, missing, method }: { coverage?: number | null; missing: string[]; method?: string }) {
  const pct = coverage == null ? '—' : `${(coverage * 100).toFixed(1)}%`
  if (!missing.length) return <>{pct}</>
  return (
    <>
      {pct}
      <span className="cov-plus">+</span>
      <span className="cov-miss" tabIndex={0} aria-label={`原文中有 ${missing.length} 条未在解析结果中`}>
        （{missing.length}）
        <span className="cov-pop" role="tooltip">
          <span className="cov-pop-h">原文中有 {missing.length} 条未在解析结果中：</span>
          <ul>{missing.map((m, i) => <li key={i}>{m}</li>)}</ul>
          {method && <span className="cov-pop-f">参照：{method}</span>}
        </span>
      </span>
    </>
  )
}

function Stat({ label, value, tone, title }: { label: string; value: ReactNode; tone?: 'warn' | 'gap'; title?: string }) {
  return (
    <div className={`stat ${tone ? 'tone-' + tone : ''}`} title={title}>
      <span className="stat-v">{value}</span>
      <span className="stat-l">{label}</span>
    </div>
  )
}

/* ---------------- 原文件 ---------------- */
function RawLane({ id, data, pages, hl, sel, pick }: { id: string; data: BoardData; pages: { pages: number; kind: string; error?: string } | null; hl: Highlight; sel: Sel; pick: (l: any, i: string) => void }) {
  if (data.preview === 'markdown') {
    return <MarkdownRawView id={id} rawText={data.raw_text || ''} blocks={data.blocks} hlBlocks={hl.blocks} pick={pick} />
  }
  if (!pages) return <p className="muted pad">正在生成预览…</p>
  if (pages.kind === 'none' || (!pages.pages && pages.kind !== 'image')) {
    return (
      <div className="pad">
        <p className="muted">{pages.error || '这种格式没有页面预览。'}</p>
        <a className="btn small" href={api.rawUrl(id)}>下载原文件</a>
        {data.tree?.body.map((sh) => sh.type === 'Sheet' && sh.children?.map((t) => t.attrs?.table_store_ref && (
          <SqlTable key={t.node_id} id={id} name={String(t.attrs.table_store_ref).split('/').pop()!} />
        )))}
      </div>
    )
  }
  const n = pages.kind === 'image' ? 1 : pages.pages
  const isSheets = data.doc.summary?.layout_kind === 'sheets'
  return (
    <div className="raw-pages">
      {Array.from({ length: n }, (_, p) => {
        const blocks = data.blocks.filter((b) => b.page_idx === p && b.bbox)
        const on = hl.pages.has(p)
        return (
          <figure key={p} className={`raw-page ${on ? 'hl' : ''} ${sel?.lane === 'raw' && sel.id === String(p) ? 'sel' : ''}`}>
            <figcaption>
              <button className="linklike" onClick={() => pick('raw', String(p))}>
                {isSheets ? '预览页' : data.doc.summary?.layout_kind === 'slides' ? '幻灯片' : '第'} {p + 1}{data.doc.summary?.layout_kind === 'paged' ? ' 页' : ''}
              </button>
            </figcaption>
            <div className="raw-img">
              <img loading="lazy" src={pages.kind === 'image' ? api.rawUrl(id) : api.previewUrl(id, p)} alt={`第 ${p + 1} 页`} />
              {blocks.map((b) => (
                <button
                  key={b.key}
                  className={`bbox ${hl.blocks.has(b.key) ? 'on' : ''}`}
                  style={{ left: `${b.bbox![0] * 100}%`, top: `${b.bbox![1] * 100}%`, width: `${(b.bbox![2] - b.bbox![0]) * 100}%`, height: `${(b.bbox![3] - b.bbox![1]) * 100}%` }}
                  title={`${BLOCK_LABEL[b.type] || b.type} #${b.index}`}
                  onClick={() => pick('parse', b.key)}
                />
              ))}
            </div>
          </figure>
        )
      })}
      {isSheets && <p className="hint pad">Excel 的预览页是 LibreOffice 的打印分页，与工作表不是一一对应；表格数据请看右侧各栏。</p>}
    </div>
  )
}

function MarkdownRawView({
  id,
  rawText,
  blocks,
  hlBlocks,
  pick,
}: {
  id: string
  rawText: string
  blocks: Block[]
  hlBlocks: Set<string>
  pick: (l: 'parse', k: string) => void
}) {
  const lines = useMemo(() => rawText.split('\n'), [rawText])
  // 将 1-based 行号映射到所属解析 block.key，实现源码行 <-> 节点 <-> chunk 双向点击联动高亮
  const lineBlockMap = useMemo(() => {
    const m = new Map<number, string>()
    for (const b of blocks) {
      if (b.line_range && b.line_range.length === 2) {
        for (let ln = b.line_range[0]; ln <= b.line_range[1]; ln++) {
          if (!m.has(ln)) m.set(ln, b.key)
        }
      }
    }
    return m
  }, [blocks])

  return (
    <div className="md-raw-wrap">
      <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
        <span className="hint">Markdown 源文件直读（点击任意正文行可联动高亮右侧节点与切分块）</span>
        <a className="btn small ghost" href={api.rawUrl(id)}>下载原文件</a>
      </div>
      <div className="md-raw-code">
        {lines.map((lnText, idx) => {
          const lineNo = idx + 1
          const bKey = lineBlockMap.get(lineNo)
          const isHl = bKey ? hlBlocks.has(bKey) : false
          return (
            <div
              key={lineNo}
              className={`md-raw-line ${isHl ? 'hl' : ''} ${bKey ? 'clickable' : ''}`}
              onClick={() => bKey && pick('parse', bKey)}
            >
              <span className="md-ln">{lineNo}</span>
              <span className="md-lc">{lnText || ' '}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function SqlTable({ id, name }: { id: string; name: string }) {
  const [t, setT] = useState<{ columns: string[]; rows: unknown[][] } | null>(null)
  useEffect(() => {
    api.table(id, name).then(setT).catch(() => {})
  }, [id, name])
  if (!t) return null
  return (
    <div className="sqltable">
      <div className="hint mono">{name}</div>
      <table className="grid"><thead><tr>{t.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{t.rows.slice(0, 50).map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j}>{String(v ?? '')}</td>)}</tr>)}</tbody></table>
    </div>
  )
}

/* ---------------- MinerU 解析 ---------------- */
function ParseLane({ id, blocks, hl, sel, pick, gapBlocks, blockNodes }: { id: string; blocks: Block[]; hl: Highlight; sel: Sel; pick: (l: any, i: string) => void; gapBlocks: Set<string>; blockNodes: Record<string, string[]> }) {
  if (!blocks.length) return <p className="muted pad">没有待检查的 block：每个 block 都有对应的 DocTree 节点。</p>
  let lastPage = -1
  return (
    <ul className="items">
      {blocks.map((b) => {
        const pageBreak = b.page_idx !== lastPage
        lastPage = b.page_idx
        const gap = gapBlocks.has(b.key)
        return (
          <li key={b.key}>
            {pageBreak && <div className="page-sep">第 {b.page_idx + 1} 页</div>}
            <button
              className={`item ${hl.blocks.has(b.key) ? 'hl' : ''} ${sel?.lane === 'parse' && sel.id === b.key ? 'sel' : ''} ${gap ? 'gap' : ''}`}
              onClick={() => pick('parse', b.key)}
            >
              <div className="item-head">
                <span className="kind">{BLOCK_LABEL[b.type] || b.type}{b.level ? ` L${b.level}` : ''}</span>
                <span className="mono muted">#{b.index}</span>
                {b.continues_prev && <span className="tag">续表</span>}
                {gap && <span className="tag gap">无对应节点</span>}
                {!gap && (blockNodes[b.key]?.length || 0) > 1 && <span className="tag">{blockNodes[b.key].length} 个节点</span>}
              </div>
              {b.image && <img className="thumb" loading="lazy" src={api.assetUrl(id, b.image)} alt="" />}
              {b.html ? <div className="html-table" dangerouslySetInnerHTML={{ __html: b.html }} /> : b.text && <p className="item-text">{b.text}</p>}
            </button>
          </li>
        )
      })}
    </ul>
  )
}

/* ---------------- DocTree ---------------- */
function TreeLane({ id, items, data, hl, sel, pick, gapNodes, needsNodes, rerun, busy }: {
  id: string; items: { n: TNode; depth: number }[]; data: BoardData; hl: Highlight; sel: Sel; pick: (l: any, i: string) => void
  gapNodes: Set<string>; needsNodes: Set<string>; rerun: (n?: string) => void; busy: string
}) {
  const [open, setOpen] = useState<string | null>(null)
  if (!items.length) return <p className="muted pad">没有待检查的节点。</p>
  return (
    <ul className="items tree">
      {items.map(({ n, depth }) => {
        const a = n.attrs || {}
        const isGap = gapNodes.has(n.node_id)
        const isNeeds = needsNodes.has(n.node_id)
        const container = ['Section', 'Slide', 'Sheet'].includes(n.type)
        const asset = a.asset_id ? data.tree?.assets?.[a.asset_id]?.path : a.image_ref
        const canVlm = ['Figure', 'Table', 'Chart'].includes(n.type) && asset && !n.noise
        return (
          <li key={n.node_id} style={{ paddingLeft: Math.min(depth, 6) * 12 }}>
            <button
              className={`item ${container ? 'container' : ''} ${hl.nodes.has(n.node_id) ? 'hl' : ''} ${sel?.lane === 'tree' && sel.id === n.node_id ? 'sel' : ''} ${isGap ? 'gap' : ''} ${n.noise ? 'noise' : ''}`}
              onClick={() => pick('tree', n.node_id)}
            >
              <div className="item-head">
                <span className="kind">{NODE_LABEL[n.type] || n.type}{a.level ? ` L${a.level}` : ''}{n.type === 'Slide' ? ` ${a.slide_no}` : ''}</span>
                {n.noise && <span className="tag" title={n.noise.rule}>噪声 · {n.noise.type}</span>}
                {isGap && <span className="tag gap">未进入 chunk</span>}
                {isNeeds && <span className="tag gap">待图片补充</span>}
                {a.grid_source === 'vlm' && <span className="tag">表格由模型重建</span>}
                {a.vlm && <span className="tag ok">已补充</span>}
                {a.suspect_furniture && <span className="tag" title="MinerU 判为页眉页脚，复核后撤销">页眉页脚已撤销</span>}
                {a.merged_continuation && <span className="tag">合并续表 {a.merged_continuation}</span>}
                {a.cell_range || n.spans?.[0]?.cell_range ? <span className="mono muted">{n.spans?.[0]?.cell_range}</span> : null}
              </div>
              {container ? (
                <p className="item-text strong">{n.text || a.title || a.sheet_name || '（无标题）'}</p>
              ) : n.type === 'Figure' ? (
                <div className="fig">
                  {asset && <img className="thumb" loading="lazy" src={api.assetUrl(id, asset)} alt="" />}
                  <p className="item-text">{a.vlm?.summary || a.alt_text || <span className="muted">（没有原文文字线索）</span>}</p>
                </div>
              ) : (n.type === 'Table' || n.type === 'Chart') && a.grid?.length ? (
                <>
                  {a.title && <p className="item-text strong">{a.title}</p>}
                  <MiniGrid grid={a.grid} />
                </>
              ) : (
                <p className="item-text">{n.text}</p>
              )}
            </button>
            {(canVlm || a.vlm || a.inline?.length) && (
              <div className="node-tools">
                {canVlm && (
                  <button className="btn small ghost" disabled={!!busy} onClick={() => rerun(n.node_id)}>
                    {busy === n.node_id ? '补充中…' : a.vlm ? '重做图片补充' : '图片补充'}
                  </button>
                )}
                {(a.vlm || a.inline?.length) && (
                  <button className="btn small ghost" onClick={() => setOpen(open === n.node_id ? null : n.node_id)}>
                    {open === n.node_id ? '收起详情' : '详情'}
                  </button>
                )}
              </div>
            )}
            {open === n.node_id && (
              <div className="node-detail">
                {a.vlm && (
                  <>
                    <div className="hint">模型 {a.vlm.model} · {a.vlm.prompt_version} · 类型 {a.vlm.type} · 置信度 {a.vlm.confidence}</div>
                    {a.vlm.details && <pre>{a.vlm.details}</pre>}
                    {a.ocr_text && <><div className="hint">图中文字</div><pre>{a.ocr_text}</pre></>}
                  </>
                )}
                {a.inline?.length > 0 && <div className="hint">行内标记：{a.inline.map((x: any) => x.type === 'link' ? `链接「${x.text}」→ ${x.href}` : `加粗「${x.text}」`).join('；')}</div>}
              </div>
            )}
          </li>
        )
      })}
    </ul>
  )
}

function MiniGrid({ grid }: { grid: string[][] }) {
  const rows = grid.slice(0, 8)
  return (
    <div className="mini-grid">
      <table className="grid">
        <tbody>{rows.map((r, i) => <tr key={i}>{r.slice(0, 6).map((c, j) => i === 0 ? <th key={j}>{c}</th> : <td key={j}>{c}</td>)}</tr>)}</tbody>
      </table>
      {(grid.length > 8 || (grid[0]?.length || 0) > 6) && <div className="hint">共 {grid.length} 行 × {grid[0]?.length} 列</div>}
    </div>
  )
}

/* ---------------- 结构切分：节点 → chunk 的分组关系 ---------------- */
function SplitLane({ data, hl, sel, pick, nodeById }: { data: BoardData; hl: Highlight; sel: Sel; pick: (l: any, i: string) => void; nodeById: Map<string, TNode> }) {
  // 按 heading_path 分组，展示每个 chunk 由哪些节点组成、按什么规则成块
  const groups: { path: string; chunks: Chunk[] }[] = []
  for (const c of data.chunks) {
    const p = c.heading_path.join(' › ') || '（文档开头）'
    const g = groups[groups.length - 1]
    if (g && g.path === p) g.chunks.push(c)
    else groups.push({ path: p, chunks: [c] })
  }
  return (
    <div className="split">
      {groups.map((g, gi) => (
        <div key={gi} className="split-group">
          <div className="split-path">{g.path}</div>
          {g.chunks.map((c) => {
            const types = c.node_ids.map((nid) => nodeById.get(nid)?.type || '?')
            const rule = splitRule(c, types)
            return (
              <button key={c.chunk_vid} className={`split-row ${hl.chunks.has(c.chunk_vid) ? 'hl' : ''} ${sel?.lane === 'chunk' && sel.id === c.chunk_vid ? 'sel' : ''}`}
                onClick={() => pick('chunk', c.chunk_vid)} title={rule}>
                <span className="split-nodes">
                  {types.map((t, i) => <i key={i} className={`dot-${t}`} title={NODE_LABEL[t] || t} />)}
                </span>
                <span className="split-rule">{rule}</span>
              </button>
            )
          })}
        </div>
      ))}
    </div>
  )
}

function splitRule(c: Chunk, types: string[]) {
  const rule = c.meta?.rule_label as string | undefined
  if (rule) return rule + (c.part?.length === 2 ? `（${c.part[0]}/${c.part[1]}）` : '')
  if (c.kind === 'table' || c.kind === 'chart') {
    const m = c.header.match(/续表 (\d+)\/(\d+)/)
    return m ? `表格按行分组 ${m[1]}/${m[2]}` : c.kind === 'chart' ? '图表单独成块' : '表格单独成块'
  }
  if (c.kind === 'figure') return '图片单独成块'
  if (c.kind === 'slide_notes') return '备注单独成块'
  if (c.header.includes('长段切分')) return '长段按句切分'
  const lead = types.length > 1 && types[0] === 'Paragraph' && c.kind !== 'text'
  return lead ? '短引导句并入' : `合并 ${types.length} 个节点`
}

/* ---------------- Chunks ---------------- */
function ChunkLane({ id, chunks, hl, sel, pick, assets }: { id: string; chunks: Chunk[]; hl: Highlight; sel: Sel; pick: (l: any, i: string) => void; assets: Record<string, any> }) {
  const [view, setView] = useState<Record<string, 'llm' | 'index' | 'ids'>>({})
  if (!chunks.length) return <p className="muted pad">没有待检查的 chunk：所有 chunk 都已完成图片补充。</p>
  return (
    <ul className="items">
      {chunks.map((c) => {
        const v = view[c.chunk_vid] || 'llm'
        const needs = c.meta?.needs || []
        return (
          <li key={c.chunk_vid}>
            <div className={`item chunk ${hl.chunks.has(c.chunk_vid) ? 'hl' : ''} ${sel?.lane === 'chunk' && sel.id === c.chunk_vid ? 'sel' : ''} ${needs.length ? 'gap' : ''}`}>
              <button className="chunk-hit" onClick={() => pick('chunk', c.chunk_vid)} aria-label={`选中 chunk ${c.order}`}>
                <div className="item-head">
                  <span className="kind">#{c.order} {CHUNK_LABEL[c.kind] || c.kind}</span>
                  <span className="mono muted">{c.body.length} 字</span>
                  {needs.length > 0 && <span className="tag gap">待图片补充</span>}
                </div>
                <pre className="chunk-header">{c.header}</pre>
              </button>
              <div className="seg mini">
                {(['llm', 'index', 'ids'] as const).map((k) => (
                  <button key={k} className={v === k ? 'on' : ''} onClick={() => setView((s) => ({ ...s, [c.chunk_vid]: k }))}>
                    {{ llm: '给 LLM 的文本', index: '索引文本', ids: 'ID 与定位' }[k]}
                  </button>
                ))}
              </div>
              {v === 'llm' && <ChunkBody id={id} c={c} assetPath={c.meta?.asset_id ? assets[c.meta.asset_id]?.path : undefined} />}
              {v === 'index' && <pre className="chunk-body">{c.text_for_index.slice(c.header.length + 1)}</pre>}
              {v === 'ids' && (
                <dl className="ids">
                  <dt>chunk_uid</dt><dd className="mono">{c.chunk_uid}</dd>
                  <dt>chunk_vid</dt><dd className="mono">{c.chunk_vid}</dd>
                  <dt>content_hash</dt><dd className="mono">{c.content_hash}</dd>
                  <dt>节点</dt><dd className="mono">{c.node_ids.length} 个</dd>
                  <dt>定位</dt><dd className="mono">{c.locators.slice(0, 4).map((l) => l.native_ref || `${l.sheet || ''} ${l.cell_range || ''}`).join('，')}{c.locators.length > 4 ? ` 等 ${c.locators.length} 处` : ''}</dd>
                  {c.meta?.table_store_ref && (<><dt>结构化表</dt><dd className="mono">{c.meta.table_store_ref}</dd></>)}
                  {(c.member_sections?.length || 0) > 0 && (<><dt>块内小节</dt><dd className="mono">{c.member_sections!.length} 个</dd></>)}
                  {c.part?.length === 2 && (<><dt>同一单元</dt><dd>第 {c.part[0]}/{c.part[1]} 块{c.prev_vid ? '，与上一块相连' : ''}{c.next_vid ? '，与下一块相连' : ''}</dd></>)}
                  {c.meta?.parts?.length > 1 && (<><dt>块内元素</dt><dd className="mono">{c.meta.parts.map((p: any) => (NODE_LABEL[p.type] || p.type) + (p.rows ? `（行 ${p.rows[0]}-${p.rows[1]}）` : '')).join('，')}</dd></>)}
                </dl>
              )}
            </div>
          </li>
        )
      })}
    </ul>
  )
}

function ChunkBody({ id, c, assetPath }: { id: string; c: Chunk; assetPath?: string }) {
  // body 中的 <asset:xxx> 渲染为缩略图
  const text = c.body.replace(/\n?<asset:[^>]+>/, '')
  return (
    <div className="chunk-body-wrap">
      {assetPath && <img className="thumb" src={api.assetUrl(id, assetPath)} alt="" loading="lazy" />}
      <pre className="chunk-body">{text}</pre>
    </div>
  )
}
