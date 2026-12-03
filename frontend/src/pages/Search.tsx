import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  api,
  CHUNK_LABEL,
  type AgentSearchResponse,
  type DocRow,
  type IndexStatus,
  type ProjectItem,
  type SearchMode,
  type SearchResponse,
  type SearchResultItem,
  type Span,
} from '../api'

const MODE_OPTIONS: { value: SearchMode; label: string; desc: string }[] = [
  { value: 'cascade', label: '自适应级联', desc: '推荐默认：高共识查询走本地 CPU 毫秒返回，疑难或低重叠查询自动升级 DeepSeek 精排与校准拒答' },
  { value: 'fast', label: '极速混合', desc: '仅运行本地 CPU 三模态召回 + DocTree 图传播（约 10–15 ms，零 API 消耗）' },
  { value: 'cpu_pro', label: '本地精排', desc: '三模态召回 + 本地 CPU 轻量交叉编码器重排 Top-15（约 130 ms，零 API 消耗）' },
  { value: 'quality', label: '深度精排', desc: '始终对 Top-25 智能摘录执行 DeepSeek 列表精排与严格拒答判定' },
]

const RANK_SRC_LABEL: Record<string, string> = {
  tri_modal_fast: '本地 CPU 三模态直出',
  cpu_mminilm: '本地 CPU 交叉编码器精排',
  llm_listwise: 'DeepSeek 列表精排',
}

const CONF_META: Record<string, { label: string; cls: string }> = {
  high: { label: '高置信', cls: 'ok' },
  medium: { label: '中置信', cls: 'run' },
  low: { label: '低置信', cls: 'warn' },
}

const DEGRADED_LABEL: Record<string, string> = {
  semantic_unavailable: '语义模型未就绪，当前仅使用全文 BM25F 索引',
  partial_semantic_index: '部分新文件语义向量正在后台构建',
  semantic_encode_failed: '查询向量编码失败，已降级为全文检索',
  llm_not_configured: '未配置 DeepSeek API key，已自动降级为本地检索',
  llm_rerank_failed: 'LLM 重排超时或失败，已自动回退本地排序',
  cpu_reranker_unavailable: '本地重排模型未就绪，已回退阶段一排序',
  cpu_rerank_failed: '本地重排异常，已回退阶段一排序',
  empty_index: '当前索引为空，请先上传文件或重建索引',
}

const FMT_BADGE: Record<string, string> = {
  pdf: 'PDF', png: '图片', jpg: '图片', jpeg: '图片', docx: 'Word', doc: 'Word', pptx: 'PPT', ppt: 'PPT',
  xlsx: 'Excel', xls: 'Excel', csv: 'CSV', html: 'HTML', htm: 'HTML', mhtml: 'HTML', mht: 'HTML',
  md: 'MD', markdown: 'MD',
}

function formatLocator(locs: Span[], fileType?: string): string {
  if (!locs?.length) return ''
  const l = locs[0]
  if (l.sheet) return `工作表「${l.sheet}」${l.cell_range || ''}`.trim()
  if (l.slide_no) return `幻灯片第 ${l.slide_no} 页`
  if (l.page && !['md', 'markdown', 'html', 'htm'].includes(fileType || '')) {
    const pages = Array.from(new Set(locs.map((x) => x.page).filter(Boolean)))
    return pages.length > 1 ? `第 ${pages[0]}–${pages[pages.length - 1]} 页` : `第 ${l.page} 页`
  }
  return ''
}

function highlightText(text: string, query: string) {
  const rawTokens = Array.from(
    new Set(
      (query || '')
        .trim()
        .split(/[\s,，。？！、；：/|]+/)
        .map((s) => s.trim())
        .filter((s) => s.length >= 2),
    ),
  )
  // 若整句没有空格分词，补充连续英文数字词与 2–4 字中文片段用于温和视觉高亮
  if (rawTokens.length <= 1 && query.trim().length >= 2) {
    const alnum = query.match(/[A-Za-z0-9._-]{2,}/g) || []
    rawTokens.push(...alnum)
  }
  const tokens = Array.from(new Set(rawTokens)).slice(0, 8)
  if (!tokens.length) return text
  const escaped = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const re = new RegExp(`(${escaped.join('|')})`, 'gi')
  const parts = text.split(re)
  return parts.map((part, i) => (i % 2 === 1 ? <mark key={i} className="hl-mark">{part}</mark> : part))
}

export default function Search() {
  const [sp, setSp] = useSearchParams()
  const initQ = sp.get('q') || ''
  const initKw = sp.get('kw') || ''
  const initMode = (sp.get('mode') as SearchMode) || 'cascade'
  const initProj = sp.get('project') || ''
  const initDoc = sp.get('doc') || ''

  const [query, setQuery] = useState(initQ)
  const [keywordsText, setKeywordsText] = useState(initKw)
  const [mode, setMode] = useState<SearchMode>(MODE_OPTIONS.some((m) => m.value === initMode) ? initMode : 'cascade')
  const [projScope, setProjScope] = useState(initProj)
  const [docScope, setDocScope] = useState(initDoc)
  const [topK, setTopK] = useState(10)

  const [projects, setProjects] = useState<ProjectItem[]>([])
  const [docs, setDocs] = useState<DocRow[]>([])
  const [idxStatus, setIdxStatus] = useState<IndexStatus | null>(null)
  const [res, setRes] = useState<SearchResponse | null>(null)
  const [agentRes, setAgentRes] = useState<AgentSearchResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [viewMode, setViewMode] = useState<'cards' | 'context' | 'agent'>('cards')
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const [copied, setCopied] = useState(false)

  const loadMeta = useCallback(() => {
    api.projects().then(setProjects).catch(() => {})
    api.docs().then(setDocs).catch(() => {})
    api.indexStatus().then(setIdxStatus).catch(() => {})
  }, [])

  useEffect(() => {
    loadMeta()
  }, [loadMeta])

  useEffect(() => {
    if (!idxStatus?.rebuilding) return
    const t = setInterval(() => api.indexStatus().then(setIdxStatus).catch(() => {}), 1500)
    return () => clearInterval(t)
  }, [idxStatus?.rebuilding])

  const executeSearch = useCallback(
    async (qText: string, kwStr: string, m: SearchMode, pId: string, dId: string, k: number) => {
      const trimmed = qText.trim()
      if (!trimmed) return
      const kwList = kwStr
        .split(/[\s,，、；;|]+/)
        .map((s) => s.trim())
        .filter(Boolean)
        .slice(0, 8)
      setBusy(true)
      setErr('')
      try {
        const pids = pId ? [pId] : undefined
        const [data, agData] = await Promise.all([
          api.search({
            query: kwList.length ? `${trimmed} ${kwList.join(' ')}` : trimmed,
            mode: m,
            top_k: k,
            project_ids: pids,
            doc_ids: dId ? [dId] : undefined,
          }),
          api.agentSearch({
            queries: [{ question: trimmed, keywords: kwList }],
            project_ids: pids,
            doc_ids: dId ? [dId] : undefined,
            mode: m,
          }),
        ])
        setRes(data)
        setAgentRes(agData)
      } catch (e: any) {
        setErr(e.message)
      } finally {
        setBusy(false)
      }
    },
    [],
  )

  // 当 URL 带 ?q= 进入（例如从文件库快捷搜索或从五栏看板返回）时自动检索
  useEffect(() => {
    const uq = sp.get('q') || ''
    const ukw = sp.get('kw') || ''
    const um = ((sp.get('mode') as SearchMode) || 'cascade')
    const up = sp.get('project') || ''
    const ud = sp.get('doc') || ''
    setProjScope(up)
    if (uq.trim()) {
      setQuery(uq)
      setKeywordsText(ukw)
      setMode(um)
      setDocScope(ud)
      executeSearch(uq, ukw, um, up, ud, topK)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sp])

  function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!query.trim()) return
    const next: Record<string, string> = { q: query.trim(), mode }
    if (keywordsText.trim()) next.kw = keywordsText.trim()
    if (projScope) next.project = projScope
    if (docScope) next.doc = docScope
    setSp(next, { replace: false })
  }

  const scopedDocs = useMemo(
    () => (projScope ? docs.filter((d) => (d.project_ids || ['default']).includes(projScope)) : docs),
    [docs, projScope],
  )

  const activeModeMeta = useMemo(
    () => MODE_OPTIONS.find((m) => m.value === mode) || MODE_OPTIONS[0],
    [mode],
  )

  function copyContext(txt?: string) {
    const target = txt ?? res?.assembled_context
    if (!target) return
    navigator.clipboard.writeText(target).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    }).catch(() => {})
  }

  return (
    <div className="page search-page">
      <div className="search-hero card">
        <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
          <div>
            <h1 className="page-title">知识库检索</h1>
            <p className="muted" style={{ margin: '4px 0 0' }}>
              基于 DocTree 七字段 BM25F + BGE-M3 子块三模态向量 + 树结构图传播与自适应级联重排，点击任意结果可直达五栏看板定位原文。
            </p>
          </div>
          {idxStatus && (
            <div className="idx-pill">
              {idxStatus.rebuilding ? (
                <span className="tag run">
                  索引构建中 ({idxStatus.progress.done}/{idxStatus.progress.total})…
                </span>
              ) : idxStatus.indexed_chunks > 0 ? (
                <span className={`tag ${idxStatus.semantic_complete ? 'ok' : 'warn'}`} title={`索引版本 ${idxStatus.index_version}`}>
                  已索引 {idxStatus.indexed_docs} 个文件 · {idxStatus.indexed_chunks} 个 chunk
                  {idxStatus.semantic_complete ? '（全文+语义就绪）' : '（全文就绪）'}
                </span>
              ) : (
                <span className="tag warn">暂无索引数据</span>
              )}
            </div>
          )}
        </div>

        <form className="search-bar-form" onSubmit={onSubmit}>
          <div className="search-input-row">
            <input
              className="input search-main-input"
              placeholder="输入完整自然语言问题（例如：H800 主力训练池主要承载哪些训练任务？）"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              autoFocus
            />
            <button className="btn primary search-submit-btn" disabled={busy || !query.trim()}>
              {busy ? '检索中…' : '检索'}
            </button>
          </div>

          <div className="row" style={{ gap: 8 }}>
            <span className="hint" style={{ whiteSpace: 'nowrap' }}>词面锚点词（可选）：</span>
            <input
              className="input"
              style={{ height: 30, fontSize: 12.5 }}
              placeholder="可选：补充精确型号、表格列名或书面专业同义词（空格或逗号分隔，如：H800-80G, 主力训练池, 承载任务）"
              value={keywordsText}
              onChange={(e) => setKeywordsText(e.target.value)}
            />
          </div>

          <div className="search-controls-row">
            <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
              <span className="hint">检索档位：</span>
              <div className="seg" role="group" aria-label="检索档位">
                {MODE_OPTIONS.map((m) => (
                  <button
                    key={m.value}
                    type="button"
                    className={mode === m.value ? 'on' : ''}
                    title={m.desc}
                    onClick={() => setMode(m.value)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="row" style={{ gap: 8, marginLeft: 'auto', flexWrap: 'wrap' }}>
              <label className="inline-filter">
                <span className="hint">所属项目：</span>
                <select
                  className="select compact-select"
                  value={projScope}
                  onChange={(e) => {
                    setProjScope(e.target.value)
                    setDocScope('')
                  }}
                >
                  <option value="">全部项目（全库检索）</option>
                  {projects.map((p) => (
                    <option key={p.project_id} value={p.project_id}>
                      {p.name}（{p.doc_count}）
                    </option>
                  ))}
                </select>
              </label>

              <label className="inline-filter">
                <span className="hint">文件范围：</span>
                <select className="select compact-select" value={docScope} onChange={(e) => setDocScope(e.target.value)}>
                  <option value="">{projScope ? `项目内全部文件（${scopedDocs.length}）` : `全部已索引文件（${scopedDocs.length}）`}</option>
                  {scopedDocs.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.file_name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="inline-filter">
                <span className="hint">返回条数：</span>
                <select className="select compact-select" value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
                  <option value={5}>Top 5</option>
                  <option value={10}>Top 10</option>
                  <option value={20}>Top 20</option>
                </select>
              </label>
            </div>
          </div>
          <div className="hint">{activeModeMeta.desc}</div>
        </form>
      </div>

      {err && <p className="err" role="alert">{err}</p>}

      {res && (
        <section className="search-results-area">
          <div className="telemetry-bar">
            <div className="row" style={{ flexWrap: 'wrap', gap: 10 }}>
              <span>
                共返回 <b>{res.results.length}</b> 条证据
              </span>
              <span className="muted">·</span>
              <span className="mono">
                总耗时 <b>{res.took_ms.total} ms</b>
                {(res.took_ms.encode != null || res.took_ms.sparse != null) && (
                  <span className="muted">
                    （编码 {res.took_ms.encode ?? 0}ms / 稀疏 {res.took_ms.sparse ?? 0}ms / 稠密 {res.took_ms.dense ?? 0}ms
                    {res.took_ms.rerank ? ` / 重排 ${res.took_ms.rerank}ms` : ''}）
                  </span>
                )}
              </span>
              {res.rank_source && (
                <>
                  <span className="muted">·</span>
                  <span className="tag">{RANK_SRC_LABEL[res.rank_source] || res.rank_source}</span>
                </>
              )}
              {res.confidence && (
                <span className={`tag ${CONF_META[res.confidence]?.cls || ''}`}>
                  整体{CONF_META[res.confidence]?.label || res.confidence}
                </span>
              )}
            </div>

            <div className="seg mini">
              <button className={viewMode === 'cards' ? 'on' : ''} onClick={() => setViewMode('cards')}>
                逐条证据卡片
              </button>
              {!res.abstained && res.assembled_context && (
                <button className={viewMode === 'context' ? 'on' : ''} onClick={() => setViewMode('context')}>
                  组装上下文
                </button>
              )}
              {agentRes && (
                <button className={viewMode === 'agent' ? 'on' : ''} onClick={() => setViewMode('agent')} title="预览 reducio_search MCP 工具返回给端侧 Agent 的完整结构化 Markdown">
                  Agent 交付视图（{agentRes.epistemic_status}）
                </button>
              )}
            </div>
          </div>

          {res.degraded.length > 0 && (
            <div className="degrade-note">
              {res.degraded.map((d) => DEGRADED_LABEL[d] || d).join('；')}
            </div>
          )}

          {res.abstained && viewMode !== 'agent' && (
            <div className="abstain-banner" role="status">
              <b>未在知识库中找到确切依据</b>
              <p>
                经置信度与分裂共形校准判定，当前知识库中没有可直接回答该问题的可靠证据。
                {res.results.length > 0 ? '下方仅列出语义/字面最接近的低置信参考片段供人工排查，请勿直接作为答案采信。' : ''}
              </p>
            </div>
          )}

          {viewMode === 'agent' && agentRes ? (
            <div className="card">
              <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
                <div className="row" style={{ gap: 8 }}>
                  <h2 className="section-title" style={{ margin: 0 }}>
                    MCP `reducio_search` 交付输出预览（{agentRes.formatted_markdown.length}
                    {agentRes.effective_budget ? ` / ${agentRes.effective_budget}` : ''} 字 · {agentRes.took_ms} ms）
                  </h2>
                  <span className={`tag ${agentRes.epistemic_status === 'HIGH' ? 'ok' : agentRes.epistemic_status === 'LOW_WITH_CLUES' ? 'warn' : 'run'}`}>
                    {agentRes.epistemic_status}
                  </span>
                </div>
                <button className="btn small" onClick={() => copyContext(agentRes.formatted_markdown)}>
                  {copied ? '已复制' : '复制 Agent 上下文'}
                </button>
              </div>
              <p className="hint" style={{ margin: 0 }}>
                此视图展示同机端侧 Agent 调用 MCP 工具 `reducio_search` 拿到的真实文本（含跨片整节/整表自动还原、本地原图绝对路径与置信度护栏指令）。
              </p>
              <pre className="assembled-pre">{agentRes.formatted_markdown}</pre>
            </div>
          ) : res.results.length === 0 ? (
            <div className="empty">没有匹配的片段。请尝试更换关键词，或确认目标文档已完成「构建索引」阶段。</div>
          ) : viewMode === 'context' && !res.abstained ? (
            <div className="card">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <h2 className="section-title" style={{ margin: 0 }}>
                  预算内条件合并上下文（{res.assembled_context.length} 字）
                </h2>
                <button className="btn small" onClick={() => copyContext(res.assembled_context)}>
                  {copied ? '已复制' : '复制全部上下文'}
                </button>
              </div>
              <p className="hint" style={{ margin: 0 }}>
                已按“小块检索、大块返回”策略自动合并同属一个切分单元的相邻分片，并附带文档出处与页码/工作表定位头。
              </p>
              <pre className="assembled-pre">{res.assembled_context}</pre>
            </div>
          ) : (
            <ol className="result-list">
              {res.results.map((item) => (
                <ResultCard
                  key={item.chunk_vid}
                  item={item}
                  query={res.query}
                  mode={res.mode}
                  isOpen={!!expanded[item.chunk_vid]}
                  onToggle={() => setExpanded((s) => ({ ...s, [item.chunk_vid]: !s[item.chunk_vid] }))}
                />
              ))}
            </ol>
          )}
        </section>
      )}
    </div>
  )
}

function ResultCard({
  item,
  query,
  mode,
  isOpen,
  onToggle,
}: {
  item: SearchResultItem
  query: string
  mode: SearchMode
  isOpen: boolean
  onToggle: () => void
}) {
  const locText = formatLocator(item.locators, item.file_type)
  const conf = CONF_META[item.confidence] || CONF_META.medium
  const imgRel = item.vlm_image_path || item.figure?.asset_path || ''
  const boardHref = `/doc/${item.doc_id}?chunk=${encodeURIComponent(item.chunk_vid)}&from_q=${encodeURIComponent(query)}&from_mode=${encodeURIComponent(mode)}`

  return (
    <li className={`result-card ${item.vlm_warning ? 'vlm-est' : ''}`}>
      <div className="rc-head">
        <span className="rc-rank">#{item.rank}</span>
        <span className="ftype">{FMT_BADGE[item.file_type] || item.file_type.toUpperCase()}</span>
        <Link to={boardHref} className="rc-doc-title" title={item.file_name}>
          {item.doc_title || item.file_name}
        </Link>
        {item.heading_path.length > 0 && (
          <span className="rc-breadcrumb">› {item.heading_path.join(' › ')}</span>
        )}
        <div className="rc-badges">
          {item.projects?.map((p) => (
            <span key={p.project_id} className="tag run" title="文件所属项目">
              {p.name}
            </span>
          ))}
          <span className="tag">{CHUNK_LABEL[item.kind] || item.kind}</span>
          {locText && <span className="tag">{locText}</span>}
          {item.matched_rows.length > 0 && (
            <span className="tag ok" title="行级定位器命中的数据行号（从1开始）">
              定位第 {item.matched_rows.join('、')} 行
            </span>
          )}
          {item.vlm_warning && (
            <span className="tag warn" title="该表格由视觉大模型从扫描件/图片估读还原，精确数值请打开原图核对">
              模型估读 · 请核对原图
            </span>
          )}
          {item.publish_state === 'needs_review' && (
            <span className="tag warn" title="文档解析完整度低于 95%，建议对照原文复核">
              待复核文档
            </span>
          )}
          <span className={`tag ${conf.cls}`}>{conf.label}</span>
        </div>
      </div>

      {imgRel && (
        <div className="rc-media">
          <img
            className="thumb"
            loading="lazy"
            src={api.assetUrl(item.doc_id, imgRel)}
            alt={item.doc_title}
          />
        </div>
      )}

      <pre className="rc-snippet">
        {highlightText(isOpen ? item.body : item.snippet, query)}
      </pre>

      <div className="rc-foot">
        <div className="row" style={{ gap: 10, flexWrap: 'wrap' }}>
          <span className="mono hint">
            得分 {item.score.toFixed(3)} · BM25F {item.channel_scores.bm25f}
            {item.channel_scores.dense != null ? ` · 语义 ${item.channel_scores.dense.toFixed(3)}` : ''}
          </span>
          {item.table_store_ref && (
            <span className="mono hint" title="已落库至本地 SQLite 结构化表">
              结构化表：{item.table_store_ref.split('/').pop()}
            </span>
          )}
          {item.part && item.part.length === 2 && (
            <span className="hint">章节分片 {item.part[0]}/{item.part[1]}</span>
          )}
        </div>
        <div className="row" style={{ gap: 8 }}>
          <button type="button" className="btn small ghost" onClick={onToggle}>
            {isOpen ? '收起完整块' : `展开完整块（${item.body.length} 字）`}
          </button>
          <Link to={boardHref} className="btn small">
            打开五栏看板定位原文 ›
          </Link>
        </div>
      </div>
    </li>
  )
}
