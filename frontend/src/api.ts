// 后端接口与数据类型
export type StageState = 'pending' | 'running' | 'done' | 'warn' | 'failed' | 'skipped'

export interface Summary {
  title?: string
  layout_kind?: string
  parse_mode?: string | null
  pages?: number
  nodes?: Record<string, number>
  noise?: number
  chunks?: number
  chunk_kinds?: Record<string, number>
  needs_left?: number
  vlm_done?: number
  uncovered?: number
  coverage?: number | null
  publish_state?: 'passed' | 'needs_review' | 'unmeasured' | null
  dup_uid?: number
  warnings?: string[]
}

export interface ProjectItem {
  project_id: string
  name: string
  description: string
  doc_count: number
  chunk_count: number
  created_at: string
  updated_at: string
}

export interface DocProjectBadge {
  project_id: string
  name: string
}

export interface DocRow {
  doc_id: string
  file_name: string
  file_type: string
  source: string
  version: string
  status: string
  stage: string
  error: string
  stages: Record<string, { state: StageState; info?: string; at?: string }>
  summary: Summary
  created_at: string
  updated_at: string
  running?: boolean
  project_ids?: string[]
  projects?: DocProjectBadge[]
  versions?: { version: string; size: number; created_at: string }[]
}

export interface Span {
  kind: string
  page?: number
  bbox?: number[]
  block_index?: number
  slide_no?: number
  sheet?: string
  cell_range?: string
  native_ref?: string
}

export interface TNode {
  node_id: string
  type: string
  text: string
  spans: Span[]
  children?: TNode[]
  attrs?: Record<string, any>
  noise?: { type: string; rule: string }
  parent_id?: string
  order?: number
  source?: Record<string, any>
}

export interface Block {
  key: string
  page_idx: number
  index: number
  type: string
  level?: number | null
  bbox?: number[] | null
  line_range?: [number, number] | null
  continues_prev: boolean
  text: string
  html?: string | null
  image?: string | null
}

export interface Chunk {
  chunk_vid: string
  chunk_uid: string
  content_hash: string
  doc_id: string
  version: string
  kind: string
  node_ids: string[]
  parent_section?: string | null
  order: number
  header: string
  body: string
  text_for_index: string
  text_for_llm: string
  locators: Span[]
  heading_path: string[]
  meta: Record<string, any>
  section_id?: string | null
  section_path_ids?: string[]
  member_sections?: string[]
  part?: number[]
  prev_vid?: string | null
  next_vid?: string | null
}

export interface BoardData {
  doc: DocRow
  blocks: Block[]
  tree: { title: string; layout_kind: string; body: TNode[]; assets?: Record<string, any>; meta?: Record<string, any>; warnings?: string[]; parse_runs?: any[] } | null
  chunks: Chunk[]
  lineage: {
    block_nodes: Record<string, string[]>
    node_blocks: Record<string, string[]>
    node_chunks: Record<string, string[]>
    chunk_blocks: Record<string, string[]>
    gaps: { blocks_without_node: string[]; nodes_without_chunk: string[]; noise_nodes: string[]; needs_nodes: string[] }
  }
  gate: { method: string; reference_count: number; coverage: number | null; threshold: number; missing: string[]; publish_state?: string; publish_label?: string } | null
  vlm_log: any[]
  preview: 'pdf' | 'image' | 'markdown' | 'none'
  raw_text?: string
  page_sizes: Record<string, [number, number]>
  parse_mode?: string | null
  markdown_available: boolean
}

export interface LlmConfig {
  provider: string
  base_url: string
  model: string
  api_key_set: boolean
  api_key_hint: string
  thinking: boolean
  image_detail: string
  json_mode: boolean
  temperature: number
  max_tokens: number
  timeout_s: number
  concurrency: number
  max_retries: number
  auto_run: boolean
}

export interface PromptItem {
  name: string
  version: number
  system: string
  user_template: string
  note: string
  created_at: string
}

export interface Health {
  kb_root: string
  mineru_ok: boolean
  soffice_ok: boolean
  soffice_hint?: string
  platform?: string
  is_mac?: boolean
  llm_ready: boolean
  formats: string[]
  index_ready?: boolean
  indexed_chunks?: number
  embed_model_ready?: boolean
}

export type SearchMode = 'cascade' | 'fast' | 'cpu_pro' | 'quality'

export interface SearchResultItem {
  rank: number
  chunk_vid: string
  chunk_uid: string
  doc_id: string
  version: string
  doc_title: string
  file_name: string
  file_type: string
  project_ids?: string[]
  projects?: DocProjectBadge[]
  kind: string
  order: number
  heading_path: string[]
  section_id?: string | null
  part?: number[]
  score: number
  rank_source: string
  confidence: 'high' | 'medium' | 'low'
  publish_state?: 'passed' | 'needs_review' | 'unmeasured' | null
  snippet: string
  body: string
  locators: Span[]
  matched_rows: number[]
  table_store_ref?: string | null
  grid_source?: string | null
  vlm_warning: boolean
  vlm_image_path?: string
  figure?: { node_id: string; asset_id: string; asset_path: string; summary: string } | null
  channel_scores: { bm25f: number; dense: number | null; rrf: number }
}

export interface SearchResponse {
  query: string
  normalized_query: string
  mode: SearchMode
  rank_source?: string
  index_version: string
  abstained: boolean
  confidence: 'high' | 'medium' | 'low'
  gate_score?: number
  degraded: string[]
  results: SearchResultItem[]
  assembled_context: string
  took_ms: { encode?: number; sparse?: number; dense?: number; rerank?: number; total: number }
}

export interface AgentSubqueryStat {
  index: number
  question: string
  keywords: string[]
  confidence: 'high' | 'medium' | 'low'
  abstained: boolean
  gate_score?: number
  rank_source: string
}

export interface AgentSearchResponse {
  epistemic_status: 'HIGH' | 'MEDIUM' | 'CONFLICT' | 'LOW_WITH_CLUES'
  abstained: boolean
  effective_budget?: number
  filter_fallback: boolean
  degraded: string[]
  kb_docs: string[]
  subquery_stats: AgentSubqueryStat[]
  evidences: Record<string, any>[]
  formatted_markdown: string
  took_ms: number
}

export interface ProjectIndexStat {
  indexed_docs: number
  indexed_chunks: number
  semantic_chunks: number
  semantic_complete: boolean
}

export interface IndexStatus {
  index_version: string
  chunker_version: string
  indexed_docs: number
  total_docs: number
  chunked_docs: number
  indexed_chunks: number
  semantic_chunks: number
  sub_vectors: number
  project_partitions?: Record<string, number>
  project_stats?: Record<string, ProjectIndexStat>
  embed_model: string
  embed_model_ready: boolean
  cpu_reranker_ready: boolean
  semantic_complete: boolean
  rebuilding: boolean
  progress: { done: number; total: number }
  last_error: string
  report?: { ok: boolean; checked_at: string; checks: Record<string, boolean> } | null
}

async function j<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init)
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const d = await r.json()
      if (d.detail) msg = typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail)
    } catch {
      /* 非 JSON 错误体 */
    }
    throw new Error(msg)
  }
  const ct = r.headers.get('content-type') || ''
  return (ct.includes('json') ? r.json() : r.text()) as Promise<T>
}

const json = (body: unknown, method = 'POST'): RequestInit => ({
  method,
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  health: () => j<Health>('/api/kb/health'),
  projects: () => j<ProjectItem[]>('/api/kb/projects'),
  createProject: (name: string, description = '') => j<ProjectItem>('/api/kb/projects', json({ name, description })),
  updateProject: (id: string, patch: { name?: string; description?: string }) =>
    j<ProjectItem>(`/api/kb/projects/${id}`, json(patch, 'PATCH')),
  deleteProject: (id: string) => j<{ ok: boolean; affected_docs: number }>(`/api/kb/projects/${id}`, { method: 'DELETE' }),
  docs: (project_id?: string) => j<DocRow[]>(project_id ? `/api/kb/docs?project_id=${encodeURIComponent(project_id)}` : '/api/kb/docs'),
  doc: (id: string) => j<DocRow>(`/api/kb/docs/${id}`),
  setDocProjects: (id: string, project_ids: string[]) =>
    j<DocRow>(`/api/kb/docs/${id}/projects`, json({ project_ids }, 'PATCH')),
  board: (id: string) => j<BoardData>(`/api/kb/docs/${id}/board`),
  markdown: (id: string) => j<string>(`/api/kb/docs/${id}/markdown`),
  upload: (files: File[], project_ids?: string[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    if (project_ids && project_ids.length) {
      fd.append('project_ids', JSON.stringify(project_ids))
    }
    return j<{ file: string; doc_id?: string; error?: string; unchanged?: boolean; project_ids?: string[] }[]>(
      '/api/kb/upload',
      { method: 'POST', body: fd },
    )
  },
  scan: (directory: string, project_ids?: string[]) =>
    j<{ file: string; doc_id?: string; unchanged?: boolean; error?: string }[]>('/api/kb/scan', json({ directory, project_ids })),
  run: (id: string, from_stage = 'parse') => j(`/api/kb/docs/${id}/run`, json({ from_stage })),
  vlm: (id: string, node_id?: string, force = false) => j<{ state: string; info: string }>(`/api/kb/docs/${id}/vlm`, json({ node_id, force })),
  remove: (id: string) => j(`/api/kb/docs/${id}`, { method: 'DELETE' }),
  previewInfo: (id: string) => j<{ pages: number; kind: string; error?: string }>(`/api/kb/docs/${id}/preview/info`),
  previewUrl: (id: string, page: number, w = 900) => `/api/kb/docs/${id}/preview/${page}.png?w=${w}`,
  assetUrl: (id: string, path: string) => `/api/kb/docs/${id}/asset?path=${encodeURIComponent(path)}`,
  rawUrl: (id: string) => `/api/kb/docs/${id}/raw`,
  table: (id: string, name: string) => j<{ columns: string[]; rows: unknown[][] }>(`/api/kb/docs/${id}/tables/${name}`),
  indexStatus: () => j<IndexStatus>('/api/kb/index/status'),
  rebuildIndex: (sync = false) => j<{ started: boolean; report?: any }>('/api/kb/index/rebuild', json({ sync })),
  search: (params: {
    query: string
    mode?: SearchMode
    top_k?: number
    project_ids?: string[]
    doc_ids?: string[]
    budget_chars?: number
    include_needs_review?: boolean
  }) => j<SearchResponse>('/api/kb/search', json(params)),
  agentSearch: (params: {
    queries: { question: string; keywords?: string[] }[]
    project_ids?: string[]
    doc_filter?: string
    doc_ids?: string[]
    mode?: SearchMode
    budget_chars?: number
  }) => j<AgentSearchResponse>('/api/kb/agent/search', json(params)),

  llmConfig: () => j<LlmConfig>('/api/llm/config'),
  saveLlmConfig: (patch: Partial<LlmConfig> & { api_key?: string }) => j<LlmConfig>('/api/llm/config', json(patch, 'PUT')),
  testLlm: () => j<{ ok: boolean; latency_s: number; reply: string; model: string }>('/api/llm/test', { method: 'POST' }),
  prompts: () => j<{ active: Record<string, number>; items: PromptItem[]; user_vars: string[] }>('/api/llm/prompts'),
  savePrompt: (p: { system: string; user_template: string; note: string; activate: boolean }) => j('/api/llm/prompts', json(p)),
  activatePrompt: (v: number) => j(`/api/llm/prompts/${v}/activate`, { method: 'POST' }),
  usage: () => j<{ calls: number; cached: number; failed: number; input: number; output: number; latency_p50: number | null }>('/api/llm/usage'),
  playground: (img: File, params: Record<string, string>) => {
    const fd = new FormData()
    fd.append('image', img)
    Object.entries(params).forEach(([k, v]) => fd.append(k, v))
    return j<Record<string, any>>('/api/llm/playground', { method: 'POST', body: fd })
  },
}

export const STAGES = ['store', 'parse', 'enrich_native', 'doctree', 'gate', 'vlm', 'chunk', 'index'] as const
export const STAGE_LABEL: Record<string, string> = {
  store: '保存原文件',
  parse: 'MinerU 解析',
  enrich_native: '原生库补充',
  doctree: '生成 DocTree',
  gate: '完整度检查',
  vlm: '图片补充',
  chunk: '结构切分',
  index: '构建索引',
}

export const BLOCK_LABEL: Record<string, string> = {
  doc_title: '文档标题',
  paragraph_title: '标题',
  text: '段落',
  list: '列表',
  table: '表格',
  chart: '图表',
  image: '图片',
  page_footnote: '页脚注',
  footer: '页脚',
  page_header: '页眉',
  page_number: '页码',
  equation: '公式',
  code: '代码',
}

export const NODE_LABEL: Record<string, string> = {
  Section: '章节',
  Paragraph: '段落',
  List: '列表',
  ListItem: '列表项',
  Table: '表格',
  Figure: '图片',
  Chart: '图表',
  Slide: '幻灯片',
  Notes: '备注',
  Sheet: '工作表',
  Equation: '公式',
  Code: '代码',
  Comment: '批注',
}

export const CHUNK_LABEL: Record<string, string> = {
  text: '正文',
  section: '章节',
  table: '表格',
  chart: '图表',
  figure: '图片',
  slide_notes: '备注',
}

export const STATUS_LABEL: Record<string, string> = {
  queued: '排队中',
  running: '处理中',
  done: '完成',
  warn: '有告警',
  failed: '失败',
}
