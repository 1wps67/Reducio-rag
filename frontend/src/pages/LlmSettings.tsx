import { useEffect, useState } from 'react'
import { api, type LlmConfig, type PromptItem } from '../api'

export default function LlmSettings() {
  const [cfg, setCfg] = useState<LlmConfig | null>(null)
  const [key, setKey] = useState('')
  const [cfgMsg, setCfgMsg] = useState<{ t: string; err?: boolean } | null>(null)
  const [prompts, setPrompts] = useState<{ active: Record<string, number>; items: PromptItem[]; user_vars: string[] } | null>(null)
  const [draft, setDraft] = useState<{ system: string; user_template: string; note: string }>({ system: '', user_template: '', note: '' })
  const [base, setBase] = useState<number | null>(null)
  const [pMsg, setPMsg] = useState<{ t: string; err?: boolean } | null>(null)
  const [usage, setUsage] = useState<any>(null)

  const loadPrompts = () =>
    api.prompts().then((p) => {
      setPrompts(p)
      const act = p.items.find((i) => i.version === p.active.vlm_enrich)
      if (act && base === null) {
        setDraft({ system: act.system, user_template: act.user_template, note: '' })
        setBase(act.version)
      }
    })
  useEffect(() => {
    api.llmConfig().then(setCfg)
    loadPrompts()
    api.usage().then(setUsage).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function saveCfg(e: React.FormEvent) {
    e.preventDefault()
    if (!cfg) return
    try {
      const typed = cfg.base_url.trim().replace(/\/+$/, '')
      const c = await api.saveLlmConfig({ ...cfg, ...(key ? { api_key: key } : {}) })
      setCfg(c)
      setKey('')
      setCfgMsg({ t: c.base_url !== typed ? `已保存。接口地址已规范为 ${c.base_url}` : '已保存' })
    } catch (e: any) {
      setCfgMsg({ t: e.message, err: true })
    }
  }
  async function test() {
    setCfgMsg({ t: '正在连接…' })
    try {
      if (cfg) {
        const c = await api.saveLlmConfig({ ...cfg, ...(key ? { api_key: key } : {}) })
        setCfg(c)
        setKey('')
      }
      const r = await api.testLlm()
      setCfgMsg({ t: `连接正常（设置已保存）：${r.model}，${r.latency_s} 秒` })
    } catch (e: any) {
      setCfgMsg({ t: e.message, err: true })
    }
  }
  async function savePrompt(activate: boolean) {
    try {
      await api.savePrompt({ ...draft, activate })
      setPMsg({ t: activate ? '已保存为新版本并启用。之后的图片补充会使用这个版本。' : '已保存为新版本（未启用）' })
      setBase(null)
      const p = await api.prompts()
      setPrompts(p)
      const top = p.items[0]
      setBase(top.version)
    } catch (e: any) {
      setPMsg({ t: e.message, err: true })
    }
  }
  function loadVersion(v: PromptItem) {
    setDraft({ system: v.system, user_template: v.user_template, note: '' })
    setBase(v.version)
  }
  const active = prompts?.active.vlm_enrich
  const baseItem = prompts?.items.find((i) => i.version === base)
  const dirty = baseItem && (baseItem.system !== draft.system || baseItem.user_template !== draft.user_template)

  return (
    <div className="page llm-page">
      <h1 className="page-title">模型与 Prompt</h1>
      <p className="muted lead">
        知识库只用 deepseek-flash 补充 MinerU flash 缺少的“看图”能力：插图描述、扫描件表格的行列结构、图表数据。这里的设置只影响图片补充，不影响解析和切分。
      </p>

      <div className="llm-grid">
        <form className="card" onSubmit={saveCfg}>
          <h2 className="section-title">连接与调用</h2>
          {!cfg ? <p className="muted">读取中…</p> : (
            <>
              <div className="kv"><span>模型</span><b className="mono">{cfg.model}</b></div>
              <label className="field"><span>接口地址（只填服务根地址，例如 https://api.deepseek.com；不要带 /chat/completions，系统会自动补上）</span>
                <input className="input mono" value={cfg.base_url} onChange={(e) => setCfg({ ...cfg, base_url: e.target.value })} />
              </label>
              <label className="field"><span>API key {cfg.api_key_set && <em className="muted">（当前 {cfg.api_key_hint}，留空表示不修改）</em>}</span>
                <input className="input mono" type="password" autoComplete="off" placeholder={cfg.api_key_set ? '••••••••' : 'sk-…'} value={key} onChange={(e) => setKey(e.target.value)} />
              </label>
              <div className="two">
                <label className="field"><span>并发数</span>
                  <input className="input" type="number" min={1} max={32} value={cfg.concurrency} onChange={(e) => setCfg({ ...cfg, concurrency: +e.target.value })} />
                </label>
                <label className="field"><span>超时（秒）</span>
                  <input className="input" type="number" min={10} value={cfg.timeout_s} onChange={(e) => setCfg({ ...cfg, timeout_s: +e.target.value })} />
                </label>
                <label className="field"><span>最大输出 token</span>
                  <input className="input" type="number" min={500} value={cfg.max_tokens} onChange={(e) => setCfg({ ...cfg, max_tokens: +e.target.value })} />
                </label>
                <label className="field"><span>失败重试次数</span>
                  <input className="input" type="number" min={0} max={5} value={cfg.max_retries} onChange={(e) => setCfg({ ...cfg, max_retries: +e.target.value })} />
                </label>
                <label className="field"><span>图片精度</span>
                  <select className="select" value={cfg.image_detail} onChange={(e) => setCfg({ ...cfg, image_detail: e.target.value })}>
                    <option value="original">original（原图）</option>
                    <option value="high">high</option>
                    <option value="auto">auto</option>
                    <option value="low">low（缩到 512×512）</option>
                  </select>
                </label>
                <label className="field"><span>temperature</span>
                  <input className="input" type="number" step={0.1} min={0} max={2} value={cfg.temperature} onChange={(e) => setCfg({ ...cfg, temperature: +e.target.value })} />
                </label>
              </div>
              <label className="check"><input type="checkbox" checked={cfg.thinking} onChange={(e) => setCfg({ ...cfg, thinking: e.target.checked })} />开启思考模式<span className="hint">（实测关闭时更快，表格还原准确率 98.1%）</span></label>
              <label className="check"><input type="checkbox" checked={cfg.json_mode} onChange={(e) => setCfg({ ...cfg, json_mode: e.target.checked })} />要求返回 JSON</label>
              <label className="check"><input type="checkbox" checked={cfg.auto_run} onChange={(e) => setCfg({ ...cfg, auto_run: e.target.checked })} />文件解析完成后自动做图片补充</label>
              <div className="row">
                <button className="btn primary">保存设置</button>
                <button type="button" className="btn" onClick={test}>测试连接</button>
                {cfgMsg && <span className={cfgMsg.err ? 'err' : 'note'}>{cfgMsg.t}</span>}
              </div>
            </>
          )}
        </form>

        <div className="card">
          <h2 className="section-title">调用统计</h2>
          {usage ? (
            <div className="usage">
              <div><b>{usage.calls}</b><span>张图片</span></div>
              <div><b>{usage.cached}</b><span>命中缓存</span></div>
              <div><b className={usage.failed ? 'err' : ''}>{usage.failed}</b><span>最近一次失败</span></div>
              <div><b>{(usage.input / 1000).toFixed(1)}K</b><span>输入 token</span></div>
              <div><b>{(usage.output / 1000).toFixed(1)}K</b><span>输出 token</span></div>
              <div><b>{usage.latency_p50 ?? '—'}</b><span>延迟中位数（秒）</span></div>
            </div>
          ) : <p className="muted">暂无数据</p>}
          <p className="hint">同一张图片在相同上下文（文档标题、章节、附近正文）和同一个 Prompt 版本下只请求一次，结果缓存在本地；上下文或 Prompt 版本变了会重新请求。没有得到可用结果的不缓存，可重试。</p>
        </div>
      </div>

      <section className="card prompt-card">
        <div className="row">
          <h2 className="section-title grow">图片补充 Prompt</h2>
          <span className="muted">正在编辑：基于 v{base}{dirty ? '（已修改）' : ''}</span>
        </div>
        <div className="prompt-grid">
          <div className="prompt-edit">
            <label className="field"><span>System</span>
              <textarea className="textarea" rows={22} value={draft.system} onChange={(e) => setDraft({ ...draft, system: e.target.value })} />
            </label>
            <label className="field"><span>User 模板（可用变量：{prompts?.user_vars.map((v) => `{${v}}`).join(' ')}；图片会附在这段文字之后）</span>
              <textarea className="textarea" rows={5} value={draft.user_template} onChange={(e) => setDraft({ ...draft, user_template: e.target.value })} />
            </label>
            <label className="field"><span>版本说明</span>
              <input className="input" placeholder="例如：表格任务要求保留合并单元格" value={draft.note} onChange={(e) => setDraft({ ...draft, note: e.target.value })} />
            </label>
            <div className="row">
              <button className="btn primary" disabled={!dirty} onClick={() => savePrompt(true)}>保存为新版本并启用</button>
              <button className="btn" disabled={!dirty} onClick={() => savePrompt(false)}>只保存</button>
              {pMsg && <span className={pMsg.err ? 'err' : 'note'}>{pMsg.t}</span>}
            </div>
          </div>
          <aside className="versions">
            <h3>版本</h3>
            <ul>
              {prompts?.items.map((v) => (
                <li key={v.version} className={v.version === base ? 'cur' : ''}>
                  <button className="linklike" onClick={() => loadVersion(v)}>v{v.version}</button>
                  {v.version === active ? <span className="tag ok">使用中</span> : (
                    <button className="btn small ghost" onClick={() => api.activatePrompt(v.version).then(() => api.prompts().then(setPrompts))}>启用</button>
                  )}
                  <div className="hint">{v.created_at.replace('T', ' ').slice(0, 16)}</div>
                  {v.note && <div className="vnote">{v.note}</div>}
                </li>
              ))}
            </ul>
          </aside>
        </div>
      </section>

      <Playground draft={draft} dirty={!!dirty} />
    </div>
  )
}

function Playground({ draft, dirty }: { draft: { system: string; user_template: string }; dirty: boolean }) {
  const [file, setFile] = useState<File | null>(null)
  const [task, setTask] = useState('describe')
  const [ctx, setCtx] = useState({ doc_title: '', heading_path: '', near_text: '' })
  const [out, setOut] = useState<any>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const preview = file ? URL.createObjectURL(file) : ''

  async function run() {
    if (!file) return
    setBusy(true)
    setErr('')
    setOut(null)
    try {
      const params: Record<string, string> = { task, ...ctx }
      if (dirty) {
        params.system = draft.system
        params.user_template = draft.user_template
      }
      setOut(await api.playground(file, params))
    } catch (e: any) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <section className="card">
      <h2 className="section-title">试跑一张图片</h2>
      <p className="hint">结果不会写入知识库。{dirty ? '当前用的是上面还没保存的草稿。' : '当前用的是正在使用的版本。'}</p>
      <div className="play">
        <div className="play-in">
          <input type="file" accept="image/png,image/jpeg,image/webp,image/gif" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          {preview && <img src={preview} alt="待识别的图片" className="play-img" />}
          <div className="two">
            <label className="field"><span>任务</span>
              <select className="select" value={task} onChange={(e) => setTask(e.target.value)}>
                <option value="describe">describe：描述图片</option>
                <option value="table">table：还原表格</option>
                <option value="chart">chart：还原图表数据</option>
              </select>
            </label>
            <label className="field"><span>文档标题</span><input className="input" value={ctx.doc_title} onChange={(e) => setCtx({ ...ctx, doc_title: e.target.value })} /></label>
            <label className="field"><span>章节路径</span><input className="input" value={ctx.heading_path} onChange={(e) => setCtx({ ...ctx, heading_path: e.target.value })} /></label>
            <label className="field"><span>附近正文</span><input className="input" value={ctx.near_text} onChange={(e) => setCtx({ ...ctx, near_text: e.target.value })} /></label>
          </div>
          <button className="btn primary" disabled={!file || busy} onClick={run}>{busy ? '识别中…' : '开始识别'}</button>
          {err && <p className="err">{err}</p>}
        </div>
        <div className="play-out">
          {out ? (
            <>
              <div className="hint">类型 {out.type} · 置信度 {out.confidence} · {out.latency_s} 秒 · 输入 {out.usage?.input} / 输出 {out.usage?.output} token · {out.prompt_version}</div>
              <h4>摘要</h4><p>{out.summary}</p>
              <h4>细节</h4><pre>{out.details}</pre>
              <h4>图中文字</h4><pre>{out.ocr_text}</pre>
            </>
          ) : <p className="muted">选择一张图片后点“开始识别”。</p>}
        </div>
      </div>
    </section>
  )
}
