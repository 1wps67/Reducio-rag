import { NavLink, Route, Routes, Navigate } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { api, type Health } from './api'
import Library from './pages/Library'
import Board from './pages/Board'
import LlmSettings from './pages/LlmSettings'
import Search from './pages/Search'

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null))
    const t = setInterval(() => api.health().then(setHealth).catch(() => {}), 15000)
    return () => clearInterval(t)
  }, [])
  return (
    <div className={`app ${health && !health.soffice_ok ? 'has-banner' : ''}`}>
      <header className="topbar">
        <NavLink to="/" className="brand">
          <img src="/favicon.svg" alt="" width={26} height={26} className="brand-logo" />
          <span className="brand-mark">Reducio<span>-rag</span></span>
        </NavLink>
        <nav className="nav">
          <NavLink to="/" end>文件库</NavLink>
          <NavLink to="/search">知识检索</NavLink>
          <NavLink to="/llm">模型与 Prompt</NavLink>
        </nav>
        <div className="spacer" />
        {health && (
          <div className="env" aria-label="运行环境">
            <span><i className="dot" style={{ background: health.mineru_ok ? 'var(--ok)' : 'var(--fail)' }} />MinerU flash</span>
            <span title={health.soffice_hint || ''}><i className="dot" style={{ background: health.soffice_ok ? 'var(--ok)' : 'var(--warn)' }} />LibreOffice 预览</span>
            <span><i className="dot" style={{ background: health.embed_model_ready ? 'var(--ok)' : 'var(--warn)' }} />BGE-M3 索引{health.indexed_chunks ? `（${health.indexed_chunks}）` : ''}</span>
            <span><i className="dot" style={{ background: health.llm_ready ? 'var(--ok)' : 'var(--warn)' }} />deepseek-flash</span>
          </div>
        )}
      </header>
      {health && !health.soffice_ok && <div className="banner">{health.soffice_hint}</div>}
      <main className="main">
        <Routes>
          <Route path="/" element={<Library health={health} />} />
          <Route path="/search" element={<Search />} />
          <Route path="/doc/:id" element={<Board />} />
          <Route path="/llm" element={<LlmSettings />} />
          <Route path="*" element={<Navigate to="/" />} />
        </Routes>
      </main>
    </div>
  )
}
