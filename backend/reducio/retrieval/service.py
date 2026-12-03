"""检索服务运行时编排：单文档入库索引、全量后台重建、缺失索引启动自动补齐与统一检索入口。"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import traceback
from typing import Any

from .. import pipeline, registry, settings
from .agent_search import AgentSearchRunner
from .models import BGEM3TriModalEmbedder, MiniLMCrossReranker
from .records import build_doc_records
from .search import SearchEngine
from .store import IndexStore

_svc_lock = threading.RLock()
_bound_kb: Path | None = None
_embedder: Any = None
_cpu_reranker: Any = None
_store: IndexStore | None = None
_engine: SearchEngine | None = None
_agent_runner: AgentSearchRunner | None = None

_rebuild_lock = threading.Lock()
_rebuild_state: dict[str, Any] = {
    "rebuilding": False,
    "done": 0,
    "total": 0,
    "last_error": "",
    "last_report": None,
}


def configure_for_kb(
    kb_root: Path | None = None,
    *,
    embedder: Any = None,
    cpu_reranker: Any = None,
    auto_sync: bool = False,
):
    """绑定（或重绑测试隔离环境）知识库根目录与底层模型实例。"""
    global _bound_kb, _embedder, _cpu_reranker, _store, _engine, _agent_runner
    target_kb = Path(kb_root or settings.KB_ROOT).resolve()
    idx_dir = target_kb / "index"
    with _svc_lock:
        _bound_kb = target_kb
        _embedder = embedder if embedder is not None else BGEM3TriModalEmbedder()
        _cpu_reranker = cpu_reranker if cpu_reranker is not None else MiniLMCrossReranker()
        _store = IndexStore(idx_dir, embedder=_embedder, userdict_path=target_kb / "config" / "userdict.txt")
        _engine = SearchEngine(_store, cpu_reranker=_cpu_reranker)
        _agent_runner = AgentSearchRunner(_store, kb_root=target_kb, cpu_reranker=_cpu_reranker)
    if auto_sync:
        sync_missing_in_background()


def _ensure_initialized():
    cur_kb = Path(settings.KB_ROOT).resolve()
    if _store is None or _bound_kb != cur_kb:
        configure_for_kb(cur_kb)


def get_store() -> IndexStore:
    _ensure_initialized()
    assert _store is not None
    return _store


def get_engine() -> SearchEngine:
    _ensure_initialized()
    assert _engine is not None
    return _engine


def is_doc_indexed(doc_id: str, version: str) -> bool:
    snap = get_store().snapshot
    return any(r["doc_id"] == doc_id and r["version"] == version for r in snap.records)


def index_doc(doc_id: str) -> tuple[str, str]:
    """对已完成切分的单份文档构建/更新索引，返回 (stage_state, info_msg)。"""
    doc = registry.get_doc(doc_id)
    if not doc:
        raise KeyError(f"文档不存在：{doc_id}")
    ver = doc["version"]
    P = pipeline.paths(doc_id, ver)
    if not P["doctree"].is_file() or not P["chunks"].is_file():
        raise FileNotFoundError(f"文档 {doc_id} 尚未生成 doctree.json 或 chunks.jsonl")

    dtree = pipeline.load_doctree(doc_id, ver)
    chunks = pipeline.load_chunks(doc_id, ver)
    gate = json.loads(P["gate"].read_text(encoding="utf-8")) if P["gate"].is_file() else {}
    pub_state = gate.get("publish_state") or "passed"

    recs = build_doc_records(dtree, chunks, publish_state=pub_state)
    info = get_store().upsert_doc(doc_id, ver, recs, project_ids=doc.get("project_ids") or ["default"])

    n_c = info["chunks"]
    if info["semantic_ready"]:
        cache_note = f"，向量缓存复用 {info['cache_hits']}" if info["cache_hits"] else ""
        return "done", f"{n_c} 个 chunk · 全文+语义索引就绪（{info['elapsed_ms']:.0f} ms{cache_note}）"
    return "warn", f"{n_c} 个 chunk · 已建全文索引（语义向量模型未就绪，已自动降级）"


def index_doc_safe(doc_id: str) -> tuple[str, str]:
    """带异常隔离的单文档索引入口（供流水线与图片重跑调用，绝不向外抛异常阻断主流程）。"""
    from .. import retrieval as ret_pkg

    registry.set_stage(doc_id, "index", "running")
    try:
        st, info = ret_pkg.index_doc(doc_id)
        registry.set_stage(doc_id, "index", st, info)
        return st, info
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        registry.set_stage(doc_id, "index", "failed", err)
        traceback.print_exc()
        return "failed", err


def remove_doc(doc_id: str):
    try:
        get_store().remove_doc(doc_id)
    except Exception:  # noqa: BLE001
        traceback.print_exc()


def sync_doc_projects(doc_id: str, project_ids: list[str] | None):
    try:
        get_store().update_doc_projects(doc_id, project_ids)
    except Exception:  # noqa: BLE001
        traceback.print_exc()


def _run_rebuild_job(only_missing: bool = False) -> dict[str, Any]:
    global _rebuild_state
    docs = [
        d for d in registry.list_docs()
        if pipeline.paths(d["doc_id"], d["version"])["chunks"].is_file()
    ]
    if only_missing:
        docs = [
            d for d in docs
            if not is_doc_indexed(d["doc_id"], d["version"])
            or (d.get("stages") or {}).get("index", {}).get("state") not in ("done", "warn")
        ]
    with _rebuild_lock:
        if _rebuild_state["rebuilding"]:
            return {"started": False, "reason": "索引重建任务正在进行中", **_rebuild_state}
        _rebuild_state = {
            "rebuilding": True,
            "done": 0,
            "total": len(docs),
            "last_error": "",
            "last_report": _rebuild_state.get("last_report"),
        }

    try:
        # 清理注册表中已不存在的残留文档向量
        valid_ids = {d["doc_id"] for d in registry.list_docs()}
        existing_ids = {r["doc_id"] for r in get_store().snapshot.records}
        for stale_id in existing_ids - valid_ids:
            remove_doc(stale_id)

        for d in docs:
            st, info = index_doc_safe(d["doc_id"])
            s = pipeline.summary(d["doc_id"])
            if st != "done":
                s["warnings"] = list(s.get("warnings") or []) + [f"索引：{info}"]
            registry.upsert_doc(d["doc_id"], summary=s, status="done" if not s.get("warnings") else "warn")
            with _rebuild_lock:
                _rebuild_state["done"] += 1
                if st == "failed":
                    _rebuild_state["last_error"] = info

        rep = get_store().self_check()
        with _rebuild_lock:
            _rebuild_state["last_report"] = rep
        return {"started": True, "indexed": len(docs), "report": rep}
    finally:
        with _rebuild_lock:
            _rebuild_state["rebuilding"] = False


def rebuild_all(sync: bool = False) -> dict[str, Any]:
    _ensure_initialized()
    if sync:
        return _run_rebuild_job(only_missing=False)
    with _rebuild_lock:
        if _rebuild_state["rebuilding"]:
            return {"started": False, "reason": "索引重建任务正在进行中", **_rebuild_state}
    threading.Thread(target=_run_rebuild_job, kwargs={"only_missing": False}, daemon=True).start()
    return {"started": True, "background": True}


def sync_missing_in_background():
    """服务启动后自动检查已完成切分但尚未入索引的历史文档并在后台补齐索引。"""
    _ensure_initialized()
    threading.Thread(target=_run_rebuild_job, kwargs={"only_missing": True}, daemon=True).start()


def index_status() -> dict[str, Any]:
    st = get_store().status()
    all_docs = registry.list_docs()
    chunked_docs = sum(1 for d in all_docs if pipeline.paths(d["doc_id"], d["version"])["chunks"].is_file())
    rep = _rebuild_state.get("last_report")
    if rep is None and get_store().report_path.is_file():
        try:
            rep = json.loads(get_store().report_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            rep = None
    return {
        **st,
        "total_docs": len(all_docs),
        "chunked_docs": chunked_docs,
        "cpu_reranker_ready": bool(_cpu_reranker and _cpu_reranker.is_ready()),
        "rebuilding": _rebuild_state["rebuilding"],
        "progress": {"done": _rebuild_state["done"], "total": _rebuild_state["total"]},
        "last_error": _rebuild_state["last_error"],
        "report": rep,
    }


def search(**kwargs) -> dict[str, Any]:
    return get_engine().search(**kwargs)


def get_agent_runner() -> AgentSearchRunner:
    global _agent_runner
    _ensure_initialized()
    assert _store is not None
    if _agent_runner is None or _agent_runner.store is not _store or _agent_runner.kb_root != Path(settings.KB_ROOT).resolve():
        _agent_runner = AgentSearchRunner(_store, kb_root=Path(settings.KB_ROOT).resolve(), cpu_reranker=_cpu_reranker)
    return _agent_runner


def agent_search(**kwargs) -> dict[str, Any]:
    return get_agent_runner().run(**kwargs)
