"""Reducio-rag 索引构建与低延迟高 Recall 检索子系统。"""
from .agent_search import AgentSearchRunner
from .records import build_doc_records
from .search import VALID_MODES, SearchEngine, smart_excerpt
from .service import (
    agent_search,
    configure_for_kb,
    get_agent_runner,
    get_engine,
    get_store,
    index_doc,
    index_doc_safe,
    index_status,
    is_doc_indexed,
    rebuild_all,
    remove_doc,
    search,
    sync_doc_projects,
    sync_missing_in_background,
)
from .store import IndexStore
from .tokenize import norm_text, tokenize_search

__all__ = [
    "VALID_MODES",
    "AgentSearchRunner",
    "IndexStore",
    "SearchEngine",
    "agent_search",
    "build_doc_records",
    "configure_for_kb",
    "get_agent_runner",
    "get_engine",
    "get_store",
    "index_doc",
    "index_doc_safe",
    "index_status",
    "is_doc_indexed",
    "norm_text",
    "rebuild_all",
    "remove_doc",
    "search",
    "smart_excerpt",
    "sync_doc_projects",
    "sync_missing_in_background",
    "tokenize_search",
]
