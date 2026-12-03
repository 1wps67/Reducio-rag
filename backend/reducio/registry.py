"""文档与项目注册表（本地 SQLite）：支持多项目（M:N）细粒度分组、文档版本与各阶段状态管理。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3
import threading
from typing import Any

from .settings import KB_ROOT

DB = KB_ROOT / "registry.sqlite"
_lock = threading.RLock()
_initialized_db: str | None = None

DEFAULT_PROJECT_ID = "default"
DEFAULT_PROJECT_NAME = "默认项目"

STAGES = ["store", "parse", "enrich_native", "doctree", "gate", "vlm", "chunk", "index"]
STAGE_LABEL = {
    "store": "保存原文件",
    "parse": "MinerU 解析",
    "enrich_native": "原生库补充",
    "doctree": "生成 DocTree",
    "gate": "完整度检查",
    "vlm": "图片补充",
    "chunk": "结构切分",
    "index": "构建索引",
}


class ProjectResolveError(ValueError):
    def __init__(self, message: str, available_projects: list[dict[str, Any]]):
        super().__init__(message)
        self.available_projects = available_projects


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB, timeout=10.0, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("PRAGMA busy_timeout=5000;")
    return c


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init(force: bool = False):
    global _initialized_db
    db_key = str(DB)
    if not force and _initialized_db == db_key and DB.exists():
        return
    with _lock:
        if not force and _initialized_db == db_key and DB.exists():
            return
        with _conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS docs(
                  doc_id TEXT PRIMARY KEY, file_name TEXT, file_type TEXT, source TEXT,
                  version TEXT, status TEXT, stage TEXT, error TEXT,
                  stages TEXT, summary TEXT, created_at TEXT, updated_at TEXT);
                CREATE TABLE IF NOT EXISTS versions(
                  doc_id TEXT, version TEXT, content_hash TEXT, size INTEGER, created_at TEXT,
                  PRIMARY KEY(doc_id, version));
                CREATE TABLE IF NOT EXISTS projects(
                  project_id TEXT PRIMARY KEY,
                  name TEXT UNIQUE NOT NULL,
                  description TEXT NOT NULL DEFAULT '',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS doc_projects(
                  doc_id TEXT NOT NULL,
                  project_id TEXT NOT NULL,
                  PRIMARY KEY(doc_id, project_id));
                CREATE INDEX IF NOT EXISTS idx_doc_projects_pid ON doc_projects(project_id);
                """
            )
            ts = now()
            c.execute(
                "INSERT OR IGNORE INTO projects(project_id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (DEFAULT_PROJECT_ID, DEFAULT_PROJECT_NAME, "系统内置默认项目，未指定项目的文件自动归入此处", ts, ts),
            )
            # 平滑迁移：所有尚未绑定任何项目的历史存量文档自动挂载至 default 项目
            c.execute(
                """
                INSERT OR IGNORE INTO doc_projects(doc_id, project_id)
                SELECT d.doc_id, ? FROM docs d
                WHERE NOT EXISTS (SELECT 1 FROM doc_projects dp WHERE dp.doc_id = d.doc_id)
                """,
                (DEFAULT_PROJECT_ID,),
            )
        _initialized_db = db_key


# ================================================================ 项目（Projects）管理
def list_projects() -> list[dict[str, Any]]:
    init()
    with _conn() as c:
        rows = c.execute(
            """
            SELECT p.*,
                   COUNT(DISTINCT d.doc_id) AS doc_count,
                    GROUP_CONCAT(d.summary, '|||') AS summaries_blob
            FROM projects p
            LEFT JOIN doc_projects dp ON dp.project_id = p.project_id
            LEFT JOIN docs d ON d.doc_id = dp.doc_id
            GROUP BY p.project_id
            ORDER BY CASE WHEN p.project_id = 'default' THEN 0 ELSE 1 END, p.created_at ASC
            """
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        blob = d.pop("summaries_blob", None) or ""
        chunks_sum = 0
        if blob:
            for part in blob.split("|||"):
                if part:
                    try:
                        chunks_sum += int(json.loads(part).get("chunks") or 0)
                    except Exception:  # noqa: BLE001
                        pass
        d["doc_count"] = int(d.get("doc_count") or 0)
        d["chunk_count"] = chunks_sum
        out.append(d)
    return out


def get_project(project_id: str) -> dict[str, Any] | None:
    init()
    with _conn() as c:
        r = c.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
    return dict(r) if r else None


def create_project(name: str, description: str = "") -> dict[str, Any]:
    init()
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("项目名称不能为空")
    if len(clean_name) > 64:
        raise ValueError("项目名称不能超过 64 个字符")
    clean_desc = (description or "").strip()[:300]
    ts = now()
    pid = "p_" + hashlib.sha1(f"{clean_name}|{ts}".encode()).hexdigest()[:10]
    with _lock, _conn() as c:
        dup = c.execute("SELECT project_id FROM projects WHERE lower(name)=lower(?)", (clean_name,)).fetchone()
        if dup:
            raise ValueError(f"项目「{clean_name}」已存在")
        c.execute(
            "INSERT INTO projects(project_id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (pid, clean_name, clean_desc, ts, ts),
        )
    return {
        "project_id": pid,
        "name": clean_name,
        "description": clean_desc,
        "doc_count": 0,
        "chunk_count": 0,
        "created_at": ts,
        "updated_at": ts,
    }


def update_project(project_id: str, name: str | None = None, description: str | None = None) -> dict[str, Any]:
    init()
    cur = get_project(project_id)
    if not cur:
        raise KeyError(f"项目不存在：{project_id}")
    new_name = cur["name"] if name is None else name.strip()
    if not new_name:
        raise ValueError("项目名称不能为空")
    if project_id == DEFAULT_PROJECT_ID and new_name != cur["name"]:
        raise ValueError("系统默认项目名称不可修改")
    new_desc = cur["description"] if description is None else description.strip()[:300]
    ts = now()
    with _lock, _conn() as c:
        dup = c.execute(
            "SELECT project_id FROM projects WHERE lower(name)=lower(?) AND project_id<>?",
            (new_name, project_id),
        ).fetchone()
        if dup:
            raise ValueError(f"项目「{new_name}」已存在")
        c.execute(
            "UPDATE projects SET name=?, description=?, updated_at=? WHERE project_id=?",
            (new_name, new_desc, ts, project_id),
        )
    return next(p for p in list_projects() if p["project_id"] == project_id)


def delete_project(project_id: str) -> list[str]:
    """删除自定义项目；若某文件仅挂载在该项目下，自动将其归回 default 项目（返回受影响的 doc_id 列表）。"""
    init()
    if project_id == DEFAULT_PROJECT_ID:
        raise ValueError("系统内置默认项目不可删除")
    if not get_project(project_id):
        raise KeyError(f"项目不存在：{project_id}")
    with _lock, _conn() as c:
        affected = [r[0] for r in c.execute("SELECT doc_id FROM doc_projects WHERE project_id=?", (project_id,)).fetchall()]
        c.execute("DELETE FROM doc_projects WHERE project_id=?", (project_id,))
        for did in affected:
            left = c.execute("SELECT count(*) FROM doc_projects WHERE doc_id=?", (did,)).fetchone()[0]
            if left == 0:
                c.execute("INSERT OR IGNORE INTO doc_projects(doc_id, project_id) VALUES (?, ?)", (did, DEFAULT_PROJECT_ID))
        c.execute("DELETE FROM projects WHERE project_id=?", (project_id,))
    return affected


def normalize_project_ids(project_ids: list[str] | None) -> list[str]:
    """校验并去重 project_ids；为空时回退至 ['default']。"""
    init()
    cleaned = list(dict.fromkeys(str(p).strip() for p in (project_ids or []) if str(p).strip()))
    if not cleaned:
        return [DEFAULT_PROJECT_ID]
    with _conn() as c:
        existing = {r[0] for r in c.execute("SELECT project_id FROM projects").fetchall()}
    unknown = [p for p in cleaned if p not in existing]
    if unknown:
        raise ValueError(f"项目 ID 不存在：{unknown}")
    return cleaned


def resolve_project_selector(selector: str | list[str] | None) -> list[str] | None:
    """将用户或 Agent 传入的 project（ID、精确名称或无歧义名称子串）解析为 project_ids。
    传 None / '' / '*' / 'all' / [] 表示检索全部项目（返回 None）。
    若传入了非空选择器但无法匹配或存在多项目重名歧义，抛出 ProjectResolveError（绝不静默串味回退全库）。
    """
    if selector is None:
        return None
    raw_items = [selector] if isinstance(selector, str) else list(selector)
    tokens = [str(x).strip() for x in raw_items if str(x).strip()]
    if not tokens or tokens == ["*"] or [t.lower() for t in tokens] == ["all"]:
        return None

    projs = list_projects()
    by_id = {p["project_id"]: p for p in projs}
    by_name_lower = {p["name"].lower(): p for p in projs}

    resolved: list[str] = []
    for tok in tokens:
        tl = tok.lower()
        if tok in by_id:
            resolved.append(tok)
            continue
        if tl in by_name_lower:
            resolved.append(by_name_lower[tl]["project_id"])
            continue
        # 无歧义子串匹配
        substr_hits = [p for p in projs if tl in p["name"].lower()]
        if len(substr_hits) == 1:
            resolved.append(substr_hits[0]["project_id"])
        elif len(substr_hits) > 1:
            names = [p["name"] for p in substr_hits]
            raise ProjectResolveError(f"项目简称「{tok}」同时匹配多个项目 {names}，请指定完整项目名", projs)
        else:
            raise ProjectResolveError(f"未找到匹配的项目「{tok}」", projs)
    return list(dict.fromkeys(resolved))


def project_names_map() -> dict[str, str]:
    init()
    with _conn() as c:
        return {r["project_id"]: r["name"] for r in c.execute("SELECT project_id, name FROM projects").fetchall()}


def get_doc_projects(doc_id: str) -> list[dict[str, str]]:
    init()
    with _conn() as c:
        rows = c.execute(
            """
            SELECT p.project_id, p.name
            FROM doc_projects dp
            JOIN projects p ON p.project_id = dp.project_id
            WHERE dp.doc_id = ?
            ORDER BY CASE WHEN p.project_id = 'default' THEN 0 ELSE 1 END, p.created_at ASC
            """,
            (doc_id,),
        ).fetchall()
    if not rows:
        return [{"project_id": DEFAULT_PROJECT_ID, "name": DEFAULT_PROJECT_NAME}]
    return [dict(r) for r in rows]


def set_doc_projects(doc_id: str, project_ids: list[str] | None) -> list[dict[str, str]]:
    pids = normalize_project_ids(project_ids)
    with _lock, _conn() as c:
        c.execute("DELETE FROM doc_projects WHERE doc_id=?", (doc_id,))
        c.executemany(
            "INSERT OR IGNORE INTO doc_projects(doc_id, project_id) VALUES (?, ?)",
            [(doc_id, pid) for pid in pids],
        )
        c.execute("UPDATE docs SET updated_at=? WHERE doc_id=?", (now(), doc_id))
    return get_doc_projects(doc_id)


def add_doc_projects(doc_id: str, project_ids: list[str]) -> list[dict[str, str]]:
    pids = normalize_project_ids(project_ids)
    cur_pids = [p["project_id"] for p in get_doc_projects(doc_id)]
    # 若原先仅挂载在 default 且新挂载了具体业务项目，保留全部并集以符合 M:N 语义
    merged = list(dict.fromkeys(cur_pids + pids))
    return set_doc_projects(doc_id, merged)


# ================================================================ 文档（Docs）登记
def upsert_doc(doc_id, **kw):
    init()
    raw_pids = kw.pop("project_ids", None)
    validated_pids = normalize_project_ids(raw_pids) if raw_pids is not None else None
    default_pids = [DEFAULT_PROJECT_ID]
    with _lock, _conn() as c:
        row = c.execute("SELECT doc_id FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        kw["updated_at"] = now()
        for k in ("stages", "summary"):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = json.dumps(kw[k], ensure_ascii=False)
        if row is None:
            kw.setdefault("created_at", now())
            cols = ["doc_id"] + list(kw)
            c.execute(f"INSERT INTO docs({','.join(cols)}) VALUES({','.join('?' * len(cols))})", [doc_id, *kw.values()])
            pids = validated_pids if validated_pids is not None else default_pids
            c.executemany(
                "INSERT OR IGNORE INTO doc_projects(doc_id, project_id) VALUES (?, ?)",
                [(doc_id, pid) for pid in pids],
            )
        elif kw or validated_pids is not None:
            if kw:
                c.execute(f"UPDATE docs SET {','.join(k + '=?' for k in kw)} WHERE doc_id=?", [*kw.values(), doc_id])
            if validated_pids is not None:
                c.execute("DELETE FROM doc_projects WHERE doc_id=?", (doc_id,))
                c.executemany(
                    "INSERT OR IGNORE INTO doc_projects(doc_id, project_id) VALUES (?, ?)",
                    [(doc_id, pid) for pid in validated_pids],
                )


def add_version(doc_id, version, content_hash, size):
    with _lock, _conn() as c:
        c.execute("INSERT OR IGNORE INTO versions VALUES(?,?,?,?,?)", (doc_id, version, content_hash, size, now()))


def _row(r, proj_list: list[dict[str, str]] | None = None):
    if r is None:
        return None
    d = dict(r)
    for k in ("stages", "summary"):
        d[k] = json.loads(d[k]) if d.get(k) else ({} if k == "summary" else {})
    ps = proj_list if proj_list is not None else get_doc_projects(d["doc_id"])
    d["projects"] = ps
    d["project_ids"] = [p["project_id"] for p in ps]
    return d


def get_doc(doc_id):
    init()
    with _conn() as c:
        r = c.execute("SELECT * FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        if not r:
            return None
        d = _row(r)
        d["versions"] = [
            dict(v)
            for v in c.execute(
                "SELECT version, content_hash, size, created_at FROM versions WHERE doc_id=? ORDER BY created_at DESC",
                (doc_id,),
            )
        ]
        return d


def list_docs(project_id: str | None = None) -> list[dict[str, Any]]:
    init()
    with _conn() as c:
        proj_rows = c.execute(
            """
            SELECT dp.doc_id, p.project_id, p.name
            FROM doc_projects dp
            JOIN projects p ON p.project_id = dp.project_id
            ORDER BY CASE WHEN p.project_id = 'default' THEN 0 ELSE 1 END, p.created_at ASC
            """
        ).fetchall()
        proj_by_doc: dict[str, list[dict[str, str]]] = {}
        for pr in proj_rows:
            proj_by_doc.setdefault(pr["doc_id"], []).append({"project_id": pr["project_id"], "name": pr["name"]})

        if project_id:
            rows = c.execute(
                """
                SELECT d.* FROM docs d
                JOIN doc_projects dp ON dp.doc_id = d.doc_id
                WHERE dp.project_id = ?
                ORDER BY d.updated_at DESC
                """,
                (project_id,),
            ).fetchall()
        else:
            rows = c.execute("SELECT * FROM docs ORDER BY updated_at DESC").fetchall()

    default_fallback = [{"project_id": DEFAULT_PROJECT_ID, "name": DEFAULT_PROJECT_NAME}]
    return [_row(r, proj_by_doc.get(r["doc_id"]) or default_fallback) for r in rows]


def delete_doc(doc_id):
    with _lock, _conn() as c:
        c.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))
        c.execute("DELETE FROM versions WHERE doc_id=?", (doc_id,))
        c.execute("DELETE FROM doc_projects WHERE doc_id=?", (doc_id,))


def prune_versions(doc_id, keep):
    """首版只保留最新版：删除其它版本的登记"""
    with _lock, _conn() as c:
        c.execute("DELETE FROM versions WHERE doc_id=? AND version<>?", (doc_id, keep))


def set_stage(doc_id, stage, state, info=None):
    """state: pending | running | done | warn | failed | skipped"""
    d = get_doc(doc_id) or {}
    stages = d.get("stages") or {}
    stages[stage] = {"state": state, "info": info or "", "at": now()}
    upsert_doc(doc_id, stages=stages, stage=stage)
