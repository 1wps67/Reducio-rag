"""Reducio-rag 后端（FastAPI）。

两组互相独立的接口：
  /api/kb/*    知识库：导入、处理、对照看板数据、预览
  /api/llm/*   模型与 Prompt：deepseek-flash 连接配置、Prompt 版本、单图试跑
前端构建产物（frontend/dist）由同一个服务托管。
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import board, llm, pipeline, preview, registry, retrieval
from .settings import FRONTEND_DIST, KB_ROOT, MINERU_KIT, SOFFICE, SUPPORTED

registry.init()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # 启动时后台检查已完成切分但尚未建立索引的存量文档并自动补齐索引
    if getattr(retrieval.service, "_bound_kb", None) is None:
        retrieval.sync_missing_in_background()
    yield


app = FastAPI(title="Reducio-rag", version="1.1", lifespan=_lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

kb = APIRouter(prefix="/api/kb", tags=["knowledge-base"])
lm = APIRouter(prefix="/api/llm", tags=["llm"])


def _doc_or_404(doc_id):
    d = registry.get_doc(doc_id)
    if not d:
        raise HTTPException(404, "文件不存在")
    return d


# ================================================================ 知识库
@kb.get("/health")
def health():
    import platform
    import shutil
    from . import office
    from .settings import IS_MAC, soffice_install_hint
    mineru_ok = bool(shutil.which(MINERU_KIT) or Path(MINERU_KIT).exists())
    idx_st = retrieval.index_status()
    return {"kb_root": str(KB_ROOT), "platform": f"{platform.system()} {platform.machine()}", "is_mac": IS_MAC,
            "mineru_kit": MINERU_KIT, "mineru_ok": mineru_ok,
            "soffice": SOFFICE or "（未安装）", "soffice_ok": office.available(),
            "soffice_hint": "" if office.available() else "没有找到 LibreOffice：Office/HTML 原文件预览和 .doc/.ppt/.xls 转换不可用。"
                                                         + soffice_install_hint(),
            "llm_ready": llm.public_config()["api_key_set"], "formats": sorted(SUPPORTED),
            "index_ready": idx_st["indexed_chunks"] > 0 or idx_st["total_docs"] == 0,
            "indexed_chunks": idx_st["indexed_chunks"],
            "embed_model_ready": idx_st["embed_model_ready"]}


def _parse_project_ids_form(raw: str | None) -> list[str] | None:
    if not raw or not raw.strip():
        return None
    s = raw.strip()
    if s.startswith("["):
        import json
        arr = json.loads(s)
        return [str(x).strip() for x in arr if str(x).strip()] if isinstance(arr, list) else None
    return [x.strip() for x in s.split(",") if x.strip()]


@kb.get("/projects")
def get_projects():
    return registry.list_projects()


class ProjectCreateReq(BaseModel):
    name: str
    description: str = ""


class ProjectPatchReq(BaseModel):
    name: str | None = None
    description: str | None = None


class DocProjectsReq(BaseModel):
    project_ids: list[str] = Field(default_factory=list)


@kb.post("/projects")
def create_project(req: ProjectCreateReq):
    try:
        return registry.create_project(req.name, req.description)
    except ValueError as e:
        raise HTTPException(400, str(e))


@kb.patch("/projects/{project_id}")
def patch_project(project_id: str, req: ProjectPatchReq):
    try:
        return registry.update_project(project_id, name=req.name, description=req.description)
    except KeyError:
        raise HTTPException(404, "项目不存在")
    except ValueError as e:
        raise HTTPException(400, str(e))


@kb.delete("/projects/{project_id}")
def remove_project(project_id: str):
    try:
        affected_docs = registry.delete_project(project_id)
    except KeyError:
        raise HTTPException(404, "项目不存在")
    except ValueError as e:
        raise HTTPException(400, str(e))
    # 同步刷新原本挂载了该项目的文件在内存检索分区中的归属
    for did in affected_docs:
        d = registry.get_doc(did)
        if d:
            retrieval.sync_doc_projects(did, d.get("project_ids") or ["default"])
    return {"ok": True, "affected_docs": len(affected_docs)}


@kb.patch("/docs/{doc_id}/projects")
def set_doc_projects(doc_id: str, req: DocProjectsReq):
    _doc_or_404(doc_id)
    try:
        d = pipeline.set_doc_projects(doc_id, req.project_ids)
        d["running"] = pipeline.is_running(doc_id)
        return d
    except ValueError as e:
        raise HTTPException(400, str(e))


@kb.get("/docs")
def list_docs(project_id: str | None = None):
    docs = registry.list_docs(project_id=project_id)
    for d in docs:
        d["running"] = pipeline.is_running(d["doc_id"])
    return docs


@kb.post("/upload")
async def upload(files: list[UploadFile] = File(...), project_ids: str | None = Form(None)):
    try:
        pids = _parse_project_ids_form(project_ids)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"project_ids 格式不合法：{e}")
    res = []
    for f in files:
        try:
            res.append({"file": pipeline.safe_name(f.filename or "untitled"),
                        **pipeline.ingest_bytes(f.filename or "untitled", await f.read(), source="upload", project_ids=pids)})
        except ValueError as e:
            res.append({"file": f.filename, "error": str(e)})
    return res


class ScanReq(BaseModel):
    directory: str
    project_ids: list[str] | None = None


@kb.post("/scan")
def scan(req: ScanReq):
    try:
        return pipeline.scan_dir(req.directory, project_ids=req.project_ids)
    except ValueError as e:
        raise HTTPException(400, str(e))


class RunReq(BaseModel):
    from_stage: str = "parse"


@kb.post("/docs/{doc_id}/run")
def rerun(doc_id: str, req: RunReq):
    _doc_or_404(doc_id)
    if not pipeline.submit(doc_id, req.from_stage):
        raise HTTPException(409, "这个文件正在处理中")
    return {"ok": True}


class VlmReq(BaseModel):
    node_id: str | None = None
    force: bool = False


@kb.post("/docs/{doc_id}/vlm")
def rerun_vlm(doc_id: str, req: VlmReq):
    """对整个文件或单个节点重新做图片补充，然后重新切分（同步执行，单图约 3 秒）"""
    _doc_or_404(doc_id)
    try:
        state, info = pipeline.run_vlm(doc_id, req.node_id, req.force)
    except llm.LLMNotConfigured as e:
        raise HTTPException(400, str(e))
    registry.set_stage(doc_id, "vlm", state, info)
    registry.set_stage(doc_id, "chunk", "done", pipeline.rechunk(doc_id))
    idx_st, idx_info = retrieval.index_doc_safe(doc_id)
    s = pipeline.summary(doc_id)
    if idx_st != "done":
        s["warnings"] = list(s.get("warnings") or []) + [f"索引：{idx_info}"]
    registry.upsert_doc(doc_id, summary=s, status="done" if not s["warnings"] else "warn")
    return {"state": state, "info": info}


@kb.delete("/docs/{doc_id}")
def delete(doc_id: str):
    _doc_or_404(doc_id)
    pipeline.remove(doc_id)
    return {"ok": True}


@kb.get("/docs/{doc_id}")
def get_doc(doc_id: str):
    d = _doc_or_404(doc_id)
    d["running"] = pipeline.is_running(doc_id)
    return d


@kb.get("/docs/{doc_id}/board")
def get_board(doc_id: str):
    _doc_or_404(doc_id)
    try:
        return board.board(doc_id)
    except FileNotFoundError:
        raise HTTPException(409, "这个文件还没有处理完成")


@kb.get("/docs/{doc_id}/markdown", response_class=PlainTextResponse)
def get_md(doc_id: str):
    _doc_or_404(doc_id)
    return board.markdown(doc_id)


@kb.get("/docs/{doc_id}/asset")
def get_asset(doc_id: str, path: str):
    _doc_or_404(doc_id)
    try:
        p = board.asset_path(doc_id, path)
    except PermissionError:
        raise HTTPException(400, "路径不合法")
    if not p.exists():
        raise HTTPException(404, "图片不存在")
    return FileResponse(p)


@kb.get("/docs/{doc_id}/raw")
def get_raw(doc_id: str):
    d = _doc_or_404(doc_id)
    return FileResponse(pipeline.raw_file(d), filename=d["file_name"])


@kb.get("/docs/{doc_id}/preview/info")
def preview_info(doc_id: str):
    d = _doc_or_404(doc_id)
    from . import office
    try:
        return {"pages": preview.page_count(doc_id), "kind": board._preview_kind(d)}
    except office.SofficeMissing as e:
        return {"pages": 0, "kind": "none", "error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"pages": 0, "kind": "none", "error": f"预览生成失败：{e}"}


@kb.get("/docs/{doc_id}/preview/{page}.png")
def preview_page(doc_id: str, page: int, w: int = 1100):
    _doc_or_404(doc_id)
    return FileResponse(preview.page_png(doc_id, page, min(max(w, 400), 2000)))


@kb.get("/docs/{doc_id}/tables/{name}")
def table_rows(doc_id: str, name: str, limit: int = 200):
    import sqlite3
    if not name.startswith("t_"):
        raise HTTPException(400, "表名不合法")
    db = sqlite3.connect(KB_ROOT / "tables.sqlite")
    try:
        cur = db.execute(f"SELECT * FROM [{name}] LIMIT ?", (limit,))
        return {"columns": [c[0] for c in cur.description], "rows": cur.fetchall()}
    except sqlite3.OperationalError:
        raise HTTPException(404, "表不存在")
    finally:
        db.close()


# ================================================================ 索引与检索
class SearchReq(BaseModel):
    query: str
    mode: Literal["fast", "cascade", "cpu_pro", "quality"] = "cascade"
    top_k: int = Field(default=10, ge=1, le=50)
    project: str | list[str] | None = None
    project_ids: list[str] | None = None
    doc_ids: list[str] | None = None
    budget_chars: int = Field(default=6000, ge=500, le=24000)
    user_id: str | None = "local"
    user_groups: list[str] | None = None
    include_needs_review: bool = True


class RebuildReq(BaseModel):
    sync: bool = False


@kb.get("/index/status")
def get_index_status():
    return retrieval.index_status()


@kb.post("/index/rebuild")
def post_index_rebuild(req: RebuildReq | None = None):
    return retrieval.rebuild_all(sync=bool(req and req.sync))


class SubQueryItem(BaseModel):
    question: str
    keywords: list[str] = Field(default_factory=list)


class AgentSearchReq(BaseModel):
    queries: list[SubQueryItem] = Field(min_length=1, max_length=4)
    project: str | list[str] | None = None
    project_ids: list[str] | None = None
    doc_filter: str | None = None
    doc_ids: list[str] | None = None
    mode: Literal["fast", "cascade", "cpu_pro", "quality"] = "cascade"
    budget_chars: int | None = Field(default=None, ge=1500, le=15000)
    top_k_per_query: int = Field(default=5, ge=2, le=12)
    user_id: str | None = "local"
    user_groups: list[str] | None = None
    include_needs_review: bool = True


@kb.post("/agent/search")
def post_agent_search(req: AgentSearchReq):
    try:
        return retrieval.agent_search(
            queries=[q.model_dump() for q in req.queries],
            project=req.project,
            project_ids=req.project_ids,
            doc_filter=req.doc_filter,
            doc_ids=req.doc_ids,
            mode=req.mode,
            budget_chars=req.budget_chars,
            top_k_per_query=req.top_k_per_query,
            user_id=req.user_id,
            user_groups=req.user_groups,
            include_needs_review=req.include_needs_review,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


@kb.post("/search")
def post_search(req: SearchReq):
    try:
        pids = (
            registry.normalize_project_ids(req.project_ids)
            if req.project_ids
            else registry.resolve_project_selector(req.project)
        )
        return retrieval.search(
            query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            project_ids=pids,
            doc_ids=req.doc_ids,
            budget_chars=req.budget_chars,
            user_id=req.user_id,
            user_groups=req.user_groups,
            include_needs_review=req.include_needs_review,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


# ================================================================ 模型与 Prompt
@lm.get("/config")
def get_config():
    return llm.public_config()


class ConfigReq(BaseModel):
    base_url: str | None = None
    api_key: str | None = None
    thinking: bool | None = None
    image_detail: str | None = None
    json_mode: bool | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: int | None = None
    concurrency: int | None = None
    max_retries: int | None = None
    auto_run: bool | None = None


@lm.put("/config")
def put_config(req: ConfigReq):
    patch = {k: v for k, v in req.model_dump().items() if v is not None}
    if "image_detail" in patch and patch["image_detail"] not in ("original", "high", "low", "auto"):
        raise HTTPException(400, "image_detail 只能是 original / high / low / auto")
    if "concurrency" in patch and not 1 <= patch["concurrency"] <= 32:
        raise HTTPException(400, "并发数需在 1 到 32 之间")
    return llm.save_config(patch)


@lm.post("/test")
def test_conn():
    try:
        return llm.test_connection()
    except llm.LLMNotConfigured as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        cfg = llm.load_config()
        hint = {"NotFoundError": f"接口地址不对：当前请求的是 {cfg['base_url']}/chat/completions。DeepSeek 应填 https://api.deepseek.com",
                "AuthenticationError": "API key 无效或已过期，请重新填写",
                "PermissionDeniedError": "这个 API key 没有调用该模型的权限",
                "RateLimitError": "请求太频繁或余额不足，请稍后再试或检查账户余额",
                "APIConnectionError": "连不上接口地址，请检查网络或代理设置",
                "APITimeoutError": "连接超时，请检查网络"}.get(name, "")
        raise HTTPException(502, f"连接失败：{hint + '。' if hint else ''}（{name}: {str(e)[:200]}）")


@lm.get("/prompts")
def get_prompts():
    return llm.list_prompts()


class PromptReq(BaseModel):
    system: str
    user_template: str
    note: str = ""
    activate: bool = False


@lm.post("/prompts")
def new_prompt(req: PromptReq):
    try:
        return llm.save_prompt(req.system, req.user_template, req.note, req.activate)
    except ValueError as e:
        raise HTTPException(400, str(e))


@lm.post("/prompts/{version}/activate")
def activate(version: int):
    try:
        return llm.activate_prompt(version)
    except ValueError as e:
        raise HTTPException(400, str(e))


@lm.post("/playground")
async def playground(image: UploadFile = File(...), task: str = Form("describe"), system: str | None = Form(None),
                     user_template: str | None = Form(None), doc_title: str = Form(""), heading_path: str = Form(""),
                     near_text: str = Form("")):
    """不写入知识库：用一张图片试跑当前（或草稿）Prompt"""
    p = llm.active_prompt()
    draft = {**p, "system": system or p["system"], "user_template": user_template or p["user_template"],
             "version": p["version"] if not (system or user_template) else 0}
    with tempfile.NamedTemporaryFile(suffix=Path(image.filename or "x.png").suffix, delete=False) as t:
        t.write(await image.read())
    try:
        return llm.call_vision(Path(t.name), {"doc_title": doc_title, "heading_path": heading_path, "page": "",
                                               "near_text": near_text, "task": task}, draft)
    except llm.LLMNotConfigured as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"{type(e).__name__}: {str(e)[:400]}")
    finally:
        Path(t.name).unlink(missing_ok=True)


@lm.get("/usage")
def usage():
    """汇总各文件 vlm_log。同一文件同一张图片只统计最近一次结果（重跑后旧的失败不再计入）"""
    import json
    tot = {"calls": 0, "cached": 0, "failed": 0, "input": 0, "output": 0, "latency": [], "requests_total": 0}
    for f in (KB_ROOT / "parsed").glob("*/*/vlm_log.jsonl"):
        latest = {}
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            r = json.loads(line)
            tot["requests_total"] += 1
            latest[r.get("node_id")] = r
            if not r.get("cached") and r.get("usage"):
                tot["input"] += r["usage"].get("input", 0); tot["output"] += r["usage"].get("output", 0)
                tot["latency"].append(r.get("latency_s") or 0)
        for r in latest.values():
            tot["calls"] += 1
            tot["cached"] += bool(r.get("cached"))
            tot["failed"] += bool(r.get("error"))
    lat = sorted(tot.pop("latency"))
    tot["latency_p50"] = lat[len(lat) // 2] if lat else None
    return tot


app.include_router(kb)
app.include_router(lm)


@app.exception_handler(FileNotFoundError)
def _fnf(_, exc):
    return JSONResponse({"detail": f"文件不存在：{exc}"}, status_code=404)


# ================================================================ 前端
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        if full_path:
            f = (FRONTEND_DIST / full_path).resolve()
            if f.is_relative_to(FRONTEND_DIST) and f.is_file():
                return FileResponse(f)
        return FileResponse(FRONTEND_DIST / "index.html")
