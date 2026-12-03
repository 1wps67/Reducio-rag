"""处理流水线：原文件 → MinerU flash（-f zip）→ 原生库补充 → DocTree → 完整度检查 → deepseek-flash 图片补充 → 结构切分。

每个阶段都写回 registry 的 stages，前端据此显示进度；任一阶段失败都会记录原因，不会静默跳过。
全部产物在本地 KB_ROOT 下：
  raw/{doc_id}/{version}/<原文件>
  parsed/{doc_id}/{version}/mineru/      MinerU zip 解压结果
  parsed/{doc_id}/{version}/doctree.json / chunks.jsonl / gate.json / vlm_log.jsonl
  preview/{doc_id}/{version}.pdf         LibreOffice 转出的预览 PDF
  tables.sqlite / vlm_cache/{sha1}.json
"""
from __future__ import annotations

import collections
import hashlib
import html as htmllib
import json
import re
import shutil
import sqlite3
import subprocess
import threading
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import llm, registry
from .core.mineru_adapter import (from_mineru_middle, docx_heading_levels, pptx_enrich, xlsx_enrich,
                                  mineru_html_full_body, span_text)
from .core.md_adapter import extract_markdown_reference_tokens, markdown_to_middle_json
from .core.chunker import Chunker
from .core.doctree import (Document, Node, Locator, SourceRef, NoiseTag, SCHEMA_VERSION, validate, Builder)
from . import office
from .settings import (
    COVERAGE_THRESHOLD,
    IS_MAC,
    IS_WIN,
    KB_ROOT,
    LEGACY_CONVERT,
    MINERU_KIT,
    SKIP_DIRS,
    SUPPORTED,
    WORKERS,
    scan_permission_hint,
)

DEFAULT_TITLES = {"PowerPoint 演示文稿", "PowerPoint Presentation", "Microsoft Word 文档", "Untitled"}
_pool = ThreadPoolExecutor(max_workers=WORKERS)
_running: set[str] = set()
_rlock = threading.Lock()
_db_lock = threading.Lock()


def doc_id_for(name: str, source: str = "") -> str:
    return "d_" + hashlib.md5(f"{source}|{name}".encode()).hexdigest()[:10]


def paths(doc_id: str, version: str) -> dict:
    p = KB_ROOT / "parsed" / doc_id / version
    return {"raw_dir": KB_ROOT / "raw" / doc_id / version, "parsed": p, "mineru": p / "mineru",
            "doctree": p / "doctree.json", "chunks": p / "chunks.jsonl", "gate": p / "gate.json",
            "vlm_log": p / "vlm_log.jsonl", "preview": KB_ROOT / "preview" / doc_id / f"{version}.pdf"}


def raw_file(doc: dict) -> Path:
    d = paths(doc["doc_id"], doc["version"])["raw_dir"]
    return d / doc["file_name"]


# ================================================================ 入口
def safe_name(name: str) -> str:
    """macOS 上的文件名常是 NFD（“文”被拆成多个码点），统一成 NFC；去掉路径分隔符和控制字符"""
    import unicodedata
    n = unicodedata.normalize("NFC", Path(name).name)
    n = re.sub(r'[\x00-\x1f/\\:]', "_", n).strip() or "untitled"
    return n


def ingest_bytes(name: str, data: bytes, source: str = "upload", project_ids: list[str] | None = None) -> dict:
    name = safe_name(name)
    if "." not in name:
        raise ValueError(f"无法识别格式（没有扩展名）：{name}")
    ext = name.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED:
        raise ValueError(f"不支持的格式：.{ext}")
    target_pids = registry.normalize_project_ids(project_ids)
    version = "v_" + hashlib.sha256(data).hexdigest()[:10]

    # 查找已有同名文档以实现：1) 完全相同字节内容跨项目直接共享挂载；2) 同项目内同名覆盖升级；3) 不同项目同名不同内容互不覆盖！
    same_name_docs = [d for d in registry.list_docs() if d["file_name"] == name]
    # 情况 A：库内已有完全相同内容的文件且切分产物完好 → 直接追加挂载目标项目并同步分区索引，免重解析重算！
    exact_hit = next(
        (
            d for d in same_name_docs
            if d.get("version") == version
            and d.get("status") in ("done", "warn")
            and paths(d["doc_id"], version)["chunks"].exists()
        ),
        None,
    )
    if exact_hit is not None:
        doc_id = exact_hit["doc_id"]
        merged_projs = registry.add_doc_projects(doc_id, target_pids)
        merged_pids = [p["project_id"] for p in merged_projs]
        from . import retrieval
        idx_st = (exact_hit.get("stages") or {}).get("index", {}).get("state")
        if idx_st in ("done", "warn") and retrieval.is_doc_indexed(doc_id, version):
            retrieval.sync_doc_projects(doc_id, merged_pids)
            return {"doc_id": doc_id, "version": version, "unchanged": True, "project_ids": merged_pids}
        if not is_running(doc_id):
            submit(doc_id, from_stage="index")
        return {"doc_id": doc_id, "version": version, "unchanged": True, "project_ids": merged_pids}

    # 情况 B：同一来源且与目标项目有交集的同名文档 → 作为该文档的新版本更新
    overlap_doc = next(
        (
            d for d in same_name_docs
            if d.get("source") == source and (set(d.get("project_ids") or []) & set(target_pids))
        ),
        None,
    )
    if overlap_doc is not None:
        doc_id = overlap_doc["doc_id"]
        merged_pids = list(dict.fromkeys((overlap_doc.get("project_ids") or []) + target_pids))
    else:
        # 情况 C：全新文档，或属于其他隔离项目的同名不同内容文件 → 生成互不冲突的 doc_id
        base_id = doc_id_for(name, source)
        if not registry.get_doc(base_id):
            doc_id = base_id
        else:
            proj_seed = f"{source}|{'_'.join(sorted(target_pids))}"
            doc_id = doc_id_for(name, proj_seed)
            salt = 1
            while registry.get_doc(doc_id) is not None:
                doc_id = doc_id_for(name, f"{proj_seed}|{salt}")
                salt += 1
        merged_pids = target_pids

    if is_running(doc_id):
        raise ValueError(f"{name} 正在处理中，请稍后再导入")
    raw_dir = paths(doc_id, version)["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / name).write_bytes(data)
    registry.upsert_doc(
        doc_id,
        file_name=name,
        file_type=ext,
        source=source,
        version=version,
        status="queued",
        error="",
        summary={},
        stages={s: {"state": "pending"} for s in registry.STAGES},
        project_ids=merged_pids,
    )
    registry.add_version(doc_id, version, "sha256:" + hashlib.sha256(data).hexdigest(), len(data))
    submit(doc_id)
    return {"doc_id": doc_id, "version": version, "unchanged": False, "project_ids": merged_pids}


def scan_dir(directory: str, project_ids: list[str] | None = None) -> list[dict]:
    import os
    import unicodedata
    expanded = os.path.expandvars(unicodedata.normalize("NFC", directory.strip().strip("'\"")))
    root = Path(expanded).expanduser()
    if not root.exists():
        raise ValueError(f"目录不存在：{root}")
    if not root.is_dir():
        raise ValueError(f"这不是一个目录：{root}")
    try:
        next(os.scandir(root), None)
    except PermissionError:
        raise ValueError(scan_permission_hint(root))
    out = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: out.append({"file": str(e.filename), "error": "没有读取权限"})):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            f = Path(dirpath) / fn
            if fn.startswith((".", "~$")) or f.suffix.lower().lstrip(".") not in SUPPORTED:
                continue
            rel = f.relative_to(root).as_posix()
            try:
                out.append({"file": rel, **ingest_bytes(fn, f.read_bytes(), source=unicodedata.normalize("NFC", str(f.parent)), project_ids=project_ids)})
            except (OSError, ValueError) as e:
                out.append({"file": rel, "error": str(e)})
    return out


def set_doc_projects(doc_id: str, project_ids: list[str] | None) -> dict:
    """上传后秒级修改文档所属项目（M:N），同步刷新内存分区快照，不触发重新解析或向量重算。"""
    doc = registry.get_doc(doc_id)
    if not doc:
        raise KeyError(doc_id)
    projs = registry.set_doc_projects(doc_id, project_ids)
    pids = [p["project_id"] for p in projs]
    from . import retrieval
    retrieval.sync_doc_projects(doc_id, pids)
    return registry.get_doc(doc_id)


def submit(doc_id: str, from_stage: str = "parse"):
    with _rlock:
        if doc_id in _running:
            return False
        _running.add(doc_id)
    registry.upsert_doc(doc_id, status="queued")
    _pool.submit(_run_safe, doc_id, from_stage)
    return True


def is_running(doc_id):
    return doc_id in _running


def _run_safe(doc_id, from_stage):
    try:
        run(doc_id, from_stage)
    except Exception as e:  # noqa: BLE001
        registry.upsert_doc(doc_id, status="failed", error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
    finally:
        with _rlock:
            _running.discard(doc_id)


# ================================================================ 主流程
def run(doc_id: str, from_stage: str = "parse"):
    doc = registry.get_doc(doc_id)
    P = paths(doc_id, doc["version"])
    src = raw_file(doc)
    ext = doc["file_type"]
    registry.upsert_doc(doc_id, status="running", error="")
    registry.set_stage(doc_id, "store", "done", f"{src.stat().st_size // 1024} KB")
    order = registry.STAGES
    start = order.index(from_stage) if from_stage in order else 1

    # 旧格式先转换
    work = src
    if ext in LEGACY_CONVERT:
        work = _convert_legacy(src, LEGACY_CONVERT[ext])

    # ---- 解析
    if start <= order.index("parse") or not (P["mineru"] / "middle_json.json").exists():
        _stage(doc_id, "parse", lambda: _parse(work, ext, P, doc.get("source") or ""))
    mj = json.loads((P["mineru"] / "middle_json.json").read_text(encoding="utf-8")) if (P["mineru"] / "middle_json.json").exists() else None

    # ---- DocTree（含原生库补充）
    if start <= order.index("doctree") or not P["doctree"].exists():
        d = _new_document(doc, src)
        _stage(doc_id, "enrich_native", lambda: _build(d, mj, work, ext, P), split_doctree=True)
        _stage(doc_id, "gate", lambda: _gate(d, work, ext, P))
        save_doctree(d, P)
    # ---- 图片补充
    cfg = llm.load_config()
    if start <= order.index("vlm"):
        if from_stage == "vlm" or cfg.get("auto_run"):
            _stage(doc_id, "vlm", lambda: run_vlm(doc_id))
        else:
            registry.set_stage(doc_id, "vlm", "skipped", "自动补充已关闭")
    # ---- 切分
    if start <= order.index("chunk") or not P["chunks"].exists():
        _stage(doc_id, "chunk", lambda: rechunk(doc_id))
    # ---- 构建索引（派生数据，故障隔离：失败标记 warn/failed 但不阻断文档与看板发布）
    from . import retrieval
    idx_st, idx_info = retrieval.index_doc_safe(doc_id)
    s = summary(doc_id)
    if idx_st != "done":
        s["warnings"] = list(s.get("warnings") or []) + [f"索引：{idx_info}"]
    registry.upsert_doc(doc_id, status="done" if not s["warnings"] else "warn", summary=s)
    _ensure_preview(doc_id)
    prune_old_versions(doc_id, doc["version"])


def prune_old_versions(doc_id: str, keep: str):
    """首版只保留最新版：新版本处理完成后，删除旧版本的原文件、解析产物和预览。
    新版本处理失败时不会走到这里，旧文件留在磁盘上便于排查。表格库在重建时已按 doc_id 清理。"""
    for sub in ("raw", "parsed"):
        base = KB_ROOT / sub / doc_id
        if base.is_dir():
            for v in base.iterdir():
                if v.name != keep:
                    shutil.rmtree(v, ignore_errors=True)
    pv = KB_ROOT / "preview" / doc_id
    if pv.is_dir():
        for f in pv.iterdir():
            if f.stem.lstrip("_") != keep:
                shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink(missing_ok=True)
    registry.prune_versions(doc_id, keep)


def _stage(doc_id, name, fn, split_doctree=False):
    registry.set_stage(doc_id, name, "running")
    try:
        info = fn() or ""
        state = "done"
        if isinstance(info, tuple):
            state, info = info
        registry.set_stage(doc_id, name, state, info)
        if split_doctree:
            registry.set_stage(doc_id, "doctree", "done", "")
    except llm.LLMNotConfigured as e:
        registry.set_stage(doc_id, name, "skipped", str(e))
    except Exception as e:
        registry.set_stage(doc_id, name, "failed", f"{type(e).__name__}: {e}")
        raise


# ================================================================ 各阶段
def _convert_legacy(src: Path, to: str) -> Path:
    return office.convert(src, to, src.parent / "_converted")


def _parse(work: Path, ext: str, P: dict, source: str = ""):
    P["mineru"].parent.mkdir(parents=True, exist_ok=True)
    if ext in ("md", "markdown"):
        raw_md = work.read_text(encoding="utf-8", errors="replace")
        P["mineru"].mkdir(parents=True, exist_ok=True)
        src_dir = Path(source) if source and source != "upload" and Path(source).is_dir() else None
        mj = markdown_to_middle_json(raw_md, asset_dir=P["mineru"], source_dir=src_dir)
        (P["mineru"] / "middle_json.json").write_text(json.dumps(mj, ensure_ascii=False), encoding="utf-8")
        (P["mineru"] / "markdown.md").write_text(raw_md, encoding="utf-8")
        nb = sum(len(p.get("blocks", [])) for p in mj.get("pages", []))
        return f"Markdown AST 直解 · {nb} 个 block"
    if ext in ("html", "htm"):
        mj = mineru_html_full_body(str(work))           # 关闭正文自动选择（MHTML 走 MinerU 原生 mhtml 解析）
        P["mineru"].mkdir(parents=True, exist_ok=True)
        (P["mineru"] / "middle_json.json").write_text(json.dumps(mj, ensure_ascii=False), encoding="utf-8")
        return "MinerU flash（HTML 完整 body）"
    if ext == "csv":
        P["mineru"].mkdir(parents=True, exist_ok=True)
        (P["mineru"] / "middle_json.json").write_text("{}", encoding="utf-8")
        return "CSV 直接由 pandas 读取"
    tmp = P["parsed"] / "_mineru_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    if not (Path(MINERU_KIT).exists() or shutil.which(MINERU_KIT)):
        raise RuntimeError(f"没有找到 mineru-kit（{MINERU_KIT}）。请用启动脚本启动服务，它会自动安装 MinerU")
    run_kwargs: dict = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 1800,
        "env": mineru_env(),
    }
    if IS_WIN and hasattr(subprocess, "CREATE_NO_WINDOW"):
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    r = subprocess.run([MINERU_KIT, "parse", str(work), "-o", str(tmp), "-f", "zip", "--tier", "flash"], **run_kwargs)
    if r.returncode != 0:
        raise RuntimeError("MinerU 解析失败：" + (r.stderr or r.stdout)[-600:])
    z = next(tmp.glob("*.zip"))
    shutil.rmtree(P["mineru"], ignore_errors=True)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(P["mineru"])
    shutil.rmtree(tmp, ignore_errors=True)
    mj = json.loads((P["mineru"] / "middle_json.json").read_text(encoding="utf-8"))
    mode = mj.get("extensions", {}).get("mineru", {}).get("parse_mode", "")
    nb = sum(len(p.get("blocks", [])) for p in mj.get("pages", []))
    return f"flash · parse_mode={mode} · {len(mj.get('pages', []))} 页 · {nb} 个 block"


def mineru_env() -> dict:
    """MinerU 子进程环境。
    flash 档位对 Office/HTML/文本型 PDF 不加载模型；扫描件/图片走 Flash OCR，需要 ONNX 小模型。
    macOS（Apple Silicon）上 MinerU 默认会选 torch+MPS，这里固定为 ONNX：不需要 torch，CPU 即可运行，和实测一致。
    用户已设置的环境变量优先。"""
    import os
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("MINERU_MODEL_SMALL_BACKEND", "onnx")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if IS_MAC:
        env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")   # 避免 macOS 上 fork 后 ObjC 运行时报错
    return env


def _new_document(doc: dict, src: Path) -> Document:
    raw = src.read_bytes()
    d = Document(SCHEMA_VERSION, doc["doc_id"], doc["version"], src.stem, doc["file_name"], doc["file_type"],
                 "sha256:" + hashlib.sha256(raw).hexdigest(), SUPPORTED[doc["file_type"]])
    d.meta["raw_path"] = src.relative_to(KB_ROOT).as_posix()
    d.meta["parsed_dir"] = (KB_ROOT / "parsed" / doc["doc_id"] / doc["version"] / "mineru").relative_to(KB_ROOT).as_posix()
    return d


def _build(d: Document, mj: dict, work: Path, ext: str, P: dict):
    notes = []
    if ext == "csv":
        _csv_to_doctree(d, work)
        notes.append("pandas → Sheet/Table，并写入 SQLite")
    else:
        pk = {"slides": "slide", "sheets": "sheet"}.get(d.layout_kind, "page")
        hl = docx_heading_levels(str(work)) if work.suffix.lower() == ".docx" else None
        sha = hashlib.sha256(work.read_bytes()).hexdigest()
        readable = ext not in ("html", "htm", "md", "markdown")      # HTML / Markdown 走原生完整解析，块号只在本系统内有效
        d.meta["mineru_read"] = {"sha256": sha, "short_id": sha[:7], "tier": "flash", "compatible": readable,
                                 "source": work.relative_to(KB_ROOT).as_posix() if work.is_relative_to(KB_ROOT) else work.name,
                                 "how": ("先 `mineru parse <source> --tier flash -p all` 把整份文件放进 MinerU 文档库"
                                         "（必须 -p all：默认只解析前 10 页，局部解析的分块与整份解析不同，块号会对不上），"
                                         "再 `mineru read <native_ref>` 回读；short_id 冲突时 MinerU 会加长前缀，以 sha256 为准")
                                        if readable else "HTML 使用完整 body 解析，块号只在本系统内有效"}
        from_mineru_middle(mj, d, page_kind=pk, asset_dir=str(P["mineru"]), heading_override=hl,
                           read_doc=f"doc:{sha[:7]}/" if readable else "")
        if hl:
            notes.append(f"python-docx 标题层级 {len(hl)} 个")
        if work.suffix.lower() == ".pptx":
            pptx_enrich(d, str(work)); notes.append("python-pptx 图表标题 / 隐藏页")
        if work.suffix.lower() == ".xlsx":
            with _db_lock:
                db = sqlite3.connect(KB_ROOT / "tables.sqlite")
                try:
                    _drop_doc_tables(db, d.doc_id)
                    xlsx_enrich(d, str(work), db)
                    db.commit()
                finally:
                    db.close()
            notes.append("openpyxl 区域 / 公式，已写入 SQLite")
    t = d.meta.get("title")
    first = next((n for n in d.body if n.type == "Section"), None)
    if t and t not in DEFAULT_TITLES:
        d.title = t
    elif first is not None:
        d.title = first.text
    elif d.body and d.body[0].type == "Slide" and d.body[0].attrs.get("title"):
        d.title = d.body[0].attrs["title"]
    errs = validate(d)
    if errs:
        d.warnings.append(f"结构校验 {len(errs)} 处问题：{errs[:3]}")
    return "；".join(notes) or "无需补充"


def _drop_doc_tables(db, doc_id):
    """删除这个文档写入的所有结构化表：按 t_{doc_id}_ 前缀，以及 DocTree 中登记的 table_store_ref"""
    names = {n for (n,) in db.execute("select name from sqlite_master where type='table'").fetchall()}
    drop = {n for n in names if n.startswith(f"t_{doc_id}_")}
    for f in (KB_ROOT / "parsed" / doc_id).glob("*/doctree.json"):
        drop |= set(re.findall(r'"table_store_ref":\s*"sqlite://kb/([^"]+)"', f.read_text(encoding="utf-8"))) & names
    for n in drop:
        db.execute(f"DROP TABLE IF EXISTS [{n}]")


def _csv_to_doctree(d: Document, path: Path):
    import pandas as pd
    df = pd.read_csv(path)
    b = Builder(d)
    sheet = b.new("Sheet", None, "sh0", text=path.name, spans=[Locator("sheet", sheet="(csv)")],
                  source=SourceRef("pandas", pd.__version__, None, "csv"), attrs={"sheet_name": "(csv)", "index": 0})
    tname = f"t_{d.doc_id}_csv"
    with _db_lock:
        db = sqlite3.connect(KB_ROOT / "tables.sqlite")
        try:
            _drop_doc_tables(db, d.doc_id)
            df.to_sql(tname, db, index=False, if_exists="replace")
            db.commit()
        finally:
            db.close()
    grid = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    b.new("Table", sheet, "sh0.t0", text=" ".join(map(str, df.columns)),
          spans=[Locator("sheet", sheet="(csv)", cell_range=f"R1:R{len(df) + 1}")],
          source=SourceRef("pandas", pd.__version__, None, "csv"),
          attrs={"grid": grid, "header_rows": 1, "columns": list(map(str, df.columns)), "n_data_rows": len(df),
                 "table_store_ref": f"sqlite://kb/{tname}", "caption": path.name})


# ---------------- 完整度检查
def _norm(s):
    s = htmllib.unescape(re.sub(r"<[^>]+>", "", s or ""))
    return re.sub(r"[\s　]+", "", s).translate(str.maketrans("：（），；", ":(),;"))


def _reference_lines(path: Path, ext: str) -> tuple[list[str], str]:
    if ext in ("docx", "doc"):
        import docx
        dd = docx.Document(str(path))
        cells = []
        for t in dd.tables:
            seen = {}                        # 合并单元格在 python-docx 里每个网格位置都会返回一次，按底层单元格去重
            for r in t.rows:                 # （保存元素引用：只存 id() 时代理对象被回收后地址会复用）
                for c in r.cells:
                    if id(c._tc) not in seen:
                        seen[id(c._tc)] = c._tc; cells += c.text.split("\n")
        return [x.text for x in dd.paragraphs] + cells, "python-docx 段落与表格（合并单元格只计一次）"
    if ext in ("pptx", "ppt"):
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        def w(ss):
            for s in ss:
                if s.shape_type == MSO_SHAPE_TYPE.GROUP:
                    yield from w(s.shapes)
                else:
                    yield s
        ref = []
        for s in Presentation(str(path)).slides:
            for sh in w(s.shapes):
                if sh.has_text_frame:
                    ref += [q.text for q in sh.text_frame.paragraphs]
                if getattr(sh, "has_table", False) and sh.has_table:
                    ref += [y for r in sh.table.rows for c in r.cells for y in c.text.split("\n")]
            if s.has_notes_slide:
                ref += s.notes_slide.notes_text_frame.text.split("\n")
        return ref, "python-pptx 文本框、表格与备注"
    if ext in ("xlsx", "xls"):
        import openpyxl
        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        try:
            return [str(c.value) for ws in wb for r in ws.iter_rows() for c in r if c.value is not None], "openpyxl 单元格值"
        finally:
            wb.close()
    if ext in ("md", "markdown"):
        raw_md = path.read_text(encoding="utf-8", errors="replace")
        return extract_markdown_reference_tokens(raw_md), "Markdown 原文词元（中文、英文标识符、多位数值）"
    if ext in ("html", "htm"):
        from bs4 import BeautifulSoup
        s = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
        for t in s(["style", "script"]):
            t.decompose()
        return re.findall(r"[一-鿿]{4,}|[A-Za-z_]{6,}", s.body.get_text(" ") if s.body else ""), "BeautifulSoup 可见文本词元"
    if ext == "csv":
        import csv
        with path.open(newline="", encoding="utf-8", errors="ignore") as f:
            return [c for row in csv.reader(f) for c in row], "csv 模块读取的单元格"
    if ext == "pdf":
        import pypdf
        txt = "".join((pg.extract_text() or "") for pg in pypdf.PdfReader(str(path)).pages)
        return re.findall(r"[一-鿿]{4,}|[A-Za-z]{4,}|\d{3,}", txt), "pypdf 文本层词元（中文、英文单词、数字）"
    return [], ""


def _gate(d: Document, work: Path, ext: str, P: dict):
    real_ext = work.suffix.lower().lstrip(".")
    ref, method = _reference_lines(work, real_ext)
    texts = []
    for n in _walk(d.body):
        texts += [n.text, n.attrs.get("html") or "", n.attrs.get("ocr_text") or "",
                  n.attrs.get("caption") or "", n.attrs.get("footnote") or ""]
        if isinstance(n.attrs.get("caption"), dict):
            texts.append(n.attrs["caption"].get("caption_text") or "")
        if n.attrs.get("alt_text"):
            texts.append(n.attrs["alt_text"])
        if n.attrs.get("grid") and not n.attrs.get("html"):          # CSV 等没有 HTML 的表：比对网格内容
            texts += [c for row in n.attrs["grid"] for c in row]
    m = _norm("".join(x for x in texts if isinstance(x, str)))
    # 按出现次数计：原文同一句出现两次而解析结果只有一次，算缺一次
    need = collections.Counter(_norm(r) for r in ref if _norm(r))
    first = {}
    for r in ref:
        first.setdefault(_norm(r), r)
    total = sum(need.values())
    missing, lost = [], 0
    for key, k in need.items():
        short = k - min(k, m.count(key))
        if short:
            lost += short
            missing.append(first[key] if short == k else f"{first[key]}（原文 {k} 处，解析结果只找到 {k - short} 处）")
    cov = round(1 - lost / total, 4) if total else None
    if not method:
        method = "无独立参照（扫描件 / 图片）"
    elif not total:
        method += "：没有可比对的文本（可能是扫描件）"
    publish = PUBLISH_UNMEASURED if cov is None else PUBLISH_PASSED if cov >= COVERAGE_THRESHOLD else PUBLISH_REVIEW
    res = {"method": method, "reference_count": total, "coverage": cov, "threshold": COVERAGE_THRESHOLD,
           "publish_state": publish, "publish_label": PUBLISH_LABEL[publish], "missing": missing[:200]}
    P["gate"].write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if cov is None:
        return "skipped", f"{res['method']}（{PUBLISH_LABEL[publish]}：请对照原文页面确认）"
    if cov < COVERAGE_THRESHOLD:
        d.warnings.append(f"完整度 {cov:.1%} 低于 {COVERAGE_THRESHOLD:.0%}，已照常发布并标为待复核")
        return "warn", f"{cov:.1%}（缺 {lost} 处）· 待复核"
    return "done", f"{cov:.1%}（缺 {lost} 处）"


# 发布状态：低于阈值照常发布，但标为待复核；无参照的标为未测
PUBLISH_PASSED, PUBLISH_REVIEW, PUBLISH_UNMEASURED = "passed", "needs_review", "unmeasured"
PUBLISH_LABEL = {PUBLISH_PASSED: "已通过", PUBLISH_REVIEW: "待复核", PUBLISH_UNMEASURED: "未测"}


def _walk(nodes):
    for n in nodes:
        yield n
        yield from _walk(n.children)


# ================================================================ DocTree 读写
def save_doctree(d: Document, P: dict):
    P["parsed"].mkdir(parents=True, exist_ok=True)
    P["doctree"].write_text(d.to_json(), encoding="utf-8")


def load_doctree(doc_id: str, version: str) -> Document:
    data = json.loads(paths(doc_id, version)["doctree"].read_text(encoding="utf-8"))

    def node(x):
        n = Node(node_id=x["node_id"], type=x["type"], parent_id=x.get("parent_id"), order=x.get("order", 0),
                 text=x.get("text", ""), spans=[Locator(**s) for s in x.get("spans", [])],
                 source=SourceRef(**x["source"]) if x.get("source") else None,
                 noise=NoiseTag(**x["noise"]) if x.get("noise") else None, attrs=x.get("attrs", {}))
        n.children = [node(c) for c in x.get("children", [])]
        return n
    d = Document(data["schema_version"], data["doc_id"], data["version"], data["title"], data["file_name"],
                 data["file_type"], data["content_hash"], data["layout_kind"], meta=data.get("meta", {}),
                 acl=data.get("acl", {}), assets=data.get("assets", {}), warnings=data.get("warnings", []))
    d.parse_runs = [SourceRef(**r) for r in data.get("parse_runs", [])]
    d.body = [node(x) for x in data["body"]]
    return d


# ================================================================ 图片补充（deepseek-flash）
def _md_grid(md):
    rows = [r.strip().strip("|").split("|") for r in (md or "").splitlines() if r.strip().startswith("|")]
    return [[c.strip() for c in r] for r in rows if not all(set(c.strip()) <= set("-: ") for c in r)]


def vlm_requests(d: Document, only_node: str | None = None, force=False):
    P = paths(d.doc_id, d.version)
    by_id = {n.node_id: n for n in _walk(d.body)}
    reqs = []
    for n in by_id.values():
        needs = n.attrs.get("needs") or []
        if only_node and n.node_id != only_node:
            continue
        if n.noise or (not needs and not (force and only_node)):
            continue
        if not needs and n.type not in ("Figure", "Table", "Chart"):
            continue
        rel = d.assets.get(n.attrs.get("asset_id", ""), {}).get("path") or n.attrs.get("image_ref")
        img = P["mineru"] / rel if rel else None
        if not img or not img.exists():
            continue
        task = {"vlm": "describe", "vlm_table": "table", "vlm_chart": "chart"}.get(
            needs[0] if needs else "", "table" if n.type == "Table" else "chart" if n.type == "Chart" else "describe")
        parent = by_id.get(n.parent_id)
        hp = (parent.attrs.get("heading_path") if parent and parent.type == "Section" else None) or ([parent.text] if parent else [])
        near = ""
        if parent:
            i = next((k for k, c in enumerate(parent.children) if c.node_id == n.node_id), 0)
            near = " ".join(c.text for c in parent.children[max(0, i - 2):i] if c.type in ("Paragraph", "List"))[:300]
        loc = n.spans[0] if n.spans else None
        reqs.append({"node": n, "image": img, "task": task, "sha1": hashlib.sha1(img.read_bytes()).hexdigest(),
                     "vars": {"doc_title": d.title, "heading_path": " > ".join(x for x in hp if x),
                              "page": (loc.page or loc.slide_no) if loc else "", "near_text": near, "task": task}})
    return reqs


def _vlm_grid(out: dict):
    """表格/图表任务的可用网格：至少一行表头加一行数据，且不全是“无法辨认”"""
    g = _md_grid(out.get("details"))
    if len(g) < 2 or not any(c and c != "[无法辨认]" for r in g[1:] for c in r):
        return None
    w = max(len(r) for r in g)
    return [r + [""] * (w - len(r)) for r in g]


def _vlm_usable(task: str, out: dict) -> bool:
    if "error" in out:
        return False
    if task in ("table", "chart"):
        return _vlm_grid(out) is not None
    return bool((out.get("summary") or "").strip() or (out.get("details") or "").strip() or out.get("type") == "decorative")


def _apply_vlm(n: Node, task: str, out: dict) -> bool:
    """把一次模型结果写回节点。返回是否得到可用结果：
    表格/图表任务必须解析出有效网格，描述任务必须有摘要或细节；否则保留待办（needs）、原始 OCR 和原图，下次可重试。
    原始 OCR 永不被模型输出覆盖：模型照录的文字只在节点原本没有 OCR 时补上（并记 ocr_source）。"""
    a = n.attrs
    ok = _vlm_usable(task, out)
    rec = {k: out.get(k) for k in ("type", "summary", "details", "entities", "keywords", "inferred",
                                   "confidence", "model", "prompt_version")}
    if not ok:
        a["vlm_last_failure"] = {"task": task, "reason": "没有解析出有效表格" if task in ("table", "chart") else "没有返回描述",
                                 "model": out.get("model"), "prompt_version": out.get("prompt_version")}
        return False
    a["vlm"] = rec
    a.pop("vlm_last_failure", None)
    if out.get("ocr_text") and (not a.get("ocr_text") or a.get("ocr_source")):
        a["ocr_text"], a["ocr_source"] = out["ocr_text"], out.get("model")
    if task in ("table", "chart"):
        a["grid"], a["header_rows"], a["grid_source"] = _vlm_grid(out), 1, "vlm"
        a["span_cells"] = []
    a["needs"] = []
    return True


def run_vlm(doc_id: str, only_node: str | None = None, force: bool = False):
    doc = registry.get_doc(doc_id)
    d = load_doctree(doc_id, doc["version"])
    P = paths(doc_id, doc["version"])
    reqs = vlm_requests(d, only_node, force)
    if not reqs:
        return "done", "没有需要补充的图片"
    cfg = llm.load_config()
    if not cfg.get("api_key"):
        raise llm.LLMNotConfigured("还没有设置 DeepSeek API key；需要补充的图片已保留标记")
    prompt = llm.active_prompt()
    cdir = KB_ROOT / "vlm_cache"
    pkey = f"{prompt['name']}@v{prompt['version']}"

    def one(r):
        f = cdir / f"{vlm_cache_key(r, pkey, cfg)}.json"
        if f.exists() and not force:
            return r, json.loads(f.read_text(encoding="utf-8")), True
        try:
            out = llm.call_vision(r["image"], r["vars"], prompt, cfg)
            if _vlm_usable(r["task"], out):        # 无效结果不缓存，重试时会重新请求
                f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            return r, out, False
        except Exception as e:  # noqa: BLE001
            return r, {"error": f"{type(e).__name__}: {str(e)[:300]}"}, False

    with ThreadPoolExecutor(max(1, int(cfg["concurrency"]))) as ex:
        results = list(ex.map(one, reqs))
    ok = fail = bad = cached = 0
    with P["vlm_log"].open("a", encoding="utf-8") as log:
        for r, out, hit in results:
            rec = {"node_id": r["node"].node_id, "task": r["task"], "image": r["image"].relative_to(P["mineru"]).as_posix(),
                   "sha1": r["sha1"], "cached": hit, **{k: out.get(k) for k in ("latency_s", "usage", "error", "prompt_version", "type")}}
            if "error" in out:
                fail += 1
            elif not _apply_vlm(r["node"], r["task"], out):
                bad += 1
                rec["error"] = r["node"].attrs["vlm_last_failure"]["reason"]
            else:
                ok += 1; cached += hit
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save_doctree(d, P)
    msg = f"{ok} 张完成（缓存 {cached}），{fail} 张调用失败" + (f"，{bad} 张没有得到可用结果（已保留待补充标记，可重试）" if bad else "")
    return ("warn" if fail or bad else "done"), msg


def vlm_cache_key(r: dict, pkey: str, cfg: dict) -> str:
    """缓存键 = 图片 + 任务 + 发给模型的上下文（标题/章节/页码/附近正文）+ 模型 + Prompt 版本。
    同一张图出现在不同章节或文档时，上下文不同就分别请求，避免描述串用。"""
    ctx = json.dumps({"task": r["task"], "vars": r["vars"], "model": cfg.get("model"), "detail": cfg.get("image_detail")},
                     ensure_ascii=False, sort_keys=True)
    return f"{r['sha1']}__{pkey}__{hashlib.sha1(ctx.encode()).hexdigest()[:12]}"


# ================================================================ 切分
def rechunk(doc_id: str):
    doc = registry.get_doc(doc_id)
    d = load_doctree(doc_id, doc["version"])
    cs = Chunker(d).run()
    dup = len(cs) - len({c.chunk_vid for c in cs})
    if dup:
        raise RuntimeError(f"切分产物中有 {dup} 个重复的 chunk_vid，已停止写出（写入键必须唯一）")
    P = paths(doc_id, doc["version"])
    with P["chunks"].open("w", encoding="utf-8") as f:
        for c in cs:
            f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")
    kinds = collections.Counter(c.kind for c in cs)
    return f"{len(cs)} 个 chunk（" + "、".join(f"{k} {v}" for k, v in kinds.items()) + "）"


def load_chunks(doc_id, version):
    f = paths(doc_id, version)["chunks"]
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def summary(doc_id: str) -> dict:
    doc = registry.get_doc(doc_id)
    P = paths(doc_id, doc["version"])
    d = load_doctree(doc_id, doc["version"])
    cs = load_chunks(doc_id, doc["version"])
    nodes = list(_walk(d.body))
    covered = {i for c in cs for i in c["node_ids"]}
    content_types = {"Paragraph", "List", "Table", "Figure", "Chart", "Notes", "Equation", "Code", "Comment"}
    leaf = [n for n in nodes if n.type in content_types]
    uncovered = [n for n in leaf if not n.noise and n.node_id not in covered]
    gate = json.loads(P["gate"].read_text(encoding="utf-8")) if P["gate"].exists() else {}
    return {"title": d.title, "layout_kind": d.layout_kind, "parse_mode": d.meta.get("parse_mode"),
            "pages": len({(s.page or s.slide_no or s.sheet) for n in nodes for s in n.spans}),
            "nodes": dict(collections.Counter(n.type for n in nodes)),
            "noise": sum(1 for n in nodes if n.noise), "chunks": len(cs),
            "chunk_kinds": dict(collections.Counter(c["kind"] for c in cs)),
            "needs_left": sum(1 for n in nodes if n.attrs.get("needs")),
            "vlm_done": sum(1 for n in nodes if n.attrs.get("vlm")),
            "uncovered": len(uncovered), "coverage": gate.get("coverage"),
            "publish_state": gate.get("publish_state") or (None if not gate else
                             PUBLISH_UNMEASURED if gate.get("coverage") is None else
                             PUBLISH_PASSED if gate["coverage"] >= COVERAGE_THRESHOLD else PUBLISH_REVIEW),
            "dup_uid": len(cs) - len({c["chunk_uid"] for c in cs}),
            "dup_vid": len(cs) - len({c["chunk_vid"] for c in cs}),
            "warnings": d.warnings + ([f"{len(uncovered)} 个内容节点没有进入任何 chunk"] if uncovered else [])}


# ================================================================ 预览 PDF
def _ensure_preview(doc_id):
    try:
        preview_pdf(doc_id)
    except Exception:  # noqa: BLE001  预览失败不影响主流程，看板里会提示原因
        traceback.print_exc()


def preview_pdf(doc_id: str) -> Path | None:
    """PDF 直接用原文件；Office / HTML 用 LibreOffice 转 PDF；图片和 CSV 不需要 PDF。"""
    doc = registry.get_doc(doc_id)
    src = raw_file(doc)
    ext = doc["file_type"]
    if ext == "pdf":
        return src
    if ext in ("png", "jpg", "jpeg", "csv", "md", "markdown"):
        return None
    out = paths(doc_id, doc["version"])["preview"]
    if out.exists():
        return out
    pdf = office.convert(src, "pdf", out.parent / f"_{doc['version']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(pdf), out)
    shutil.rmtree(pdf.parent, ignore_errors=True)
    return out


def remove(doc_id: str):
    doc = registry.get_doc(doc_id)
    if not doc:
        return
    for sub in ("raw", "parsed", "preview"):
        shutil.rmtree(KB_ROOT / sub / doc_id, ignore_errors=True)
    with _db_lock:
        db = sqlite3.connect(KB_ROOT / "tables.sqlite")
        try:
            _drop_doc_tables(db, doc_id)
            db.commit()
        finally:
            db.close()
    from . import retrieval
    retrieval.remove_doc(doc_id)
    registry.delete_doc(doc_id)


# 供 span_text 等在 api 中复用
__all__ = ["ingest_bytes", "scan_dir", "submit", "run_vlm", "rechunk", "load_doctree", "load_chunks", "summary",
           "preview_pdf", "paths", "raw_file", "remove", "span_text", "is_running"]
