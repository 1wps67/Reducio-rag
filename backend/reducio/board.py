"""对照看板的数据：把一个文件从原文件到 chunks 的每一层串成一张“血缘”表。

核心是 lineage：
  block_key  = "{page_idx}:{block_index}"      MinerU middle JSON 中的一个 block
  node_id    = DocTree 节点（spans 中带 block_index，所以能反查到 block）
  chunk_vid  = chunk（node_ids 中包含哪些节点）
看板上任意一层选中一项，都能高亮其他四层的对应项；没有下游的项就是“可能遗漏”。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import pipeline, registry
from .core.mineru_adapter import span_text


def _walk(nodes, depth=0):
    for n in nodes:
        yield n, depth
        yield from _walk(n.get("children", []), depth + 1)


def _block_key(page_idx, idx):
    return f"{page_idx}:{idx}"


def _span_keys(span):
    page = span.get("page") or span.get("slide_no")
    nref = span.get("native_ref") or ""
    # native_ref = [doc:xxx/]tier:x/page:N/block:M，N、M 都从 1 开始（与 mineru read 一致）；sheet 类型也带 native_ref
    if span.get("block_index") is not None and "page:" in nref:
        return _block_key(int(nref.split("page:")[1].split("/")[0]) - 1, span["block_index"])
    if "page:" in nref and "block:" in nref:
        p = int(nref.split("page:")[1].split("/")[0]) - 1
        b = int(nref.split("block:")[1].split("/")[0]) - 1
        return _block_key(p, b)
    if page and span.get("block_index") is not None:
        return _block_key(page - 1, span["block_index"])
    return None


def board(doc_id: str) -> dict:
    doc = registry.get_doc(doc_id)
    if not doc:
        raise KeyError(doc_id)
    P = pipeline.paths(doc_id, doc["version"])
    out = {"doc": doc, "files": {}, "blocks": [], "tree": None, "chunks": [], "lineage": {}, "gate": None,
           "vlm_log": [], "tables": []}
    mj_file = P["mineru"] / "middle_json.json"
    mj = json.loads(mj_file.read_text(encoding="utf-8")) if mj_file.exists() else {}
    # ---------------- 解析层：MinerU blocks
    sizes = {p["page_idx"]: (p["width_pt"], p["height_pt"])
             for p in mj.get("extensions", {}).get("docvortex_layout", {}).get("pages", [])}
    for page in mj.get("pages", []):
        for b in page.get("blocks", []):
            body = next((c for c in b.get("content", []) if isinstance(c, dict) and c.get("type", "").endswith("_body")), {}) \
                if isinstance(b.get("content"), list) else {}
            out["blocks"].append({
                "key": _block_key(page["page_idx"], b["index"]), "page_idx": page["page_idx"], "index": b["index"],
                "type": b["type"], "level": b.get("level"), "bbox": b.get("bbox"),
                "line_range": b.get("line_range"),
                "continues_prev": b.get("continues_prev", False),
                "text": span_text(b)[:4000],
                "html": body.get("content") if isinstance(body.get("content"), str) and "<table" in body.get("content", "") else None,
                "image": body.get("image_path"),
            })
    out["page_sizes"] = {str(k): v for k, v in sizes.items()}
    out["parse_mode"] = mj.get("extensions", {}).get("mineru", {}).get("parse_mode")
    out["markdown_available"] = (P["mineru"] / "markdown.md").exists()

    # ---------------- DocTree
    if P["doctree"].exists():
        tree = json.loads(P["doctree"].read_text(encoding="utf-8"))
        out["tree"] = tree
    # ---------------- chunks
    chunks = pipeline.load_chunks(doc_id, doc["version"])
    out["chunks"] = chunks

    # ---------------- lineage
    node_blocks, block_nodes, node_chunks, chunk_blocks = {}, {}, {}, {}
    node_info = {}
    if out["tree"]:
        for n, depth in _walk(out["tree"]["body"]):
            keys = [k for k in (_span_keys(s) for s in n.get("spans", [])) if k]
            node_blocks[n["node_id"]] = keys
            for k in keys:
                block_nodes.setdefault(k, []).append(n["node_id"])
            node_info[n["node_id"]] = {"type": n["type"], "noise": (n.get("noise") or {}).get("type"),
                                       "needs": (n.get("attrs") or {}).get("needs") or [], "depth": depth}
    for c in chunks:
        bs = set()
        for nid in c["node_ids"]:
            node_chunks.setdefault(nid, []).append(c["chunk_vid"])
            bs.update(node_blocks.get(nid, []))
        chunk_blocks[c["chunk_vid"]] = sorted(bs)
    # 祖先节点（Section / Slide / Sheet）：把子孙的 chunk 也算进来，便于点标题时高亮整节
    if out["tree"]:
        def agg(n):
            acc = set(node_chunks.get(n["node_id"], []))
            for ch in n.get("children", []):
                acc |= agg(ch)
            if n["type"] in ("Section", "Slide", "Sheet", "List"):
                node_chunks.setdefault(n["node_id"], [])
                node_chunks[n["node_id"]] = sorted(set(node_chunks[n["node_id"]]) | acc)
            return acc
        for n in out["tree"]["body"]:
            agg(n)

    # 遗漏检查
    content_types = {"Paragraph", "List", "Table", "Figure", "Chart", "Notes", "Equation", "Code", "Comment"}
    gaps = {"blocks_without_node": [b["key"] for b in out["blocks"] if b["key"] not in block_nodes],
            "nodes_without_chunk": [nid for nid, i in node_info.items()
                                    if i["type"] in content_types and not i["noise"] and not node_chunks.get(nid)],
            "noise_nodes": [nid for nid, i in node_info.items() if i["noise"]],
            "needs_nodes": [nid for nid, i in node_info.items() if i["needs"]]}
    # PPT 的 page_footnote 会合并成 Notes：Notes 节点的 spans 覆盖了这些 block，不算遗漏
    out["lineage"] = {"block_nodes": block_nodes, "node_blocks": node_blocks, "node_chunks": node_chunks,
                      "chunk_blocks": chunk_blocks, "gaps": gaps}

    gate_f = P["gate"]
    out["gate"] = json.loads(gate_f.read_text(encoding="utf-8")) if gate_f.exists() else None
    if P["vlm_log"].exists():
        out["vlm_log"] = [json.loads(x) for x in P["vlm_log"].read_text(encoding="utf-8").splitlines()[-300:]]
    out["preview"] = _preview_kind(doc)
    if out["preview"] == "markdown":
        rf = pipeline.raw_file(doc)
        out["raw_text"] = rf.read_text(encoding="utf-8", errors="replace") if rf.is_file() else ""
    return out


def _preview_kind(doc):
    ext = doc["file_type"]
    if ext in ("png", "jpg", "jpeg"):
        return "image"
    if ext in ("md", "markdown"):
        return "markdown"
    if ext == "csv":
        return "none"
    return "pdf"


def markdown(doc_id):
    doc = registry.get_doc(doc_id)
    f = pipeline.paths(doc_id, doc["version"])["mineru"] / "markdown.md"
    return f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""


def asset_path(doc_id, rel: str) -> Path:
    doc = registry.get_doc(doc_id)
    base = pipeline.paths(doc_id, doc["version"])["mineru"].resolve()
    p = (base / rel).resolve()
    if base not in p.parents:
        raise PermissionError("路径越界")
    return p
