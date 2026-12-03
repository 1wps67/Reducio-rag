"""从 DocTree 1.2 + Chunker v2 产物无损构造 IndexRecord（零修改兼容现行 chunker.py）。

核心职责：
  1. 无差别遍历 chunk.meta['parts'] 关联 DocTree 节点，修复 54%~67% 隐藏在 kind='section' 混合块中的表格与行区间；
  2. 提取 DocTree 高价值显著词（Paragraph.attrs.inline 加粗/链接、vlm.entities/keywords、Chart 系列名、全部表头列名）至 salient 字段；
  3. 保留完整未截断 ocr_text（修复 >500 字扫描表尾部词元丢失）；
  4. 对 >1250 字或含 ≥4 行结构化表格的块生成按需 DocTree 原子子向量文本（sub_passages）；
  5. 补齐 Document.acl、gate.publish_state 与隐藏页标记 is_hidden。
"""
from __future__ import annotations

import re
from typing import Any

from ..core.chunker import _full_merge, _span_map, row_serialize
from ..core.doctree import Document, Node

ASSET_TAG_RE = re.compile(r"\n?<asset:[^>]+>")
SUB_PASSAGE_CHAR_THRESHOLD = 1250
SUB_PASSAGE_MIN_TABLE_ROWS = 4


def _walk_nodes(nodes: list[Node]):
    for n in nodes:
        yield n
        yield from _walk_nodes(n.children)


def _dedup(items: list[str]) -> list[str]:
    return list(dict.fromkeys(x.strip() for x in items if x and str(x).strip()))


def extract_structured_table(node: Node, rows_slice: list[int] | None = None) -> dict[str, Any] | None:
    """对齐 Chunker._table_rows 口径，提取 1-based 行号与逐行 '列名=值' 序列化结构。"""
    grid = node.attrs.get("grid") or []
    hr = node.attrs.get("header_rows", 0)
    if not grid:
        return None
    if hr == 0:
        hr = 1
    spans = _span_map(node, grid)
    header = [
        "/".join(dict.fromkeys(str(x) for x in col if x)) or ("类别" if j == 0 else f"列{j + 1}")
        for j, col in enumerate(zip(*grid[:hr]))
    ]
    title_row = None
    if len(grid) > 2 and _full_merge(grid[0], spans.get(0, set())):
        title_row = str(grid[0][0])
        header = [str(x) for x in grid[1]]
        first = 2
    else:
        first = hr

    tagged: list[tuple[str, int]] = []
    group, group_row, used = "", None, True
    for i in range(first, len(grid)):
        if _full_merge(grid[i], spans.get(i, set())):
            if not used and group_row is not None:
                tagged.append(("", group_row))
            group, group_row, used = str(grid[i][0]), i, False
            continue
        tagged.append((group, i))
        used = True
    if not used and group_row is not None:
        tagged.append(("", group_row))

    grouped = any(g for g, _ in tagged)
    if grouped:
        header = ["分组"] + header
    body_rows = [([g] if grouped else []) + [str(x) for x in grid[i]] for g, i in tagged]
    copies = [{c + int(grouped) for c in spans.get(i, set())} for _, i in tagged]

    cap = " ".join(
        _dedup([
            str(node.attrs.get("caption") or ""),
            str(node.attrs.get("title") or ""),
            str(title_row or ""),
        ])
    )
    if rows_slice and len(rows_slice) == 2:
        lo, hi = max(0, int(rows_slice[0]) - 1), min(len(body_rows), int(rows_slice[1]))
    else:
        lo, hi = 0, len(body_rows)

    row_items = []
    for k, r in enumerate(body_rows[lo:hi]):
        row_no = lo + k + 1
        kv = row_serialize(header, r, copies[lo + k])
        if kv.strip():
            row_items.append({"row": row_no, "kv": kv})

    return {
        "node_id": node.node_id,
        "caption": cap,
        "header": [str(h) for h in header],
        "rows_range": [lo + 1, hi] if body_rows else [0, 0],
        "n_total_rows": len(body_rows),
        "row_items": row_items,
        "table_store_ref": node.attrs.get("table_store_ref"),
        "grid_source": node.attrs.get("grid_source") or node.attrs.get("origin") or "layout",
        "image_ref": node.attrs.get("image_ref"),
    }


def build_doc_records(doc: Document, chunks: list[dict[str, Any]], publish_state: str = "passed") -> list[dict[str, Any]]:
    """把一份文档的 DocTree 与 chunks.jsonl 组合为结构化 IndexRecord 列表。"""
    node_map: dict[str, Node] = {n.node_id: n for n in _walk_nodes(doc.body)}
    parent_hidden: set[str] = set()
    for top in doc.body:
        if top.type in ("Slide", "Sheet") and top.attrs.get("hidden"):
            for sub in _walk_nodes([top]):
                parent_hidden.add(sub.node_id)

    out: list[dict[str, Any]] = []
    for c in chunks:
        visited: set[str] = set()
        ref_nodes: list[Node] = []
        for nid in c.get("node_ids") or []:
            n = node_map.get(nid)
            if n is None:
                continue
            for sub in _walk_nodes([n]):
                if sub.node_id not in visited and not sub.noise:
                    visited.add(sub.node_id)
                    ref_nodes.append(sub)

        is_hidden = bool(ref_nodes) and all(n.node_id in parent_hidden for n in ref_nodes)

        bold_terms: list[str] = []
        vlm_terms: list[str] = []
        vlm_summaries: list[str] = []
        ocr_segments: list[str] = []
        captions: list[str] = []
        chart_terms: list[str] = []
        sheets: list[str] = []
        figure_info: dict[str, Any] | None = None

        for loc in c.get("locators") or []:
            if loc.get("sheet"):
                sheets.append(str(loc["sheet"]))

        for n in ref_nodes:
            for mk in n.attrs.get("inline") or []:
                t = (mk.get("text") or "").strip()
                if t and len(t) <= 60:
                    bold_terms.append(t)
            vlm = n.attrs.get("vlm")
            if isinstance(vlm, dict):
                for ent in (vlm.get("entities") or []) + (vlm.get("keywords") or []):
                    if ent and str(ent).strip():
                        vlm_terms.append(str(ent).strip())
                if vlm.get("summary"):
                    vlm_summaries.append(str(vlm["summary"]).strip())
            ocr = (n.attrs.get("ocr_text") or "").strip()
            if ocr:
                ocr_segments.append(ocr)
            cap = n.attrs.get("caption")
            if isinstance(cap, dict):
                cap = cap.get("caption_text") or ""
            if cap and str(cap).strip():
                captions.append(str(cap).strip())
            if n.attrs.get("title") and n.type in ("Table", "Chart"):
                captions.append(str(n.attrs["title"]).strip())
            if n.type == "Chart":
                chart_terms.extend(str(s) for s in (n.attrs.get("series_names") or []) if s)
                chart_terms.extend(str(cat) for cat in (n.attrs.get("categories") or [])[:30] if cat)
            if n.type == "Figure" and figure_info is None:
                aid = n.attrs.get("asset_id") or ""
                apath = (doc.assets.get(aid) or {}).get("path") or n.attrs.get("image_ref") or ""
                figure_info = {
                    "node_id": n.node_id,
                    "asset_id": aid,
                    "asset_path": apath,
                    "summary": (vlm.get("summary") if isinstance(vlm, dict) else "") or "",
                }

        tables_structured: list[dict[str, Any]] = []
        table_kv_lines: list[str] = []
        table_headers_flat: list[str] = []
        parts = (c.get("meta") or {}).get("parts") or []
        if parts:
            for p in parts:
                if p.get("type") in ("Table", "Chart"):
                    tnode = node_map.get(p["node_id"])
                    if tnode is not None:
                        tinfo = extract_structured_table(tnode, p.get("rows"))
                        if tinfo:
                            tables_structured.append(tinfo)
                            if tinfo["caption"]:
                                captions.append(tinfo["caption"])
                            table_headers_flat.extend(tinfo["header"])
                            table_kv_lines.extend(ri["kv"] for ri in tinfo["row_items"])
        else:
            # 兼容没有 meta.parts 的旧版 chunk
            for n in ref_nodes:
                if n.type in ("Table", "Chart"):
                    tinfo = extract_structured_table(n, (c.get("meta") or {}).get("rows"))
                    if tinfo:
                        tables_structured.append(tinfo)
                        if tinfo["caption"]:
                            captions.append(tinfo["caption"])
                        table_headers_flat.extend(tinfo["header"])
                        table_kv_lines.extend(ri["kv"] for ri in tinfo["row_items"])

        body_clean = ASSET_TAG_RE.sub("", c.get("body") or "").strip()
        raw_tfi = c.get("text_for_index") or ""
        hdr_str = c.get("header") or ""
        index_body = raw_tfi[len(hdr_str) :].lstrip("\n") if hdr_str and raw_tfi.startswith(hdr_str) else raw_tfi
        index_body = ASSET_TAG_RE.sub("", index_body).strip()

        captions = _dedup(captions)
        sheets = _dedup(sheets)
        salient_list = _dedup(bold_terms + vlm_terms + table_headers_flat + chart_terms)
        heading_list = list(c.get("heading_path") or [])
        heading_str = " > ".join(heading_list)

        dense_whole_text = "\n".join(
            x for x in [doc.title, heading_str, " ； ".join(captions), "、".join(salient_list[:20]), index_body] if x
        )

        # 按需多粒度原子子块（仅对 >1250 字或含 ≥4 行结构化表格的块拆分）
        total_tbl_rows = sum(len(t["row_items"]) for t in tables_structured)
        ctx_prefix = f"{doc.title}｜{' > '.join(heading_list[-2:])}".strip("｜")
        sub_passages: list[str] = []
        if len(index_body) > SUB_PASSAGE_CHAR_THRESHOLD or total_tbl_rows >= SUB_PASSAGE_MIN_TABLE_ROWS:
            for tinfo in tables_structured:
                t_cap = tinfo["caption"] or "表格"
                t_hdr = "｜".join(tinfo["header"])
                cur_rows: list[str] = []
                cur_len = 0
                for ri in tinfo["row_items"]:
                    ln = ri["kv"]
                    if cur_rows and cur_len + len(ln) > 480:
                        sub_passages.append(f"{ctx_prefix}｜{t_cap}（列：{t_hdr}）\n" + "\n".join(cur_rows))
                        cur_rows, cur_len = [], 0
                    cur_rows.append(ln)
                    cur_len += len(ln) + 1
                if cur_rows:
                    sub_passages.append(f"{ctx_prefix}｜{t_cap}（列：{t_hdr}）\n" + "\n".join(cur_rows))

            kv_set = set(table_kv_lines)
            prose_lines = [ln.strip() for ln in index_body.splitlines() if ln.strip() and ln.strip() not in kv_set]
            prose_joined = "\n".join(prose_lines)
            if prose_joined and (len(prose_joined) > 520 or tables_structured):
                cur_txt = ""
                for ln in prose_lines:
                    for seg in re.split(r"(?<=[。！？；!?;])", ln):
                        seg = seg.strip()
                        if not seg:
                            continue
                        if cur_txt and len(cur_txt) + len(seg) > 480:
                            sub_passages.append(f"{ctx_prefix}\n{cur_txt}")
                            cur_txt = ""
                        cur_txt = f"{cur_txt} {seg}".strip() if cur_txt else seg
                if cur_txt:
                    sub_passages.append(f"{ctx_prefix}\n{cur_txt}")
            for ocr in ocr_segments:
                if len(ocr) > 150:
                    sub_passages.append(f"{ctx_prefix}｜OCR原文\n{ocr[:500]}")
            sub_passages = _dedup(sub_passages)

        has_vlm_grid = any(t.get("grid_source") == "vlm" for t in tables_structured) or (c.get("meta") or {}).get("grid_source") == "vlm"
        vlm_image_path = next(
            (t["image_ref"] for t in tables_structured if t.get("grid_source") == "vlm" and t.get("image_ref")),
            (figure_info or {}).get("asset_path") or (c.get("meta") or {}).get("image_ref") or "",
        )

        out.append({
            "chunk_vid": c["chunk_vid"],
            "chunk_uid": c["chunk_uid"],
            "content_hash": c["content_hash"],
            "doc_id": doc.doc_id,
            "version": doc.version,
            "doc_title": doc.title,
            "file_name": doc.file_name,
            "file_type": doc.file_type,
            "layout_kind": doc.layout_kind,
            "kind": c["kind"],
            "order": c["order"],
            "heading_path": heading_list,
            "section_id": c.get("section_id"),
            "section_path_ids": list(c.get("section_path_ids") or []),
            "member_sections": list(c.get("member_sections") or []),
            "part": list(c.get("part") or []),
            "prev_vid": c.get("prev_vid"),
            "next_vid": c.get("next_vid"),
            "node_ids": list(c.get("node_ids") or []),
            "header": hdr_str,
            "body_clean": body_clean,
            "index_body": index_body,
            "dense_text": dense_whole_text,
            "sub_passages": sub_passages,
            "fields": {
                "doc_title": doc.title,
                "heading": heading_str,
                "salient": " ； ".join(salient_list),
                "caption": " ； ".join(captions),
                "table_kv": "\n".join(table_kv_lines),
                "body": index_body,
                "ocr": "\n".join(_dedup(ocr_segments + sheets)),
            },
            "tables": tables_structured,
            "figure": figure_info,
            "grid_source": "vlm" if has_vlm_grid else ("layout" if tables_structured else None),
            "vlm_image_path": vlm_image_path,
            "locators": list(c.get("locators") or []),
            "publish_state": publish_state,
            "acl": dict(doc.acl or {}),
            "is_hidden": is_hidden,
        })
    return out
