"""
MinerU 4.2.3 middle JSON (docvortex.middle 2.0) -> DocTree，外加原生解析器补充：
  DOCX: python-docx 覆盖标题层级
  PPTX: python-pptx 补图表标题 / 隐藏页 / 页标题
  XLSX: openpyxl 补 cell_range / 公式 / 隐藏 sheet，并把每个区域写入 SQL
  HTML: 关闭 MinerU 正文自动选择（强制 full body）
"""
from __future__ import annotations
import base64, collections, hashlib, html as htmllib, json, re, sqlite3
from copy import deepcopy
from pathlib import Path
from .doctree import *
from .doctree import _nid
from dataclasses import asdict
from .table_split import html_table_to_grid, span_cells

def span_text(o) -> str:
    if isinstance(o, str): return o
    if isinstance(o, list): return "".join(span_text(x) for x in o)
    if isinstance(o, dict):
        t = o.get("type")
        if t in ("table_body", "chart_body"): return htmllib.unescape(re.sub(r"<[^>]+>", " ", o.get("content", "")))
        if t == "code_inline": return "`" + span_text(o.get("content", "")) + "`"
        if t == "image_body": return ""
        if t == "hyperlink": return span_text(o.get("content", ""))
        return span_text(o.get("content", ""))
    return ""

def inline_marks(o, out=None):
    """收集 bold/italic/链接等行内标记（只保留检索有用的：加粗短语、超链接）"""
    out = [] if out is None else out
    if isinstance(o, list):
        for x in o: inline_marks(x, out)
    elif isinstance(o, dict):
        if o.get("type") == "hyperlink":
            out.append({"type": "link", "text": span_text(o.get("content", "")), "href": o.get("url", "")})
        elif o.get("styles") and "bold" in o["styles"] and isinstance(o.get("content"), str) and o["content"].strip():
            out.append({"type": "bold", "text": o["content"].strip()})
        if isinstance(o.get("content"), list): inline_marks(o["content"], out)
    return out

def _body(b, kind):
    return next((c for c in b.get("content", []) if isinstance(c, dict) and c.get("type") == kind), {})

def _annot(blk, kinds) -> str:
    """表格/图片/图表块内部的题注、注释（MinerU 的 table_caption / table_footnote / image_caption / image_footnote / chart_caption…）"""
    out = []
    for c in blk.get("content", []) if isinstance(blk.get("content"), list) else []:
        if isinstance(c, dict) and c.get("type") in kinds:
            t = span_text(c.get("content", "")).strip()
            if t: out.append(t)
    return "\n".join(out)

ALT_PLACEHOLDERS = {"descript", "description", "图片", "image", "picture", "img"}   # Office 默认替代文字

NUM_STYLES = [("cn_chapter", r"^第[一二三四五六七八九十百\d]+[章篇部分]"), ("cn_num", r"^[一二三四五六七八九十]+、"),
              ("cn_paren", r"^[（(][一二三四五六七八九十]+[)）]"), ("arabic_3", r"^\d+\.\d+\.\d+"),
              ("arabic_2", r"^\d+\.\d+(?!\.\d)"), ("cond", r"^条件[一二三四五六七八九十\d]+[：:]")]

def from_mineru_middle(mj: dict, doc: Document, *, heading_override: dict | None = None,
                       page_kind="page", asset_dir: str | None = None, read_doc: str = "") -> Document:
    """asset_dir：MinerU zip 解压目录（含 images/）。图片只登记本地相对路径，不内嵌 base64。"""
    import os
    """heading_override: {归一化标题文本: level}，来自 DOCX 样式；page_kind: page|slide|sheet"""
    b = Builder(doc)
    ver = mj["metadata"]["producer"]["version"]; tier = mj["extensions"]["mineru"]["tier"]
    doc.parse_runs.append(SourceRef("mineru", ver, tier, "middle_json"))
    doc.meta.update({k: v for k, v in mj["metadata"].get("document", {}).items()})
    src = lambda t: SourceRef("mineru", ver, tier, t)
    norm = lambda s: re.sub(r"\s+", "", s)
    sizes = {p["page_idx"]: (p["width_pt"], p["height_pt"])
             for p in mj["extensions"].get("docvortex_layout", {}).get("pages", [])}
    doc.meta["parse_mode"] = mj["extensions"]["mineru"].get("parse_mode")
    if sizes: doc.meta["page_sizes_pt"] = {k + 1: v for k, v in sizes.items()}
    def to_pt(bbox, pidx):
        """MinerU PDF/图片 bbox 为 0-1 归一化坐标；按页尺寸换算成 pt（原点左上）"""
        if not bbox or pidx not in sizes: return None
        w, h = sizes[pidx]
        return [round(bbox[0] * w, 1), round(bbox[1] * h, 1), round(bbox[2] * w, 1), round(bbox[3] * h, 1)]
    last_table: Node | None = None
    # 章节栈：分页文档（PDF/DOCX/HTML）的章节会跨页延续，栈在页之间保留；
    # 幻灯片与工作表每页是独立单元，每页重置。
    stack: list[tuple[int, Node]] = []
    for page in mj["pages"]:
        pno = page["page_idx"] + 1
        if page_kind != "page":
            stack = []
        container = None
        if page_kind == "slide":
            container = b.new("Slide", None, f"s{pno}", text="", spans=[Locator("slide", slide_no=pno)],
                              source=src("page"), attrs={"slide_no": pno, "title": ""})
        elif page_kind == "sheet":
            container = b.new("Sheet", None, f"sh{pno}", text="", spans=[Locator("sheet", sheet=None)],
                              source=src("page"), attrs={"index": pno - 1, "sheet_name": ""})
        parent = lambda: stack[-1][1] if stack else container
        for blk in page["blocks"]:
            t, i = blk["type"], blk["index"]
            # native_ref 与 `mineru read` 的定位符一致：doc:{short_id}/tier:{tier}/page:{页号}/block:{块号}，
            # 页号、块号都从 1 开始（MinerU 读取时用 块号-1 匹配 block.index）；block_index 仍保存 0 起的原始 index。
            ref = f"{read_doc}tier:{tier}/page:{pno}/block:{i + 1}"
            if page_kind == "slide":
                loc = Locator("slide", slide_no=pno, block_index=i, native_ref=ref)
            elif page_kind == "sheet":
                loc = Locator("sheet", block_index=i, native_ref=ref)
            else:
                loc = Locator("page", page=pno, block_index=i, bbox=to_pt(blk.get("bbox"), page["page_idx"]), native_ref=ref)
            path = f"p{pno}.b{i}"
            text = span_text(blk).strip()
            if t in ("doc_title", "paragraph_title"):
                if page_kind == "sheet":                 # XLSX：每页的标题就是 sheet 名
                    container.text = container.attrs["sheet_name"] = text; container.spans[0].sheet = text
                    container.spans.append(loc); continue       # 保留标题 block 的定位，便于溯源
                if page_kind == "slide" and not container.attrs["title"]:
                    container.attrs["title"] = container.text = text
                    container.spans.append(loc); continue
                lvl = blk.get("level", 1)
                src_h = "mineru_level"
                if heading_override and norm(text) in heading_override:
                    lvl, src_h = heading_override[norm(text)], "docx_style"
                while stack and stack[-1][0] >= lvl: stack.pop()
                hp = (parent().attrs.get("heading_path", []) if parent() is not None and parent().type == "Section" else
                      ([container.attrs["title"]] if container is not None and page_kind == "slide" else []))
                sec = b.new("Section", parent(), path, text=text, spans=[loc], source=src(t),
                            attrs={"level": lvl, "heading_path": hp + [text], "heading_source": src_h,
                                   "doc_title": t == "doc_title"})
                stack.append((lvl, sec))
            elif t == "text":
                last_table = None
                marks = inline_marks(blk.get("content", []))
                b.new("Paragraph", parent(), path, text=text, spans=[loc], source=src(t),
                      attrs={"inline": marks} if marks else {})
            elif t == "list":
                items = [span_text(c).strip() for c in blk["content"]]
                lst = b.new("List", parent(), path, text="\n".join(items), spans=[loc], source=src(t), attrs={})
                for k, it in enumerate(items):
                    m = re.match(r"^(\s*)([-•·*]|\d+[.、)]|[（(]\d+[)）])\s*", it)
                    b.new("ListItem", lst, f"{path}.{k}", text=it[m.end():] if m else it, spans=[loc],
                          attrs={"marker": m.group(2) if m else "", "level": len(m.group(1)) // 2 if m else 0})
            elif t in ("table", "chart"):
                h = _body(blk, f"{t}_body").get("content", "") or (blk["content"] if isinstance(blk.get("content"), str) else "")
                grid, hr = html_table_to_grid(h) if "<table" in h else ([], 0)
                attrs = {"html": h, "grid": grid, "header_rows": hr, "origin": "native" if doc.file_type in ("pptx", "xlsx", "docx", "html", "md", "markdown") else "layout",
                         "caption": _annot(blk, (f"{t}_caption",)), "span_cells": span_cells(grid)}
                foot = _annot(blk, (f"{t}_footnote",))
                if foot: attrs["footnote"] = foot
                if t == "chart":
                    attrs.update({"title": "", "categories": [r[0] for r in grid[1:]], "series_names": grid[0][1:] if grid else []})
                body = _body(blk, f"{t}_body")
                if body.get("image_path"): attrs["image_ref"] = body["image_path"]
                if not grid:   # 扫描件/图片的 Flash OCR：表格只有空间投影文本，图表为空 → 需要 VLM 重建结构
                    attrs["needs"] = ["vlm_table" if t == "table" else "vlm_chart"]
                    attrs["ocr_text"] = h
                if t == "table" and blk.get("continues_prev") and last_table is not None and grid:
                    # PDF 跨页续表：MinerU 标记 continues_prev=True。把数据行追加到上一张表，保留两段定位
                    prev_grid = last_table.attrs.get("grid") or []
                    if prev_grid and len(prev_grid[0]) == len(grid[0]):
                        last_table.attrs["span_cells"] = (last_table.attrs.get("span_cells") or []) + \
                            [[r + len(prev_grid), c] for r, c in span_cells(grid)]
                        last_table.attrs["grid"] = prev_grid + grid
                    else:  # 列数不同：仍挂接，但不拼 grid，交给切分器分别处理
                        last_table.attrs.setdefault("continuations", []).append(
                            {"grid": grid, "html": h, "header_rows": hr, "span_cells": span_cells(grid), "span": asdict(loc)})
                    last_table.attrs["html"] += "\n" + h
                    last_table.text += " " + span_text(blk).strip(); last_table.spans.append(loc)
                    last_table.attrs["merged_continuation"] = last_table.attrs.get("merged_continuation", 0) + 1
                    continue
                node = b.new("Table" if t == "table" else "Chart", parent(), path, text=span_text(blk).strip(), spans=[loc], source=src(t), attrs=attrs)
                if t == "table": last_table = node
            elif t == "image":
                ib = _body(blk, "image_body"); data = ib.get("image_base64", "")
                rel = ib.get("image_path")
                if rel and asset_dir and os.path.exists(os.path.join(asset_dir, rel)):
                    raw = Path(asset_dir, rel).read_bytes()
                else:
                    raw = base64.b64decode(data.split(",", 1)[1]) if "," in data else b""
                sha = hashlib.sha1(raw).hexdigest()
                aid = "img_" + sha[:12]
                doc.assets[aid] = {"path": rel or "", "sha1": sha, "bytes": len(raw)}
                alt = ib.get("content", "")
                if alt.strip().lower() in ALT_PLACEHOLDERS: alt = ""
                fattrs = {"asset_id": aid, "alt_text": alt, "needs": ["vlm"] if not alt else []}
                cap, foot = _annot(blk, ("image_caption",)), _annot(blk, ("image_footnote",))
                if cap: fattrs["caption"] = cap
                if foot: fattrs["footnote"] = foot
                b.new("Figure", parent(), path, text=alt, spans=[loc], source=src(t), attrs=fattrs)
            elif t == "page_footnote" and page_kind == "slide":   # PPTX 中 page_footnote = 演讲者备注
                notes = next((c for c in container.children if c.type == "Notes"), None)
                if notes is None:
                    notes = b.new("Notes", container, f"s{pno}.notes", text=text, spans=[loc], source=src(t))
                else:
                    notes.text += "\n" + text; notes.spans.append(loc)
            elif t in ("equation", "interline_equation"):
                b.new("Equation", parent(), path, text=text, spans=[loc], source=src(t), attrs={"latex": text})
            elif t in ("code", "code_block"):
                b.new("Code", parent(), path, text=text, spans=[loc], source=src(t))
            elif t in ("page_header", "page_footer", "page_number", "page_footnote", "header", "footer", "aside_text"):
                b.new("Paragraph", parent(), path, text=text, spans=[loc], source=src(t),
                      noise=NoiseTag("footer" if "foot" in t else "header", "mineru_" + t))
            else:
                doc.warnings.append(f"unmapped block type {t} at {path}")
                b.new("Paragraph", parent(), path, text=text, spans=[loc], source=src(t), attrs={"raw_type": t})
    _review_furniture(doc)
    _mark_decorative_images(doc, asset_dir)
    return doc

def _walk(nodes):
    for n in nodes:
        yield n; yield from _walk(n.children)

def _review_furniture(doc):
    """页眉页脚复核：MinerU 标记的 header/footer 只有在 ≥2 页重复出现（数字归一化后）或是页码时才保留噪声标签。
    实测：扫描件中表格表头（"服务分类/资源要求/规模量级"）被误判为 footer，单页出现，应撤销。"""
    marked = [n for n in _walk(doc.body) if n.noise and n.noise.rule.startswith("mineru_")]
    pages = collections.defaultdict(set)
    key = lambda s: re.sub(r"\d+", "#", re.sub(r"\s+", "", s))
    for n in marked:
        pages[key(n.text)].add(n.spans[0].page or n.spans[0].slide_no)
    for n in marked:
        if len(pages[key(n.text)]) >= 2 or re.fullmatch(r"[\s\-—第页/Pagepage#\d]+", n.text or ""):
            n.noise.rule += "+cross_page_repeat"
        else:
            n.attrs["suspect_furniture"] = n.noise.rule; n.noise = None

def _mark_decorative_images(doc, asset_dir):
    """装饰图：文件 < 5KB，或同一图片在文档内出现 ≥3 次（logo/图标）→ 不送 VLM，打 decorative 噪声标签"""
    figs = [n for n in _walk(doc.body) if n.type == "Figure"]
    cnt = collections.Counter(n.attrs["asset_id"] for n in figs)
    for n in figs:
        a = doc.assets.get(n.attrs["asset_id"], {})
        if a.get("bytes", 0) and (a["bytes"] < 5000 or cnt[n.attrs["asset_id"]] >= 3):
            n.noise = NoiseTag("decorative", "small_or_repeated_image"); n.attrs["needs"] = []

# ---------------- DOCX：样式标题层级
def docx_heading_levels(path) -> dict:
    import docx
    d = docx.Document(path); out = {}
    for p in d.paragraphs:
        s = p.style.name; t = re.sub(r"\s+", "", p.text)
        if not t: continue
        if s == "Title": out[t] = 1
        elif s.startswith("Heading ") and s[8:].isdigit(): out[t] = int(s[8:]) + 1  # Title 占 1 级
    return out

# ---------------- PPTX：图表标题、隐藏页、母版占位
def pptx_enrich(doc: Document, path):
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    prs = Presentation(path)
    def walk(ss):
        for s in ss:
            if s.shape_type == MSO_SHAPE_TYPE.GROUP: yield from walk(s.shapes)
            else: yield s
    slides = [n for n in doc.body if n.type == "Slide"]
    for sl, s in zip(slides, prs.slides):
        sl.attrs["hidden"] = s._element.get("show") == "0"
        sl.attrs["layout_name"] = s.slide_layout.name
        native = [sh.chart for sh in walk(s.shapes) if getattr(sh, "has_chart", False) and sh.has_chart]
        charts = [c for c in _iter(sl) if c.type == "Chart"]
        # 实测：MinerU 与 python-pptx 的图表顺序不一致（第7页两张柱状图顺序互换），必须按系列名+类别匹配
        def sig_native(ch):
            return ({str(se.name) for pl in ch.plots for se in pl.series}, {str(x) for x in ch.plots[0].categories})
        def sig_m(c):
            return (set(map(str, c.attrs.get("series_names", []))), set(map(str, c.attrs.get("categories", []))))
        pairs, used = [], set()
        for c in charts:
            sc = sig_m(c)
            best = max((k for k in range(len(native)) if k not in used),
                       key=lambda k: len(sc[0] & sig_native(native[k])[0]) * 10 + len(sc[1] & sig_native(native[k])[1]), default=None)
            if best is not None: used.add(best); pairs.append((c, native[best]))
        for c, ch in pairs:
            title = ch.chart_title.text_frame.text if ch.has_title else ""
            c.attrs["title"] = title; c.attrs["chart_type"] = str(ch.chart_type).split(" ")[0]
            names = [se.name for pl in ch.plots for se in pl.series]
            if names and any(names): c.attrs["series_names"] = names
            c.text = (title + " " + c.text).strip()
        if len(charts) != len(native): doc.warnings.append(f"slide {sl.attrs['slide_no']} chart count mismatch {len(charts)}!={len(native)}")
    doc.parse_runs.append(SourceRef("python-pptx", "1.0.2", None, "enrich"))

def _iter(n):
    for c in n.children:
        yield c; yield from _iter(c)

# ---------------- XLSX：区域检测 + 公式 + SQL 落库
def xlsx_regions(ws):
    """按空行切分连续非空区域，返回 [(r0, r1, c0, c1)]"""
    rows = list(ws.iter_rows(values_only=True)); regions, start = [], None
    for i, r in enumerate(rows + [()], 1):
        empty = not r or all(v is None for v in r)
        if not empty and start is None: start = i
        if empty and start is not None:
            cols = [j for rr in rows[start-1:i-1] for j, v in enumerate(rr, 1) if v is not None]
            regions.append((start, i - 1, min(cols), max(cols))); start = None
    return regions

def xlsx_enrich(doc: Document, path, db: sqlite3.Connection):
    import openpyxl
    from openpyxl.utils import get_column_letter as L
    wbv = openpyxl.load_workbook(path, data_only=True)
    wbf = openpyxl.load_workbook(path)
    try:
        sheets = [n for n in doc.body if n.type == "Sheet"]
        for sh, ws in zip(sheets, wbv.worksheets):
            wf = wbf[ws.title]
            sh.attrs.update({"hidden": ws.sheet_state != "visible", "used_range": ws.dimensions})
            tables = [c for c in sh.children if c.type == "Table"]
            regs = xlsx_regions(ws)
            if len(regs) != len(tables):
                doc.warnings.append(f"sheet {ws.title}: {len(regs)} regions vs {len(tables)} mineru tables"); continue
            for k, (t, (r0, r1, c0, c1)) in enumerate(zip(tables, regs)):
                rng = f"{L(c0)}{r0}:{L(c1)}{r1}"
                t.spans = [Locator("sheet", sheet=ws.title, cell_range=rng, block_index=t.spans[0].block_index,
                                   native_ref=t.spans[0].native_ref)]
                t.attrs["formulas"] = {c.coordinate: c.value for row in wf.iter_rows(min_row=r0, max_row=r1, min_col=c0, max_col=c1)
                                       for c in row if isinstance(c.value, str) and c.value.startswith("=")}
                t.attrs["merged_cells"] = [str(m) for m in ws.merged_cells.ranges if m.min_row >= r0 and m.max_row <= r1]
                # 落库：表头 = 第一行
                vals = [list(r) for r in ws.iter_rows(min_row=r0, max_row=r1, min_col=c0, max_col=c1, values_only=True)]
                cols, seen = [], {}
                for j, v in enumerate(vals[0]):              # 列名去空、去重（SQLite 不允许重复列名）
                    c = (str(v).strip() if v is not None else "") or f"c{j}"
                    c = c.replace("]", ")")
                    seen[c] = seen.get(c, 0) + 1
                    cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
                tname = f"t_{doc.doc_id}_{hashlib.md5((ws.title + str(k)).encode()).hexdigest()[:8]}"   # 以 doc_id 为前缀，便于按文档清理
                db.execute(f"DROP TABLE IF EXISTS [{tname}]")
                db.execute(f'CREATE TABLE [{tname}] ({", ".join(f"[{c}]" for c in cols)})')
                db.executemany(f"INSERT INTO [{tname}] VALUES ({','.join('?'*len(cols))})", vals[1:])
                t.attrs.update({"table_store_ref": f"sqlite://kb/{tname}", "columns": cols, "n_data_rows": len(vals) - 1,
                                "caption": ws.title})
        doc.parse_runs.append(SourceRef("openpyxl", openpyxl.__version__, None, "enrich"))
    finally:
        wbv.close()
        wbf.close()

# ---------------- HTML：关闭正文自动选择
def mineru_html_full_body(path) -> dict:
    import docvortex.analyzers.native.html.converter as c
    from docvortex.analyzers.native.html.selector import ContentSelection
    orig = c.select_auto_content
    c.select_auto_content = lambda body, ss: ContentSelection(deepcopy(body), "document", 0.0, 1.0, "forced_full_body")
    try:
        conv = c.HtmlConverter()
        with open(path, "rb") as fh:
            conv.convert(fh)
    finally:
        c.select_auto_content = orig
    blocks = json.loads(json.dumps(conv.pages[0], default=str))
    for i, b in enumerate(blocks): b["index"] = i
    return {"metadata": {"producer": {"name": "mineru", "version": "4.2.3+full_body"}, "document": {}},
            "extensions": {"mineru": {"tier": "flash"}}, "pages": [{"page_idx": 0, "blocks": blocks}]}
