"""
统一 DocTree 数据模型 + 三个适配器（MinerU / python-pptx / openpyxl+pandas）
- 纯标准库 dataclasses 定义 schema，可直接迁移到 pydantic。
- MinerU 适配器按 Content List V1 的历史字段编写（type/text/text_level/page_idx/bbox/
  table_body/table_caption/img_path/image_caption...），4.x 实际字段需用样本确认。
"""
from __future__ import annotations
import hashlib, json, re
from dataclasses import dataclass, field, asdict
from typing import Optional, Literal, Any

SCHEMA_VERSION = "doctree/1.2"

# ---------------------------------------------------------------- 定位
@dataclass
class Locator:
    kind: Literal["page", "slide", "sheet", "block"]
    page: Optional[int] = None            # page: 1 起始页码
    bbox: Optional[list[float]] = None    # [x0,y0,x1,y1]，单位 pt，原点左上
    block_index: Optional[int] = None     # 解析器内的 block 序号
    slide_no: Optional[int] = None        # slide: 1 起始页序
    shape_id: Optional[int] = None        # slide: PPT 形状 id
    sheet: Optional[str] = None           # sheet: 工作表名
    cell_range: Optional[str] = None      # sheet: A1 区域，如 "A1:F120"
    native_ref: Optional[str] = None      # 解析器原生定位符，如 MinerU doc:/tier:/page:/block:

@dataclass
class SourceRef:
    parser: str                           # mineru | python-pptx | openpyxl | pandas | python-docx
    parser_version: str = ""
    tier: Optional[str] = None            # MinerU 档位
    raw_type: Optional[str] = None        # 解析器原始类型名，便于回溯
    confidence: Optional[float] = None    # 解析/识别置信度 0-1

@dataclass
class NoiseTag:
    type: Literal["header", "footer", "page_number", "toc", "watermark",
                  "boilerplate", "nav", "master_placeholder", "decorative", "empty", "duplicate"]
    rule: str                             # 命中的规则名，便于回滚与调参

# ---------------------------------------------------------------- 节点
@dataclass
class Node:
    node_id: str
    type: str
    parent_id: Optional[str] = None
    order: int = 0                        # 全文阅读顺序序号（深度优先）
    text: str = ""                        # 归一化纯文本（无格式），供切分与索引
    spans: list[Locator] = field(default_factory=list)   # 可多段（跨页段落/续表）
    source: Optional[SourceRef] = None
    noise: Optional[NoiseTag] = None
    attrs: dict[str, Any] = field(default_factory=dict)  # 格式特有字段
    children: list["Node"] = field(default_factory=list)

def _nid(doc_id, version, path):  # 版本内稳定的节点 id
    return hashlib.sha1(f"{doc_id}|{version}|{path}".encode()).hexdigest()[:16]

@dataclass
class Document:
    schema_version: str
    doc_id: str
    version: str
    title: str
    file_name: str
    file_type: str                        # pdf|docx|doc|pptx|ppt|xlsx|xls|csv|html|mhtml|jpg|png
    content_hash: str                     # 原文件 sha256
    layout_kind: Literal["paged", "slides", "sheets", "flow"]
    meta: dict[str, Any] = field(default_factory=dict)    # author/created/modified/language/page_count...
    acl: dict[str, Any] = field(default_factory=dict)     # {"allow_groups": [...], "deny_users": [...]}
    parse_runs: list[SourceRef] = field(default_factory=list)
    body: list[Node] = field(default_factory=list)        # 正文树
    furniture: list[Node] = field(default_factory=list)   # 页眉页脚等版面附属物（不进正文树）
    assets: dict[str, dict] = field(default_factory=dict) # 图片等二进制资源 {asset_id: {uri, sha256, mime, w, h}}
    warnings: list[str] = field(default_factory=list)

    def to_json(self, **kw):
        """序列化时去掉 None / 空串 / 空容器（v1.2：字段按“有则写”，不为凑齐字段而写空值）。
        node_id / type / text / spans / children 等核心字段即使为空也保留。"""
        keep = {"node_id", "type", "text", "spans", "children", "body", "kind"}
        def prune(o):
            if isinstance(o, dict):
                return {k: prune(v) for k, v in o.items() if k in keep or v not in (None, "", [], {})}
            if isinstance(o, list):
                return [prune(x) for x in o]
            return o
        return json.dumps(prune(asdict(self)), ensure_ascii=False, default=str, **({"indent": 1} | kw))

# ---------------------------------------------------------------- 构建工具
class Builder:
    def __init__(self, doc: Document):
        self.doc, self.seq = doc, 0
    def new(self, type_, parent: Optional[Node], path: str, **kw) -> Node:
        self.seq += 1
        n = Node(node_id=_nid(self.doc.doc_id, self.doc.version, path), type=type_,
                 parent_id=parent.node_id if parent else None, order=self.seq, **kw)
        (parent.children if parent else self.doc.body).append(n)
        return n

# ================================================================ 适配器 1：MinerU
NUM_PATTERNS = [  # 编号样式 -> 用于推断标题层级（按首次出现顺序分配层级）
    ("cn_chapter", r"^第[一二三四五六七八九十百\d]+[章篇部分]"),
    ("cn_section", r"^第[一二三四五六七八九十百\d]+节"),
    ("cn_num",     r"^[一二三四五六七八九十]+、"),
    ("cn_paren",   r"^[（(][一二三四五六七八九十]+[)）]"),
    ("arabic_3",   r"^\d+\.\d+\.\d+"),
    ("arabic_2",   r"^\d+\.\d+(?!\.\d)"),
    ("arabic_1",   r"^\d+[\.、](?!\d)"),
    ("paren_num",  r"^[（(]\d+[)）]"),
]

def _num_style(t):
    for name, p in NUM_PATTERNS:
        if re.match(p, t.strip()):
            return name
    return None

def from_mineru_content_list(items: list[dict], doc: Document, tier="standard") -> Document:
    b, src = Builder(doc), lambda t, c=None: SourceRef("mineru", doc.meta.get("mineru_version", ""), tier, t, c)
    stack: list[tuple[int, Node]] = []        # (level, section)
    style_level: dict[str, int] = {}
    def cur_parent():
        return stack[-1][1] if stack else None
    for i, it in enumerate(items):
        t = it.get("type")
        page = (it.get("page_idx") or 0) + 1
        loc = Locator("page", page=page, bbox=it.get("bbox"), block_index=i,
                      native_ref=f"doc:{doc.doc_id}/tier:{tier}/page:{page}/block:{i}")
        path = f"b{i}"
        if t in ("header", "footer", "page_number", "aside_text", "discarded"):
            doc.furniture.append(Node(_nid(doc.doc_id, doc.version, path), "Paragraph", text=it.get("text", ""),
                                      spans=[loc], source=src(t), noise=NoiseTag(
                                      {"header": "header", "footer": "footer", "page_number": "page_number"}.get(t, "header"), "mineru_discarded")))
            continue
        if t == "text" and it.get("text_level"):
            title = it["text"].strip()
            st = _num_style(title)
            level = style_level.setdefault(st, len(style_level) + 1) if st else int(it["text_level"])
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent = cur_parent()
            hp = (parent.attrs["heading_path"] if parent else []) + [title]
            sec = b.new("Section", parent, path, text=title, spans=[loc], source=src(t),
                        attrs={"level": level, "heading_path": hp, "numbering": st,
                               "heading_source": "numbering" if st else "mineru_text_level"})
            stack.append((level, sec))
        elif t == "text":
            txt = it.get("text", "").strip()
            prev = cur_parent().children[-1] if cur_parent() and cur_parent().children else None
            # 跨页段落合并：前段未以句末标点结束且换页
            if (prev and prev.type == "Paragraph" and prev.spans and prev.spans[-1].page != page
                    and not re.search(r"[。！？；.!?;：:]$", prev.text)):
                prev.text += txt; prev.spans.append(loc); prev.attrs["merged_cross_page"] = True
                continue
            b.new("Paragraph", cur_parent(), path, text=txt, spans=[loc], source=src(t))
        elif t == "list":
            items_ = it.get("list_items", [])
            lst = b.new("List", cur_parent(), path, text="\n".join(items_), spans=[loc], source=src(t),
                        attrs={"ordered": bool(items_ and re.match(r"^\(?\d", items_[0]))})
            for k, li in enumerate(items_):
                b.new("ListItem", lst, f"{path}.{k}", text=li, spans=[loc], attrs={"level": 0})
        elif t == "table":
            b.new("Table", cur_parent(), path, text=_html_text(it.get("table_body", "")), spans=[loc], source=src(t),
                  attrs={"caption": " ".join(it.get("table_caption", [])),
                         "footnote": " ".join(it.get("table_footnote", [])),
                         "html": it.get("table_body", ""), "image_asset": it.get("img_path"),
                         "origin": "layout"})
        elif t == "image":
            aid = it.get("img_path")
            if aid: doc.assets[aid] = {"uri": aid}
            b.new("Figure", cur_parent(), path, text=" ".join(it.get("image_caption", [])), spans=[loc], source=src(t),
                  attrs={"asset_id": aid,
                         "caption": {"caption_text": " ".join(it.get("image_caption", [])),
                                     "footnote": " ".join(it.get("image_footnote", [])),
                                     "alt_text": "", "ref_context": ""},
                         "ocr_text": None, "vlm": None})
        elif t == "equation":
            b.new("Equation", cur_parent(), path, text=it.get("text", ""), spans=[loc], source=src(t),
                  attrs={"latex": it.get("text", "").strip("$ \n"), "display": "block"})
        elif t == "code":
            b.new("Code", cur_parent(), path, text=it.get("code_body", ""), spans=[loc], source=src(t),
                  attrs={"language": it.get("guess_lang")})
        else:
            doc.warnings.append(f"unknown mineru type {t!r} at block {i}")
    return doc

def _html_text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()

# ================================================================ 适配器 2：python-pptx
def from_pptx(path: str, doc: Document) -> Document:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER
    import pptx as _p
    EMU_PT = 12700
    prs, b = Presentation(path), Builder(doc)
    src = lambda t: SourceRef("python-pptx", _p.__version__, None, t)
    def walk(shapes):
        for sh in shapes:
            if sh.shape_type == MSO_SHAPE_TYPE.GROUP: yield from walk(sh.shapes)
            else: yield sh
    for sno, s in enumerate(prs.slides, 1):
        title_sh = next((x for x in s.shapes if x.is_placeholder and x.placeholder_format.type
                         in (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE)), None)
        slide = b.new("Slide", None, f"s{sno}", text=title_sh.text_frame.text.strip() if title_sh else "",
                      spans=[Locator("slide", slide_no=sno)], source=src("slide"),
                      attrs={"slide_no": sno, "title": title_sh.text_frame.text.strip() if title_sh else "",
                             "hidden": s._element.get("show") == "0", "layout_name": s.slide_layout.name})
        shapes = sorted(walk(s.shapes), key=lambda x: ((x.top or 0) // 100000, x.left or 0))
        for sh in shapes:
            if title_sh is not None and sh.shape_id == title_sh.shape_id: continue
            loc = Locator("slide", slide_no=sno, shape_id=sh.shape_id,
                          bbox=[(sh.left or 0)/EMU_PT, (sh.top or 0)/EMU_PT,
                                ((sh.left or 0)+(sh.width or 0))/EMU_PT, ((sh.top or 0)+(sh.height or 0))/EMU_PT])
            p = f"s{sno}.sh{sh.shape_id}"
            if getattr(sh, "has_chart", False) and sh.has_chart:
                ch = sh.chart
                series = [{"name": se.name, "values": list(se.values)} for pl in ch.plots for se in pl.series]
                cats = [str(c) for c in ch.plots[0].categories]
                b.new("Chart", slide, p, text=(ch.chart_title.text_frame.text if ch.has_title else ""),
                      spans=[loc], source=src("chart"),
                      attrs={"chart_type": str(ch.chart_type).split(" ")[0], "title": ch.chart_title.text_frame.text if ch.has_title else "",
                             "categories": cats, "series": series, "origin": "native"})
            elif getattr(sh, "has_table", False) and sh.has_table:
                grid = [[c.text.strip() for c in r.cells] for r in sh.table.rows]
                b.new("Table", slide, p, text=" ".join(" ".join(r) for r in grid), spans=[loc], source=src("table"),
                      attrs={"grid": grid, "header_rows": 1, "origin": "native", "caption": ""})
            elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                aid = f"img_{sh.image.sha1}.{sh.image.ext}"
                doc.assets[aid] = {"sha1": sh.image.sha1, "mime": sh.image.content_type}
                alt = sh._element.xpath("./*[1]/p:cNvPr/@descr")
                b.new("Figure", slide, p, spans=[loc], source=src("picture"),
                      attrs={"asset_id": aid, "caption": {"caption_text": "", "footnote": "",
                             "alt_text": alt[0] if alt else "", "ref_context": ""}, "ocr_text": None, "vlm": None})
            elif sh.has_text_frame and sh.text_frame.text.strip():
                paras = [(pp.level, "".join(r.text for r in pp.runs).strip()) for pp in sh.text_frame.paragraphs]
                paras = [x for x in paras if x[1]]
                if len(paras) > 1 or any(l > 0 for l, _ in paras):
                    lst = b.new("List", slide, p, text="\n".join(t for _, t in paras), spans=[loc], source=src("textbox"),
                                attrs={"ordered": False})
                    for k, (lv, t) in enumerate(paras):
                        b.new("ListItem", lst, f"{p}.{k}", text=t, spans=[loc], attrs={"level": lv})
                else:
                    b.new("Paragraph", slide, p, text=paras[0][1], spans=[loc], source=src("textbox"))
        if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip():
            b.new("Notes", slide, f"s{sno}.notes", text=s.notes_slide.notes_text_frame.text.strip(),
                  spans=[Locator("slide", slide_no=sno)], source=src("notes"))
    doc.meta["slide_count"] = len(prs.slides)
    return doc

# ================================================================ 适配器 3：openpyxl（XLSX）/ pandas（CSV）
def from_xlsx(path: str, doc: Document, preview_rows=20) -> Document:
    import openpyxl
    from openpyxl.utils import get_column_letter
    wb = openpyxl.load_workbook(path, data_only=True)       # 取值
    wbf = openpyxl.load_workbook(path, data_only=False)     # 取公式
    b = Builder(doc)
    src = lambda t: SourceRef("openpyxl", openpyxl.__version__, None, t)
    for si, ws in enumerate(wb.worksheets):
        sheet = b.new("Sheet", None, f"sh{si}", text=ws.title, spans=[Locator("sheet", sheet=ws.title)],
                      source=src("worksheet"),
                      attrs={"sheet_name": ws.title, "index": si, "hidden": ws.sheet_state != "visible",
                             "used_range": ws.dimensions, "n_rows": ws.max_row, "n_cols": ws.max_column})
        rows = [[c.value for c in r] for r in ws.iter_rows()]
        if not rows: continue
        header = [str(v) if v is not None else f"列{j+1}" for j, v in enumerate(rows[0])]
        body = rows[1:]
        rng = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
        formulas = {c.coordinate: c.value for r in wbf[ws.title].iter_rows() for c in r
                    if isinstance(c.value, str) and c.value.startswith("=")}
        merged = [str(m) for m in ws.merged_cells.ranges]
        safe = re.sub(r"\W+", "_", ws.title)
        tbl = b.new("Table", sheet, f"sh{si}.t0",
                    text=" ".join(header), spans=[Locator("sheet", sheet=ws.title, cell_range=rng)], source=src("table_region"),
                    attrs={"origin": "native", "header_rows": 1, "header_confidence": "heuristic",
                           "columns": [{"name": h, "dtype": _dtype([r[j] for r in body if j < len(r)])} for j, h in enumerate(header)],
                           "n_data_rows": len(body), "preview": [[_s(v) for v in r] for r in body[:preview_rows]],
                           "table_store_ref": f"duckdb://kb/{doc.doc_id}__{safe}__t0",
                           "formulas": formulas, "merged_cells": merged, "caption": ws.title})
        for coord, cmt in ((c.coordinate, c.comment) for r in ws.iter_rows() for c in r if c.comment):
            b.new("Comment", tbl, f"sh{si}.cmt.{coord}", text=cmt.text, spans=[Locator("sheet", sheet=ws.title, cell_range=coord)],
                  source=src("comment"), attrs={"author": cmt.author})
    return doc

def _s(v): return "" if v is None else str(v)
def _dtype(vals):
    vals = [v for v in vals if v is not None]
    if vals and all(isinstance(v, (int, float)) for v in vals): return "number"
    if vals and all(hasattr(v, "year") for v in vals): return "date"
    return "string"

def from_csv(path: str, doc: Document, preview_rows=20) -> Document:
    import pandas as pd
    df = pd.read_csv(path)
    b = Builder(doc)
    sheet = b.new("Sheet", None, "sh0", text=doc.file_name, spans=[Locator("sheet", sheet="(csv)")],
                  source=SourceRef("pandas", pd.__version__, None, "csv"), attrs={"sheet_name": "(csv)", "index": 0,
                  "n_rows": len(df) + 1, "n_cols": df.shape[1]})
    b.new("Table", sheet, "sh0.t0", text=" ".join(map(str, df.columns)),
          spans=[Locator("sheet", sheet="(csv)", cell_range=f"R1:R{len(df)+1}")],
          source=SourceRef("pandas", pd.__version__, None, "csv"),
          attrs={"origin": "native", "header_rows": 1, "columns": [{"name": c, "dtype": str(t)} for c, t in df.dtypes.items()],
                 "n_data_rows": len(df), "preview": df.head(preview_rows).astype(str).values.tolist(),
                 "table_store_ref": f"duckdb://kb/{doc.doc_id}__csv__t0", "caption": doc.file_name})
    return doc

# ================================================================ 校验
ALLOWED = {
    None: {"Section", "Paragraph", "List", "Table", "Figure", "Chart", "Equation", "Code", "Slide", "Sheet", "Comment"},
    "Section": {"Section", "Paragraph", "List", "Table", "Figure", "Chart", "Equation", "Code", "Comment"},
    "Slide": {"Section", "Paragraph", "List", "Table", "Figure", "Chart", "Equation", "Notes", "Comment"},
    "Sheet": {"Section", "Table", "Figure", "Chart", "Comment"},
    "List": {"ListItem"}, "Table": {"Comment"}, "Paragraph": {"Comment"},
}
def validate(doc: Document) -> list[str]:
    errs, seen = [], set()
    def visit(n: Node, ptype):
        if n.node_id in seen: errs.append(f"dup id {n.node_id}")
        seen.add(n.node_id)
        if n.type not in ALLOWED.get(ptype, set()): errs.append(f"{n.type} not allowed under {ptype}")
        if not n.spans: errs.append(f"{n.type} {n.node_id} has no locator")
        for c in n.children: visit(c, n.type)
    for n in doc.body: visit(n, None)
    return errs

def outline(doc: Document, max_text=40):
    out = []
    def v(n, d):
        out.append("  " * d + f"{n.type}: {n.text[:max_text]!r}")
        for c in n.children: v(c, d + 1)
    for n in doc.body: v(n, 0)
    return "\n".join(out)
