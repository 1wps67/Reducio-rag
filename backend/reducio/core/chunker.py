"""
DocTree -> Chunks（v2：结构单元优先，字数阈值只当上限）

规则（按执行优先级；详见《规范化与切分落地方案讨论.md》第五节）
  R0 跳过噪声节点。
  R1 遍历入口：幻灯片逐页、工作表逐个（工作表里每张表各自成块）；其余顶层节点放进一个“文档根”虚拟父章节，
     按 R4 处理（第一个标题前的少量内容并入后面的第一个块）；幻灯片导出的 PDF（宽高比 ≥ 1.6 且全文无章节）按页成虚拟章节。
  R2 单元化：同一容器的直属子节点先变成“单元”。表格/图表/图片/列表是块单元，并附着说明文字：
       表前：以冒号结尾，或 ≤ LEAD_MAX 字的段落；
       表后：以“注/以上/上表/表中/数据来源…”开头的段落，或 ≤ LEAD_MAX 字且是容器内最后一个节点的段落。
     子章节整棵子树是一个单元；只有标题没有内容的子章节也是一个单元（标题不丢）。
  R3 叶子章节（无子章节）：整节 ≤ HARD 一块；否则按单元边界均分（目标 ≤ SOFT，单块 ≤ HARD），
     块单元不拆，各块共享 section_id，以 part=[i, n] 标明顺序。
  R4 父章节：每个子章节单独处理（R3/R4 递归），不同子章节不合并；
     只有 < FLOOR 的子章节/导语与相邻的同父兄弟合并（合并后 ≤ HARD）；导语优先并入后一个兄弟。
  R5 幻灯片：整页（正文+表格+图片描述+备注）≤ SLIDE_CAP 一块；否则按 R3 处理页内单元；不跨页合并。
  R6 单个单元超上限：表格按行均分（每组 ≤ TABLE_CAP，重复表头）；列表按列表项均分（≤ LIST_CAP）；
     段落按句均分（≤ HARD），无句末标点时按逗号，再不行硬切；图片只截 VLM 细节到 FIGURE_CAP。
     说明文字：表前的进第一片，表后的进最后一片。均分不加重叠。
  R7 块的类型：只含一个块单元（+说明）时沿用 table/chart/figure；只有文字时为 text；含多种内容时为 section。
     每张表各自生成“列名=值”行文本进入索引；meta.parts 记录块内每个元素（类型、节点、行区间、结构化表引用）。
  R8 块头、三类 ID、关联字段（section_id / section_path_ids / member_sections / part / prev_vid / next_vid）。
"""
from __future__ import annotations
import hashlib, re
from dataclasses import dataclass, field, asdict
from .doctree import Document, Locator, Node
from .table_split import html_table_to_grid

CHUNKER_VERSION = "2.0"
SOFT, HARD, FLOOR = 1000, 1500, 300            # 字符数，与 len() 一致
TABLE_CAP, LIST_CAP, SLIDE_CAP, FIGURE_CAP = 2000, 1500, 1500, 1500
LEAD_MAX = 100
TARGET, MAX, MIN_TAIL, TABLE_MAX = SOFT, HARD, FLOOR, TABLE_CAP      # 兼容旧名

BLOCK_TYPES = {"Table", "Chart", "Figure", "List"}
BACK_REF = re.compile(r"^\s*[（(]?(注|备注|说明[:：]|数据来源|资料来源|来源[:：]|以上|上表|上图|如上|表中|图中|该表|该图|此表|此图)")


@dataclass
class Chunk:
    chunk_vid: str; chunk_uid: str; content_hash: str
    doc_id: str; version: str; kind: str              # text | section | table | chart | figure
    node_ids: list[str]; parent_section: str | None; order: int
    header: str; body: str; text_for_index: str; text_for_llm: str
    locators: list[dict]; heading_path: list[str]
    meta: dict = field(default_factory=dict)
    section_id: str | None = None                     # 块所属结构单元：章节 / 幻灯片 / 工作表 / 虚拟章节
    section_path_ids: list[str] = field(default_factory=list)   # 根 → section_id 的章节 id 链
    member_sections: list[str] = field(default_factory=list)    # 块内完整包含的章节（含子孙）
    part: list[int] = field(default_factory=list)               # [i, n]：同一结构单元切成 n 块中的第 i 块
    prev_vid: str | None = None
    next_vid: str | None = None


def H(*xs): return hashlib.sha1("|".join(map(str, xs)).encode()).hexdigest()[:16]
def norm(s): return re.sub(r"\s+", " ", s).strip()

def loc_str(doc, locs):
    l = locs[0]
    if l.kind == "slide": return f"第{l.slide_no}页"
    if l.kind == "sheet": return f"工作表「{l.sheet}」{l.cell_range or ''}"
    return f"第{l.page}页" if doc.layout_kind == "paged" and (doc.meta.get("page_count_kind") not in ("logical",) and doc.file_type == "pdf") else ""

def make_header(doc: Document, hp, kind_label, locs, extra=""):
    d = f"[文档] {doc.title}（{doc.file_type.upper()}" + (f"，{doc.meta.get('modified_at','')[:10]}" if doc.meta.get("modified_at") else "") + "）"
    p = f"[位置] {' > '.join(norm(x) for x in hp)}" if hp else ""
    s = f"[片段] {kind_label}" + (f"｜{loc_str(doc, locs)}" if loc_str(doc, locs) else "") + (f"｜{extra}" if extra else "")
    return "\n".join(x for x in (d, p, s) if x)

def grid_md(rows):
    rows = [[c.replace("|", "\\|").replace("\n", " ") for c in r] for r in rows]
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + ["| " + " | ".join(r) + " |" for r in rows[1:]])

def row_serialize(header, row, copies=()):
    """copies：本行中 colspan 展开副本的列号。
    跨列合并的单元格只输出一次，列名取它覆盖的各列表头（如“2022上半/2022年下半=17700”）；
    同值但不是合并产物的单元格照常各自输出；空值跳过。"""
    from .table_split import SpanCopy
    copies = set(copies) | {j for j, v in enumerate(row) if isinstance(v, SpanCopy)}
    out, j = [], 0
    while j < min(len(header), len(row)):
        k = j + 1
        while k < len(row) and k in copies:
            k += 1
        v = row[j]
        if j not in copies and str(v).strip():
            h = "/".join(dict.fromkeys(x for x in header[j:k] if str(x).strip())) or header[j]
            out.append(f"{h}={v}")
        j = k
    return "；".join(out)


def _span_map(n: Node, grid) -> dict[int, set]:
    """{行号: colspan 副本列号集合}。优先用落盘的 span_cells（SpanCopy 在 JSON 往返后会丢失）。"""
    cells = n.attrs.get("span_cells")
    if cells is None:                      # 旧版 doctree.json 没有 span_cells：从原始 HTML 重新计算
        from .table_split import html_table_to_grid, span_cells
        cells = span_cells(grid)
        h = n.attrs.get("html") or ""
        if not cells and "<table" in h and n.attrs.get("grid_source") != "vlm":
            try:
                hg = []
                for part in h.split("\n<table")[0:1] + ["<table" + x for x in h.split("\n<table")[1:]]:
                    hg += html_table_to_grid(part)[0]
                if len(hg) == len(grid) and all(len(a) == len(b) for a, b in zip(hg, grid)):
                    cells = span_cells(hg)
            except Exception:  # noqa: BLE001
                cells = []
    m: dict[int, set] = {}
    for r, c in cells:
        m.setdefault(r, set()).add(c)
    return m


def _full_merge(row, copies) -> bool:
    """整行只有一个真实单元格、其余都是它的 colspan 副本：真正的“整行合并”"""
    return len(row) > 1 and bool(str(row[0]).strip()) and copies >= set(range(1, len(row)))



# ================================================================ 单元
@dataclass
class Unit:
    kind: str                      # text | block | section | heading | notes
    nodes: list                    # 阅读顺序（block：[前说明..., 主体, 后说明...]）
    size: int = 0
    main: Node | None = None       # block 单元的主体（表格/图表/图片/列表）
    lead: list = field(default_factory=list)
    tail: list = field(default_factory=list)
    standalone: bool = False       # 必须单独成块（列结构不同的续表：按页分开，见问题清单第 6 项）
    cont: tuple | None = None      # (k, n)：续表序号
    rows: tuple | None = None      # 表格片：数据行区间 [lo, hi)
    items: list | None = None      # 列表片：列表项
    text: str | None = None        # 文本片：切出的文字
    of: tuple | None = None        # (i, n)：同一单元切出的第 i 片
    carry: str = ""                # "next" / "prev"：过小且无法与兄弟合并，携带到后一个块的开头 / 前一个块的末尾


def _is_lead(n: Node) -> bool:
    t = (n.text or "").strip()
    return n.type == "Paragraph" and bool(t) and (t.endswith(("：", ":")) or len(t) <= LEAD_MAX)


def _is_tail(n: Node, is_last: bool) -> bool:
    t = (n.text or "").strip()
    return n.type == "Paragraph" and bool(t) and (bool(BACK_REF.match(t)) or (len(t) <= LEAD_MAX and is_last))


RULE_LABEL = {
    "whole_section": "整节成块", "whole_slide": "整页成块", "whole_page": "整页成块（幻灯片导出的 PDF）",
    "whole_untitled": "无标题内容成块", "merge_small": "合并不足 300 字的小节/导语", "balanced": "超上限，按结构边界均分",
    "single_block": "单独成块", "table_rows": "表格按行均分", "continuation": "续表（列结构不同）单独成块",
}


class Chunker:
    def __init__(self, doc: Document):
        self.doc, self.out, self.seq = doc, [], 0
        self.uid_seen: dict = {}
        self._link_key: dict = {}
        self._prefix: list = []
        self._redo: list = []

    # ================================================================ 渲染
    def render(self, n: Node) -> str:
        if n.type == "List":
            return "\n".join("  " * c.attrs.get("level", 0) + "- " + c.text for c in n.children)
        if n.type == "Equation":
            return f"$${n.attrs.get('latex', n.text)}$$"
        if n.type in ("Table", "Chart"):
            return self._table_md(n)
        if n.type == "Figure":
            return self._figure_text(n)
        if n.type == "Notes":
            return "【演讲者备注】" + n.text
        if n.type == "Comment":
            return f"【批注 {n.spans[0].cell_range or '' if n.spans else ''}】{n.text}"
        return n.text

    def _figure_text(self, n: Node, reserve: int = 0, full: bool = False) -> str:
        """reserve：同一块里附着的说明文字长度，一并计入 FIGURE_CAP。
        full=True 时不截断（用于索引文本：给 LLM 的正文截到上限，检索仍能命中完整描述）"""
        a = n.attrs; vlm = a.get("vlm") or {}
        head = [x for x in (a.get("caption"), a.get("alt_text"), vlm.get("summary")) if x]
        ocr = (a.get("ocr_text") or "")[:500]
        foot = a.get("footnote") or ""
        details = vlm.get("details") or ""
        fixed = len(" ".join(head)) + len(ocr) + len(foot) + 3 + 30 + reserve   # 30：块末尾 <asset:…> 图片引用
        if details and not full and fixed + len(details) > FIGURE_CAP:   # R6：只截 VLM 细节
            details = details[:max(0, FIGURE_CAP - fixed)] + "…"
        body = " ".join(x for x in head + [details, ocr] if x) or "[图片：待 VLM 增强]"
        return body + (f"\n{foot}" if foot else "")

    # ---------------------------------------------------------------- 表格
    def _table_rows(self, n: Node):
        """(header, rows, copies, caption)；表头 / 表题行 / 分组行识别与 v1 相同"""
        grid, hr = n.attrs.get("grid") or [], n.attrs.get("header_rows", 0)
        if not grid:
            return None
        if hr == 0: hr = 1
        spans = _span_map(n, grid)
        header = ["/".join(dict.fromkeys(x for x in col if x)) or ("类别" if j == 0 else f"列{j+1}") for j, col in enumerate(zip(*grid[:hr]))]
        title_row = None
        if len(grid) > 2 and _full_merge(grid[0], spans.get(0, set())):
            title_row = grid[0][0]; header = grid[1]; first = 2
        else:
            first = hr
        tagged, group, group_row, used = [], "", None, True
        for i in range(first, len(grid)):
            if _full_merge(grid[i], spans.get(i, set())):
                if not used: tagged.append(("", group_row))
                group, group_row, used = grid[i][0], i, False; continue
            tagged.append((group, i)); used = True
        if not used: tagged.append(("", group_row))
        grouped = any(g for g, _ in tagged)
        if grouped: header = ["分组"] + header
        body = [([g] if grouped else []) + list(grid[i]) for g, i in tagged]
        copies = [{c + grouped for c in spans.get(i, set())} for _, i in tagged]
        cap = " ".join(dict.fromkeys(x for x in (n.attrs.get("caption") or "", n.attrs.get("title") or "", title_row or "") if x))
        return header, body, copies, cap

    def _comments(self, n: Node) -> list:
        return [c for c in n.children if c.type == "Comment" and not c.noise]

    def _table_md(self, n: Node, rows=None) -> str:
        t = self._table_rows(n)
        if t is None:
            body = ((n.attrs.get("title") or "") + "\n" + (n.attrs.get("ocr_text") or n.text)).strip()
            return body or "[图表：待 VLM 增强]"
        header, body, _, cap = t
        lo, hi = rows or (0, len(body))
        out = (cap + "\n" if cap else "") + grid_md([header] + body[lo:hi])
        if n.attrs.get("grid_source") == "vlm":
            out += "\n（此表由模型从原图估读，精确数值请打开原图核对）"
        if hi >= len(body):                                          # 表注、批注放在最后一片
            if n.attrs.get("footnote"):
                out += "\n" + n.attrs["footnote"]
            for c in self._comments(n):
                out += f"\n【批注 {c.spans[0].cell_range if c.spans else ''}】{c.text}"
        return out

    def _table_index(self, n: Node, rows=None) -> str:
        t = self._table_rows(n)
        if t is None:
            return ((n.attrs.get("title") or "") + "\n" + (n.attrs.get("ocr_text") or n.text)).strip()
        header, body, copies, cap = t
        lo, hi = rows or (0, len(body))
        idx = "\n".join(row_serialize(header, r, copies[lo + k]) for k, r in enumerate(body[lo:hi]))
        by_vlm = n.attrs.get("grid_source") == "vlm"
        ocr = (n.attrs.get("ocr_text") or "").strip() if by_vlm and not n.attrs.get("ocr_source") else ""
        if ocr and lo == 0:
            idx += "\n[原图 OCR] " + ocr
        if hi >= len(body):
            if n.attrs.get("footnote"):
                idx += "\n" + n.attrs["footnote"]
            for c in self._comments(n):
                idx += f"\n批注 {c.spans[0].cell_range if c.spans else ''}：{c.text}"
        return ((cap + "\n") if cap else "") + idx

    def _table_part_meta(self, n: Node, rows=None) -> dict:
        t = self._table_rows(n)
        m = {"type": n.type, "node_id": n.node_id}
        if t is not None:
            lo, hi = rows or (0, len(t[1]))
            m.update({"rows": [lo + 1, hi], "header": t[0], "n_rows": len(t[1])})
            if t[3]: m["caption"] = t[3]
        for k in ("table_store_ref", "grid_source", "image_ref"):
            if n.attrs.get(k): m[k] = n.attrs[k]
        if n.attrs.get("formulas") and (not rows or rows[0] == 0):
            m["formulas_in_range"] = len(n.attrs["formulas"])
        if n.attrs.get("grid_source") == "vlm":
            v = n.attrs.get("vlm") or {}
            m.update({k: x for k, x in {"vlm_model": v.get("model"), "prompt_version": v.get("prompt_version")}.items() if x})
        if n.attrs.get("needs"):
            m["needs"] = list(n.attrs["needs"])
        return m

    # ================================================================ 大小
    def size_of(self, n: Node) -> int:
        if n.noise: return 0
        if n.type in ("Section", "Slide", "Sheet", "_Pseudo", "_Root"):
            own = len(n.text or "") if n.type == "Section" else 0
            return own + sum(self.size_of(c) for c in n.children)
        return len(self.render(n))

    def _is_parent(self, n: Node) -> bool:
        return n.type == "Section" and any(c.type == "Section" and not c.noise for c in n.children)

    # ================================================================ 单元化（R2）
    def units_of(self, kids: list) -> list[Unit]:
        kids = [k for k in kids if not k.noise]
        units: list[Unit] = []
        i = 0
        while i < len(kids):
            n = kids[i]
            if n.type in BLOCK_TYPES:
                lead = []
                if units and units[-1].kind == "text" and len(units[-1].nodes) == 1 and _is_lead(units[-1].nodes[0]):
                    lead = units.pop().nodes
                tail = []
                nxt = kids[i + 1] if i + 1 < len(kids) else None
                if nxt is not None and _is_tail(nxt, is_last=(i + 2 >= len(kids))):
                    tail = [nxt]; i += 1
                units += self._block_units(n, lead, tail); i += 1; continue
            if n.type == "Section":
                u = Unit("section" if [c for c in n.children if not c.noise] else "heading", [n])
                u.size = self.size_of(n); units.append(u); i += 1; continue
            u = Unit("notes" if n.type == "Notes" else "text", [n])
            u.size = self.size_of(n); units.append(u); i += 1
        return units

    def _block_units(self, n: Node, lead: list, tail: list) -> list[Unit]:
        conts = n.attrs.get("continuations") or [] if n.type == "Table" else []
        if not conts:
            u = Unit("block", lead + [n] + tail, main=n, lead=lead, tail=tail)
            extra = sum(len(x.text or "") + 1 for x in lead + tail)
            u.size = extra + (len(self._figure_text(n, reserve=extra)) if n.type == "Figure" else self.size_of(n))
            return [u]
        # 列结构不同的续表：前页与各续页分别成块，各自保留页码（问题清单第 6 项）
        cont_locs = [Locator(**c["span"]) if c.get("span") else (n.spans[k + 1] if len(n.spans) > k + 1 else None)
                     for k, c in enumerate(conts)]
        keep = [l for l in n.spans if all(l != x for x in cont_locs if x is not None)] or n.spans[:1]
        head = Node(n.node_id, n.type, spans=keep, attrs={k: v for k, v in n.attrs.items() if k != "continuations"},
                    children=n.children)
        nodes = [head] + [Node(n.node_id, n.type, spans=[loc] if loc else n.spans[-1:],
                               attrs={"grid": c.get("grid") or [], "header_rows": c.get("header_rows", 0), "html": c.get("html", ""),
                                      "span_cells": c.get("span_cells"), "caption": n.attrs.get("caption") or "",
                                      "title": n.attrs.get("title") or ""})
                          for c, loc in zip(conts, cont_locs)]
        out = []
        for k, x in enumerate(nodes):
            ld = lead if k == 0 else []; tl = tail if k == len(nodes) - 1 else []
            u = Unit("block", ld + [x] + tl, main=x, lead=ld, tail=tl, standalone=True, cont=(k, len(nodes)))
            u.size = sum(len(y.text or "") for y in ld + tl) + self.size_of(x)
            out.append(u)
        return out

    # ================================================================ 遍历入口（R1）
    def run(self):
        body = [n for n in self.doc.body if not n.noise]
        has_struct = any(n.type in ("Section", "Slide", "Sheet") for n in body)
        sizes = self.doc.meta.get("page_sizes_pt") or {}
        slide_pdf = (not has_struct and self.doc.file_type == "pdf" and bool(sizes)
                     and all(float(v[0]) / float(v[1]) >= 1.6 for v in sizes.values()))
        i = 0
        while i < len(body):
            top = body[i]
            if top.type == "Slide":
                title = top.attrs.get("title") or ""
                self.container(top, [f"第{top.attrs['slide_no']}页 {title}".strip()], [top.node_id], whole_cap=SLIDE_CAP,
                               whole_rule="whole_slide")
                i += 1; continue
            if top.type == "Sheet":
                hp = [f"工作表「{top.attrs.get('sheet_name')}」"]
                for u in self.units_of(top.children):                 # 工作表：每张表各自成块（不同区域通常互不相关）
                    self.split_units([u], hp, top, [top.node_id], rule="single_block")
                i += 1; continue
            run = []
            while i < len(body) and body[i].type not in ("Slide", "Sheet"):
                run.append(body[i]); i += 1
            if not slide_pdf:
                # 文档根当作虚拟父章节：顶层各章节各自成块，不足 FLOOR 的相邻顶层章节/无标题内容按 R4 合并
                root = Node(H(self.doc.doc_id, "root", run[0].node_id), "_Root", children=run)
                self.container(root, [], [], whole_rule="whole_untitled")
                continue
            if slide_pdf:
                pages: dict = {}
                for n in run:
                    pages.setdefault(n.spans[0].page if n.spans else None, []).append(n)
                for p, ns in pages.items():
                    first = next((x.text for x in ns if x.type == "Paragraph" and (x.text or "").strip()), "")
                    pseudo = Node(H(self.doc.doc_id, "page", p), "_Pseudo", children=ns)
                    self.container(pseudo, [f"第{p}页 {norm(first)[:30]}".strip()], [], whole_cap=SLIDE_CAP, whole_rule="whole_page")
                continue
        if self._prefix:                                              # 理论上不会剩下；保险起见单独输出
            p, self._prefix = self._prefix, []
            self.emit_units(p, [], None, [], rule="whole_untitled")
        self._link()
        return self.out

    # ================================================================ 容器（R3 / R4 / R5）
    def container(self, sec: Node, hp: list, path_ids: list, whole_cap: int = HARD, whole_rule: str = "whole_section"):
        kids = [c for c in sec.children if not c.noise]
        if not kids:
            if sec.type == "Section":                                 # 空章节：标题本身成块，不丢
                self.emit_units([Unit("heading", [sec], size=len(sec.text or ""))], hp[:-1] or hp, sec, path_ids,
                                rule="single_block")
            return
        units = self.units_of(kids)
        has_sub = any(u.kind in ("section", "heading") for u in units)
        standalone = any(u.standalone for u in units)
        carried = sum(u.size for u in self._prefix)                  # 前面携带过来的小组（会放进本容器的第一个块）
        # 叶子章节 / 幻灯片 / 无标题内容：整体 ≤ 上限时一块（R3、R5）；父章节和文档根不走这条（子章节各自成块）
        if (not has_sub or sec.type in ("Slide", "_Pseudo")) and not standalone and self.size_of(sec) + carried <= whole_cap:
            self.emit_units(units, hp, sec, path_ids, rule=whole_rule, members=self._sub_ids(sec))
            return
        if not has_sub:
            self.split_units(units, hp, sec, path_ids, rule="balanced")
            return
        self._parent(units, sec, hp, path_ids)

    def _parent(self, units: list[Unit], sec: Node, hp, path_ids):
        """R4：子章节各自成块；只合并不足 FLOOR 的子章节/导语（同父、相邻、合并后 ≤ HARD）"""
        if self._prefix:                                              # 上一层携带下来的小组：作为本层开头的单元参与合并
            units, self._prefix = list(self._prefix) + list(units), []
        for u in units:
            u.carry = ""
        groups: list[list[Unit]] = []
        for u in units:
            is_sec = u.kind in ("section", "heading")
            if is_sec or not groups or any(x.kind in ("section", "heading") for x in groups[-1]):
                groups.append([u])
            else:
                groups[-1].append(u)
        size = lambda g: sum(u.size for u in g)
        # 含“父章节”的组不参与合并：它必须继续向下拆，保证其子章节各自成块
        mergeable = lambda g: not any(u.kind == "section" and self._is_parent(u.nodes[0]) for u in g) \
            and not any(u.standalone for u in g)
        small = lambda g: size(g) < FLOOR and mergeable(g)
        # 第一遍：相邻的小组（< FLOOR）先互相合并，尽量不去打扰正常大小的兄弟章节
        gi = 0
        while gi + 1 < len(groups):
            if small(groups[gi]) and small(groups[gi + 1]) and size(groups[gi]) + size(groups[gi + 1]) <= HARD:
                groups[gi] = groups[gi] + groups.pop(gi + 1)
            else:
                gi += 1
        # 第二遍：仍不足 FLOOR 的组并入相邻兄弟——导语优先并入后一个；其余并入较小的那个邻居（合并后 ≤ HARD）
        changed = True
        while changed and len(groups) > 1:
            changed = False
            for gi, g in enumerate(groups):
                if not small(g):
                    continue
                intro = all(u.kind not in ("section", "heading") for u in g)
                cands = [j for j in (gi - 1, gi + 1)
                         if 0 <= j < len(groups) and mergeable(groups[j]) and size(groups[j]) + size(g) <= HARD]
                if not cands:
                    continue
                j = (gi + 1 if gi + 1 in cands else cands[0]) if intro else min(cands, key=lambda x: (size(groups[x]), x))
                a, b = sorted((gi, j))
                groups[a] = groups[a] + groups[b]; del groups[b]
                changed = True; break
        # 第三遍：两侧兄弟都是要继续向下拆的父章节（或合并后超上限）时，小组前置到后一个兄弟的第一个块里
        #（与导语下沉同一机制）；它是最后一个时，追加到前一个兄弟的最后一个块里
        for gi, g in enumerate(groups):
            if size(g) < FLOOR and not any(u.standalone for u in g) and len(groups) > 1:
                for u in g:
                    u.carry = "next" if gi + 1 < len(groups) else "prev"
        for gi, g in enumerate(groups):
            secs = [u for u in g if u.kind in ("section", "heading")]
            nxt = groups[gi + 1] if gi + 1 < len(groups) else None
            if all(u.carry == "next" for u in g) and nxt is not None and self._first_block_fits(nxt, size(g)):
                self._prefix += g                                     # 小组过小且无法与兄弟合并：放进后一个兄弟的第一个块
                continue
            if all(u.carry == "prev" for u in g) and self.out and \
                    len(self.out[-1].body) + size(g) <= HARD and self.out[-1].section_path_ids[:len(path_ids)] == list(path_ids):
                self._append_to_last(g, hp, sec, path_ids)            # 最后一个小组：追加到前一个块
                continue
            if len(g) == 1 and g[0].kind == "section":               # 单个子章节：在它自己的层级成块（递归）
                s = g[0].nodes[0]
                self.container(s, self._child_hp(s, hp), path_ids + [s.node_id])
                continue
            if size(g) <= HARD and not any(u.standalone for u in g):
                members = [x for u in secs for x in [u.nodes[0].node_id] + self._sub_ids(u.nodes[0])]
                self.emit_units(g, hp, sec, path_ids, rule="merge_small" if len(g) > 1 else "single_block", members=members)
            else:
                self.split_units(g, hp, sec, path_ids, rule="balanced")

    def _first_block_fits(self, g: list, extra: int) -> bool:
        """后一个兄弟组的第一个块能否再容纳 extra 字（≤ HARD）。只看第一个单元：
        子章节 → 递归看它的第一个块；其它单元 → 看它自身大小"""
        u = g[0]
        if u.kind == "section":
            n = u.nodes[0]
            kids = self.units_of(n.children)
            if not any(k.kind in ("section", "heading") for k in kids):
                total = self.size_of(n)
                if total + extra <= HARD:
                    return True
                return bool(kids) and kids[0].size + extra <= HARD and not kids[0].standalone
            return self._first_block_fits(kids, extra) if kids else False
        return sum(x.size for x in g) + extra <= HARD and not any(x.standalone for x in g)

    def _append_to_last(self, g: list, hp, sec, path_ids):
        """把一组小单元并入已输出的最后一个块：取回该块的节点，重新生成"""
        last = self.out.pop(); self.seq -= 1
        k = (last.doc_id, "/".join(last.heading_path), last.kind, norm(last.text_for_index[len(last.header) + 1:])[:60])
        self.uid_seen[k] = self.uid_seen.get(k, 1) - 1
        self._link_key.pop(last.chunk_vid, None)
        self._redo.append((last, g))
        self._prefix = []
        # 沿用被追加块自己的结构单元（它可能位于更深一层），关联字段才一致
        by = {}
        def idx(ns):
            for n in ns:
                by[n.node_id] = n; idx(n.children)
        idx(self.doc.body)
        own = by.get(last.section_id) if last.section_id else None
        members = list(last.member_sections) + [x for u in g if u.kind in ("section", "heading")
                                                for x in [u.nodes[0].node_id] + self._sub_ids(u.nodes[0])]
        self.emit_units(self._units_from_chunk(last) + list(g), last.heading_path, own if own is not None else sec,
                        last.section_path_ids, part=last.part or None, members=members, rule="merge_small")

    def _units_from_chunk(self, c) -> list:
        """按块的 meta.parts 还原单元（用于把小组追加到已输出的块上）"""
        by = {}
        def idx(ns):
            for n in ns:
                by[n.node_id] = n; idx(n.children)
        idx(self.doc.body)
        units, done = [], set()
        for p in c.meta.get("parts", []):
            n = by.get(p["node_id"])
            if n is None or p["node_id"] in done:
                continue
            if p["type"] == "Section":
                units.append(Unit("section" if n.children else "heading", [n], size=self.size_of(n)))
                done.update(self._sub_ids(n) + [n.node_id] + [x.node_id for x in self._all(n)])
                continue
            if any(x.node_id == p["node_id"] for u in units for x in u.nodes):
                continue
            units += self.units_of([n])
        return units

    def _all(self, n):
        for c in n.children:
            yield c; yield from self._all(c)

    def _child_hp(self, s: Node, hp: list) -> list:
        """子章节的位置路径：幻灯片里统一以“第N页 标题”开头；其它文档用 DocTree 里记录的完整标题路径"""
        if self.doc.layout_kind == "slides":
            return hp + [s.text]
        return s.attrs.get("heading_path") or hp + [s.text]

    def _sub_ids(self, n: Node) -> list:
        out = []
        for c in n.children:
            if c.type == "Section":
                out.append(c.node_id); out += self._sub_ids(c)
        return out

    # ================================================================ 均分（R3 / R6）
    def _cap(self, u: Unit) -> int:
        if u.kind == "block" and u.main is not None:
            return TABLE_CAP if u.main.type in ("Table", "Chart") else LIST_CAP if u.main.type == "List" else FIGURE_CAP
        return HARD

    def split_units(self, units: list[Unit], hp, sec, path_ids, rule="balanced"):
        if self._prefix:
            units, self._prefix = list(self._prefix) + list(units), []
        pieces: list[Unit] = []
        for u in units:
            if u.kind == "section" and u.size > HARD:                 # 保险：章节单元永远不按文字拆，交给递归
                s = u.nodes[0]
                self.container(s, self._child_hp(s, hp), path_ids + [s.node_id]); continue
            pieces += self.explode(u) if u.size > self._cap(u) else [u]
        if not pieces:
            return
        total = sum(p.size for p in pieces)
        target = total / max(1, -(-total // SOFT))
        groups, cur, cs = [], [], 0
        for p in pieces:
            alone = p.standalone or p.size > HARD
            if cur and (alone or any(x.standalone for x in cur) or cs + p.size > HARD
                        or (cs >= target * 0.85 and cs + p.size > target * 1.15)):
                groups.append(cur); cur, cs = [], 0
            cur.append(p); cs += p.size
        if cur: groups.append(cur)
        size = lambda g: sum(p.size for p in g)
        fixed = lambda g: any(p.standalone or p.of for p in g)         # 续表、切片：不参与合并
        changed = True                                                # 不足 FLOOR 的组并入较小的相邻组（合并后 ≤ HARD）
        while changed and len(groups) > 1:
            changed = False
            for gi, g in enumerate(groups):
                if size(g) >= FLOOR or fixed(g):
                    continue
                cands = [j for j in (gi - 1, gi + 1) if 0 <= j < len(groups) and not fixed(groups[j])
                         and size(groups[j]) + size(g) <= HARD]
                if cands:
                    j = min(cands, key=lambda x: (size(groups[x]), x))
                    a, b = sorted((gi, j)); groups[a] = groups[a] + groups[b]; del groups[b]
                    changed = True; break
        n = len(groups)
        split_id = H(sec.node_id if sec is not None else "", pieces[0].nodes[0].node_id, len(self.out))
        for gi, g in enumerate(groups, 1):
            r = rule
            if len(g) == 1 and g[0].cont: r = "continuation"
            elif len(g) == 1 and g[0].rows: r = "table_rows"
            self.emit_units(g, hp, sec, path_ids, part=[gi, n] if n > 1 else None, rule=r, split_id=split_id)

    def explode(self, u: Unit) -> list[Unit]:
        """单个单元超过自己的上限：表格按行、列表按项、文本按句/逗号均分；说明文字表前进首片、表后进末片"""
        n = u.main or u.nodes[0]
        if u.kind == "block" and n.type in ("Table", "Chart") and self._table_rows(n):
            header, body, _, _ = self._table_rows(n)
            head_len = len(grid_md([header]))
            row_len = [len(grid_md([header, r])) - head_len for r in body]
            room = max(200, TABLE_CAP - head_len - 60)
            k = max(1, -(-sum(row_len) // room)); per = sum(row_len) / k
            cuts, acc, start = [], 0, 0
            for i, L in enumerate(row_len):
                if acc and (acc + L > room or acc >= per):
                    cuts.append((start, i)); start, acc = i, 0
                acc += L
            cuts.append((start, len(body)))
            out = []
            for ci, (lo, hi) in enumerate(cuts):
                ld = u.lead if ci == 0 else []; tl = u.tail if ci == len(cuts) - 1 else []
                p = Unit("block", ld + [n] + tl, main=n, lead=ld, tail=tl, standalone=u.standalone, cont=u.cont,
                         rows=(lo, hi), of=(ci + 1, len(cuts)))
                p.size = len(self._table_md(n, (lo, hi))) + sum(len(x.text or "") for x in ld + tl)
                out.append(p)
            return out
        if u.kind == "block" and n.type == "List":
            k = max(1, -(-u.size // LIST_CAP)); per = u.size / k
            chunks, cur, acc = [], [], 0
            for it in n.children:
                L = len(it.text or "") + 4
                if cur and (acc + L > LIST_CAP or acc >= per):
                    chunks.append(cur); cur, acc = [], 0
                cur.append(it); acc += L
            if cur: chunks.append(cur)
            out = []
            for ci, its in enumerate(chunks):
                ld = u.lead if ci == 0 else []; tl = u.tail if ci == len(chunks) - 1 else []
                p = Unit("block", ld + [n] + tl, main=n, lead=ld, tail=tl, items=its, of=(ci + 1, len(chunks)))
                p.size = sum(len(x.text or "") + 4 for x in its) + sum(len(x.text or "") for x in ld + tl)
                out.append(p)
            return out
        if u.kind == "block":
            return [u]                                                # 图片在渲染时已截到 FIGURE_CAP
        text = self.render(n)                                         # 文本：句 → 逗号 → 硬切
        segs = [s for s in re.split(r"(?<=[。！？；!?;])", text) if s]
        if max((len(s) for s in segs), default=0) > HARD:
            segs = [x for s in segs for x in ([s] if len(s) <= HARD else re.split(r"(?<=[，,、])", s)) if x]
        fine = []
        for s in segs:
            while len(s) > HARD:
                fine.append(s[:HARD]); s = s[HARD:]
            fine.append(s)
        k = max(1, -(-len(text) // SOFT)); per = len(text) / k
        parts, cur = [], ""
        for s in fine:
            if cur and (len(cur) + len(s) > HARD or len(cur) >= per):
                parts.append(cur); cur = ""
            cur += s
        if cur: parts.append(cur)
        return [Unit(u.kind, [n], size=len(t), text=t, of=(ci + 1, len(parts))) for ci, t in enumerate(parts)]

    # ================================================================ 输出（R7 / R8）
    def emit_units(self, units: list[Unit], hp, sec, path_ids, part=None, members=(), rule="", split_id=None):
        if self._prefix:
            units, self._prefix = self._prefix + list(units), []
        llm, idx, parts, nodes, seen = [], [], [], [], set()
        kinds = set()

        def add(x):
            key = (x.node_id, tuple((l.page, l.slide_no, l.sheet, l.native_ref) for l in x.spans))
            if key not in seen:
                seen.add(key); nodes.append(x)

        def put(text_llm, text_idx):
            if text_llm: llm.append(text_llm)
            if text_idx: idx.append(text_idx)

        def section_inline(s: Node, depth: int):
            add(s)
            put(("#" * min(depth, 6)) + " " + s.text, s.text)
            parts.append({"type": "Section", "node_id": s.node_id, "title": s.text})
            for v in self.units_of(s.children):
                one(v, depth + 1)

        def one(u: Unit, depth: int = 2):
            if u.kind in ("section", "heading"):
                kinds.add("section"); section_inline(u.nodes[0], depth); return
            if u.kind == "block":
                n = u.main
                for x in u.lead:
                    add(x); put(x.text, x.text)
                add(n)
                if n.type in ("Table", "Chart"):
                    put(self._table_md(n, u.rows), self._table_index(n, u.rows))
                    pm = self._table_part_meta(n, u.rows)
                    if u.of: pm["slice"] = list(u.of)
                    if u.cont: pm["continuation"] = list(u.cont)
                    parts.append(pm); kinds.add("chart" if n.type == "Chart" else "table")
                    if pm.get("rows") is None or u.rows is None or u.rows[1] >= pm.get("n_rows", 0):
                        for c in self._comments(n): add(c)
                elif n.type == "Figure":
                    t = self._figure_text(n, reserve=sum(len(x.text or "") + 1 for x in u.lead + u.tail))
                    put(t + f"\n<asset:{n.attrs.get('asset_id')}>", self._figure_text(n, full=True))
                    parts.append({"type": "Figure", "node_id": n.node_id, "asset_id": n.attrs.get("asset_id"),
                                  **({"needs": list(n.attrs["needs"])} if n.attrs.get("needs") else {})})
                    kinds.add("figure")
                else:                                                    # List
                    items = u.items or n.children
                    t = "\n".join("  " * c.attrs.get("level", 0) + "- " + c.text for c in items)
                    put(t, t)
                    pm = {"type": "List", "node_id": n.node_id}
                    if u.items is not None:
                        pos = [n.children.index(c) + 1 for c in u.items]
                        pm["items"] = [pos[0], pos[-1]]
                    if u.of: pm["slice"] = list(u.of)
                    parts.append(pm); kinds.add("text")
                for x in u.tail:
                    add(x); put(x.text, x.text)
                return
            n = u.nodes[0]
            add(n)
            t = u.text if u.text is not None else self.render(n)
            put(t, t)
            pm = {"type": n.type, "node_id": n.node_id}
            if u.of: pm["slice"] = list(u.of)
            parts.append(pm)
            kinds.add("text")

        for u in units:
            one(u)
        if not nodes:
            return
        members = list(dict.fromkeys(list(members) + [x for u in units if u.kind in ("section", "heading")
                                                      for x in [u.nodes[0].node_id] + self._sub_ids(u.nodes[0])]))
        blocks = [u for u in units if u.kind == "block" and u.main is not None and u.main.type != "List"]
        if len(units) == 1 and len(blocks) == 1:
            kind = {"Table": "table", "Chart": "chart", "Figure": "figure"}[blocks[0].main.type]
        elif kinds <= {"text"}:
            kind = "text"
        else:
            kind = "section"
        label = {"text": "正文", "section": "章节", "table": "表格", "chart": "图表数据", "figure": "图片"}[kind]
        tparts = [p for p in parts if p["type"] in ("Table", "Chart")]
        extra = ""
        if kind in ("table", "chart"):
            p0 = tparts[0]
            if p0.get("grid_source") == "vlm": label += "（模型估读）"
            bits = [p0.get("caption", "")]
            if p0.get("continuation"): bits.append(f"续表 {p0['continuation'][0] + 1}/{p0['continuation'][1]}（列结构与前页不同）" if p0["continuation"][0] else "")
            if p0.get("slice"): bits.append(f"续表 {p0['slice'][0]}/{p0['slice'][1]}，数据行 {p0['rows'][0]}-{p0['rows'][1]}")
            extra = " ".join(b for b in bits if b)
        elif part:
            extra = f"第 {part[0]}/{part[1]} 部分"
        meta: dict = {"parts": parts, "rule": rule, "rule_label": RULE_LABEL.get(rule, rule)}
        needs = [x for p in parts for x in (p.get("needs") or [])]
        if needs: meta["needs"] = needs
        if kind == "figure":
            meta["asset_id"] = next(p["asset_id"] for p in parts if p["type"] == "Figure")
        if kind in ("table", "chart"):                                 # 单表块：保留 v1 的平铺字段
            for k in ("table_store_ref", "rows", "header", "grid_source", "image_ref", "vlm_model", "prompt_version", "formulas_in_range"):
                if k in tparts[0]: meta[k] = tparts[0][k]
        self._emit(kind, nodes, "\n".join(llm), "\n".join(idx), hp, sec, path_ids, label, extra, meta, part, list(members), parts,
                   split_id)

    def _emit(self, kind, nodes, body, idx_body, hp, sec, path_ids, label, extra, meta, part, members, parts, split_id=None):
        locs = [l for n in nodes for l in n.spans]
        header = make_header(self.doc, hp, label, locs, extra)
        tfi = header + "\n" + idx_body
        ch = hashlib.sha1(norm(tfi).encode()).hexdigest()[:16]
        self.seq += 1
        # chunk_uid：只用跨版本稳定的信息——章节路径、类型、内容锚点（索引文本开头），同节内重复时追加出现序号
        base = (self.doc.doc_id, "/".join(hp), kind, norm(idx_body)[:60])
        k = self.uid_seen.get(base, 0); self.uid_seen[base] = k + 1
        uid = H(*base, k)
        slice_key = "|".join(f"{p['node_id'][:8]}:{p.get('rows', '')}:{p.get('items', '')}:{p.get('slice', '')}:{p.get('continuation', '')}"
                             for p in parts)
        vid = H(self.doc.doc_id, self.doc.version, *[n.node_id for n in nodes], slice_key, part or "")
        real = sec is not None and sec.type in ("Section", "Slide", "Sheet")
        sid = sec.node_id if real else None
        c = Chunk(vid, uid, ch, self.doc.doc_id, self.doc.version, kind, list(dict.fromkeys(n.node_id for n in nodes)),
                  sid, self.seq, header, body, tfi, header + "\n" + body, [asdict(l) for l in locs], list(hp), meta,
                  section_id=sid, section_path_ids=list(path_ids), member_sections=members, part=list(part) if part else [])
        self.out.append(c)
        if part:
            self._link_key[vid] = split_id or (sec.node_id if sec is not None else "")

    def _link(self):
        """同一结构单元被均分成多块时，用 prev_vid / next_vid 按阅读顺序串起来"""
        groups: dict = {}
        for c in self.out:
            if c.chunk_vid in self._link_key:
                groups.setdefault(self._link_key[c.chunk_vid], []).append(c)
        for cs in groups.values():
            for a, b in zip(cs, cs[1:]):
                a.next_vid, b.prev_vid = b.chunk_vid, a.chunk_vid
