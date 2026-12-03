"""原生 Markdown (.md / .markdown) -> MinerU middle_json 适配器（零外部子进程，毫秒级 AST 解析）。

特性：
  1. 前置剥离并解析 YAML Frontmatter（提取 title / author / tags 等元数据，防止 `---` 被误判为 Setext 二级标题）；
  2. 基于 markdown-it-py (CommonMark + GFM table) 无损提取多级标题、行内加粗/超链接/代码、列表、代码块、独立公式块（$$...$$）；
  3. 同时支持 GFM 竖线表格与内嵌原生 HTML <table>（含 rowspan/colspan 合并单元格）；
  4. 安全处理图片：支持内嵌 data:image base64，并在目录扫描导入时支持源目录内的相对路径图片（严格拦截 `../` 路径越界）；
  5. 为每个 block 记录源文件 1-based 行号区间 `line_range: [start, end]`，供五栏看板源码直读双向高亮。
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import re
from typing import Any

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
import yaml

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?\r?\n)---(?:\r?\n|\Z)", re.DOTALL)
_DATA_IMG_RE = re.compile(r"^data:image/([a-zA-Z0-9+.\-]+);base64,(.+)$", re.DOTALL)
_BLOCK_MATH_RE = re.compile(r"(?m)^[ \t]*\$\$[ \t]*\r?\n(.*?)\r?\n[ \t]*\$\$[ \t]*$")


def extract_frontmatter(raw_md: str) -> tuple[dict[str, Any], str, int]:
    """剥离文件开头的 YAML Frontmatter，返回 (meta_dict, body_text, line_offset)。"""
    text = raw_md.lstrip("\ufeff")
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text, 0
    yaml_str = m.group(1)
    try:
        parsed = yaml.safe_load(yaml_str)
    except Exception:  # noqa: BLE001
        parsed = None
    if not isinstance(parsed, dict):
        return {}, text, 0
    prefix_lines = text[: m.end()].count("\n")
    return parsed, text[m.end() :], prefix_lines


def _inline_tokens_to_spans(children: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """把 markdown-it 的 inline.children 转为 middle_json span 结构（保留 bold / link / code_inline）并收集内嵌图片。"""
    spans: list[dict[str, Any]] = []
    images: list[dict[str, str]] = []
    bold_depth = 0
    italic_depth = 0
    link_href: str | None = None
    link_buf: list[str] = []

    for tok in children or []:
        t = tok.type
        if t == "strong_open":
            bold_depth += 1
        elif t == "strong_close":
            bold_depth = max(0, bold_depth - 1)
        elif t == "em_open":
            italic_depth += 1
        elif t == "em_close":
            italic_depth = max(0, italic_depth - 1)
        elif t == "link_open":
            link_href = tok.attrGet("href") or ""
            link_buf = []
        elif t == "link_close":
            ltxt = "".join(link_buf).strip()
            if ltxt:
                spans.append({"type": "hyperlink", "content": ltxt, "url": link_href or ""})
            link_href = None
            link_buf = []
        elif t == "code_inline":
            if link_href is not None:
                link_buf.append(f"`{tok.content}`")
            else:
                spans.append({"type": "code_inline", "content": tok.content})
        elif t == "image":
            src = tok.attrGet("src") or ""
            alt = tok.content or ("".join(c.content for c in (tok.children or []) if c.content))
            images.append({"src": src, "alt": alt.strip()})
        elif t in ("softbreak", "hardbreak"):
            if link_href is not None:
                link_buf.append(" ")
            else:
                spans.append({"type": "text", "content": "\n"})
        elif t == "text":
            if link_href is not None:
                link_buf.append(tok.content)
            elif tok.content:
                styles = []
                if bold_depth > 0:
                    styles.append("bold")
                if italic_depth > 0:
                    styles.append("italic")
                sp: dict[str, Any] = {"type": "text", "content": tok.content}
                if styles:
                    sp["styles"] = styles
                spans.append(sp)
        elif tok.content:
            spans.append({"type": "text", "content": tok.content})

    return spans, images


def _resolve_md_image(
    src: str,
    alt: str,
    *,
    asset_dir: Path | None,
    source_dir: Path | None,
) -> dict[str, Any]:
    """解析 Markdown 图片引用：支持 data:image base64 与受控本地相对路径，拦截越界访问。"""
    raw_bytes = b""
    ext = "png"

    m_data = _DATA_IMG_RE.match(src.strip())
    if m_data:
        fmt = m_data.group(1).lower()
        ext = "jpg" if "jpeg" in fmt or "jpg" in fmt else ("webp" if "webp" in fmt else ("gif" if "gif" in fmt else "png"))
        try:
            raw_bytes = base64.b64decode(m_data.group(2))
        except Exception:  # noqa: BLE001
            raw_bytes = b""
    elif source_dir and src and not src.startswith(("http://", "https://", "//", "/")):
        try:
            clean_rel = src.split("?", 1)[0].split("#", 1)[0]
            base_resolved = source_dir.resolve()
            cand = (base_resolved / clean_rel).resolve()
            if cand.is_relative_to(base_resolved) and cand.is_file():
                sfx = cand.suffix.lower().lstrip(".")
                if sfx in ("png", "jpg", "jpeg", "webp", "gif"):
                    raw_bytes = cand.read_bytes()
                    ext = "jpg" if sfx == "jpeg" else sfx
        except OSError:
            raw_bytes = b""

    if raw_bytes and asset_dir is not None:
        sha = hashlib.sha1(raw_bytes).hexdigest()[:12]
        img_sub = asset_dir / "images"
        img_sub.mkdir(parents=True, exist_ok=True)
        fname = f"md_img_{sha}.{ext}"
        (img_sub / fname).write_bytes(raw_bytes)
        ib: dict[str, Any] = {"type": "image_body", "image_path": f"images/{fname}", "content": alt}
        content_list: list[dict[str, Any]] = [ib]
        if alt:
            content_list.append({"type": "image_caption", "content": alt})
        return {"type": "image", "content": content_list}

    # 无本地图片字节（例如外链图片、越界路径或单文件上传时缺失本地相对图）：转为纯文本图注节点，不污染二进制 assets 库
    fallback_alt = alt or f"图片引用（{Path(src.split('?')[0]).name or src[:40]}）"
    return {
        "type": "text",
        "content": [{"type": "text", "content": f"【图片说明】{fallback_alt}"}],
    }


def _collect_list_items(tokens: list[Any], start: int) -> tuple[list[str], int]:
    """消费一个顶层列表（支持嵌套子列表缩进），返回 (items_text_list, close_index)。"""
    open_tok = tokens[start]
    close_type = "bullet_list_close" if open_tok.type == "bullet_list_open" else "ordered_list_close"
    depth = 1
    i = start + 1
    items: list[str] = []
    item_stack: list[list[str]] = []
    list_kind_stack = [open_tok.type]
    ord_counters = [int(open_tok.attrGet("start") or 1)]

    while i < len(tokens) and depth > 0:
        tok = tokens[i]
        if tok.type in ("bullet_list_open", "ordered_list_open"):
            # 若父列表项已有前缀文字，先刷出父项行
            if item_stack and "".join(item_stack[-1]).strip():
                lv = max(0, len(list_kind_stack) - 1)
                prefix = f"{ord_counters[-1] - 1}. " if list_kind_stack[-1] == "ordered_list_open" else "- "
                items.append(("  " * lv) + prefix + "".join(item_stack[-1]).strip())
                item_stack[-1] = []
            depth += 1
            list_kind_stack.append(tok.type)
            ord_counters.append(int(tok.attrGet("start") or 1))
        elif tok.type in ("bullet_list_close", "ordered_list_close"):
            depth -= 1
            list_kind_stack.pop()
            ord_counters.pop()
            if depth == 0 and tok.type == close_type:
                break
        elif tok.type == "list_item_open":
            if list_kind_stack[-1] == "ordered_list_open":
                ord_counters[-1] += 1
            item_stack.append([])
        elif tok.type == "list_item_close":
            buf = "".join(item_stack.pop()).strip() if item_stack else ""
            if buf:
                lv = max(0, len(list_kind_stack) - 1)
                prefix = f"{ord_counters[-1] - 1}. " if list_kind_stack[-1] == "ordered_list_open" else "- "
                items.append(("  " * lv) + prefix + buf)
        elif tok.type == "inline" and item_stack:
            spans, _ = _inline_tokens_to_spans(tok.children or [])
            txt = "".join(
                (f"`{s['content']}`" if s["type"] == "code_inline" else s.get("content", ""))
                for s in spans
            )
            if item_stack[-1]:
                item_stack[-1].append(" " + txt)
            else:
                item_stack[-1].append(txt)
        i += 1

    return items, i


def markdown_to_middle_json(
    raw_md: str,
    *,
    asset_dir: Path | None = None,
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """将 Markdown 文本解析为与 MinerU 4.x 兼容的 middle_json 结构。"""
    frontmatter, body_md, line_offset = extract_frontmatter(raw_md)

    # 将独立的 `$$ ... $$` 多行公式块转为特殊语言标记围栏块，防止被拆碎或吃掉反斜杠
    def _math_repl(m: re.Match) -> str:
        inner = m.group(1)
        return f"```__reducio_math__\n{inner}\n```"

    pre_md = _BLOCK_MATH_RE.sub(_math_repl, body_md)

    md = MarkdownIt("commonmark").enable(["table", "strikethrough"])
    tokens = md.parse(pre_md)

    blocks: list[dict[str, Any]] = []

    def _lrange(tok_map: list[int] | None) -> list[int] | None:
        if not tok_map or len(tok_map) != 2:
            return None
        return [tok_map[0] + line_offset + 1, max(tok_map[0] + 1, tok_map[1]) + line_offset]

    def _emit(blk: dict[str, Any], tok_map: list[int] | None = None):
        blk["index"] = len(blocks)
        lr = _lrange(tok_map)
        if lr:
            blk["line_range"] = lr
        blocks.append(blk)

    i = 0
    seen_h1 = False
    while i < len(tokens):
        tok = tokens[i]
        t = tok.type

        if t == "heading_open":
            lvl = int(tok.tag[1]) if tok.tag and tok.tag.startswith("h") and tok.tag[1:].isdigit() else 1
            inline_tok = tokens[i + 1] if i + 1 < len(tokens) and tokens[i + 1].type == "inline" else None
            spans, _ = _inline_tokens_to_spans(inline_tok.children if inline_tok else [])
            btype = "doc_title" if (lvl == 1 and not seen_h1 and not frontmatter.get("title")) else "paragraph_title"
            if lvl == 1:
                seen_h1 = True
            _emit({"type": btype, "level": lvl, "content": spans}, tok.map)
            i += 3
            continue

        if t == "paragraph_open":
            inline_tok = tokens[i + 1] if i + 1 < len(tokens) and tokens[i + 1].type == "inline" else None
            spans, imgs = _inline_tokens_to_spans(inline_tok.children if inline_tok else [])
            # 单行 `$$ ... $$` 公式段落识别
            raw_inline = (inline_tok.content or "").strip() if inline_tok else ""
            if raw_inline.startswith("$$") and raw_inline.endswith("$$") and len(raw_inline) > 4:
                _emit({"type": "interline_equation", "content": [{"type": "text", "content": raw_inline.strip("$ \n")}]}, tok.map)
                i += 3
                continue
            if spans and any((s.get("content") or "").strip() for s in spans):
                _emit({"type": "text", "content": spans}, tok.map)
            for im in imgs:
                _emit(_resolve_md_image(im["src"], im["alt"], asset_dir=asset_dir, source_dir=source_dir), tok.map)
            i += 3
            continue

        if t in ("bullet_list_open", "ordered_list_open"):
            items, end_i = _collect_list_items(tokens, i)
            if items:
                _emit({"type": "list", "content": [{"type": "text", "content": it} for it in items]}, tok.map)
            i = end_i + 1
            continue

        if t == "table_open":
            end_i = i + 1
            while end_i < len(tokens) and tokens[end_i].type != "table_close":
                end_i += 1
            tbl_html = md.renderer.render(tokens[i : min(len(tokens), end_i + 1)], md.options, {})
            _emit({"type": "table", "content": [{"type": "table_body", "content": tbl_html.strip()}]}, tok.map)
            i = end_i + 1
            continue

        if t in ("fence", "code_block"):
            info = (tok.info or "").strip()
            code_txt = (tok.content or "").rstrip("\n")
            if info == "__reducio_math__":
                _emit({"type": "interline_equation", "content": [{"type": "text", "content": code_txt.strip()}]}, tok.map)
            elif code_txt.strip():
                _emit(
                    {
                        "type": "code",
                        "guess_lang": info.split()[0] if info else "",
                        "content": [{"type": "text", "content": code_txt}],
                    },
                    tok.map,
                )
            i += 1
            continue

        if t == "blockquote_open":
            end_i = i + 1
            depth = 1
            q_parts: list[str] = []
            while end_i < len(tokens) and depth > 0:
                qt = tokens[end_i]
                if qt.type == "blockquote_open":
                    depth += 1
                elif qt.type == "blockquote_close":
                    depth -= 1
                elif qt.type == "inline" and qt.content.strip():
                    q_parts.append(qt.content.strip())
                end_i += 1
            if q_parts:
                _emit({"type": "text", "content": [{"type": "text", "content": "＞ " + "\n＞ ".join(q_parts)}]}, tok.map)
            i = end_i
            continue

        if t == "html_block":
            raw_html = (tok.content or "").strip()
            if "<table" in raw_html.lower():
                soup = BeautifulSoup(raw_html, "lxml")
                for tbl_tag in soup.find_all("table"):
                    _emit({"type": "table", "content": [{"type": "table_body", "content": str(tbl_tag)}]}, tok.map)
                for tbl_tag in soup.find_all("table"):
                    tbl_tag.decompose()
                rem_txt = soup.get_text(" ", strip=True)
                if rem_txt:
                    _emit({"type": "text", "content": [{"type": "text", "content": rem_txt}]}, tok.map)
            else:
                soup = BeautifulSoup(raw_html, "lxml")
                for bad in soup(["script", "style"]):
                    bad.decompose()
                vis = soup.get_text(" ", strip=True)
                if vis:
                    _emit({"type": "text", "content": [{"type": "text", "content": vis}]}, tok.map)
            i += 1
            continue

        i += 1

    doc_meta: dict[str, Any] = {}
    if frontmatter:
        doc_meta["frontmatter"] = {k: str(v) if not isinstance(v, (str, int, float, bool, list, dict)) else v for k, v in frontmatter.items()}
        if isinstance(frontmatter.get("title"), str) and frontmatter["title"].strip():
            doc_meta["title"] = frontmatter["title"].strip()

    return {
        "metadata": {
            "producer": {"name": "markdown-it-py", "version": "4.3.0"},
            "document": doc_meta,
        },
        "extensions": {"mineru": {"tier": "native_md", "parse_mode": "markdown_ast"}},
        "pages": [{"page_idx": 0, "blocks": blocks}],
    }


def extract_markdown_reference_tokens(raw_md: str) -> list[str]:
    """独立参照词元抽取器（用于完整度门禁 gate.json 比对，剥离 Frontmatter 与语法装饰符）。"""
    _, body, _ = extract_frontmatter(raw_md)
    # 去掉 data:image 长串与链接目标 URL，保留锚文本与图片 alt
    s = re.sub(r"\(data:image/[^)]+\)", "()", body)
    s = re.sub(r"\]\([^)\n]+\)", "]", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"^```[^\n]*$", " ", s, flags=re.MULTILINE)
    return re.findall(r"[\u4e00-\u9fff]{3,}|[A-Za-z_][A-Za-z0-9_]{3,}|\d{3,}", s)
