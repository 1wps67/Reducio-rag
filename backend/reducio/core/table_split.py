"""HTML 表格 -> 规整网格 -> 按行分组切分并重复表头（固定代码，无 LLM）"""
import re
from bs4 import BeautifulSoup

class SpanCopy(str):
    """colspan 展开出来的副本单元格：值与左侧相同，但标记为合并产物"""

def html_table_to_grid(html):
    """展开 rowspan/colspan，返回 (grid, header_rows)。header_rows 依据 <thead>/<th> 判定。"""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    rows = table.find_all("tr")
    grid, pending = [], {}          # pending[(r,c)] = 被上方 rowspan 占用的值
    header_rows = 0
    for r, tr in enumerate(rows):
        cells = tr.find_all(["td", "th"])
        row, c = [], 0
        has_thead = table.find("thead") is not None
        # 有 <thead> 时只认 thead 内的行为表头；否则才用“整行都是 th”判定（避免 tbody 内的分组行被当成表头）
        is_header = tr.find_parent("thead") is not None if has_thead else bool(cells and all(x.name == "th" for x in cells))
        for cell in cells:
            while (r, c) in pending:
                row.append(pending.pop((r, c))); c += 1
            for br in cell.find_all("br"): br.replace_with("\n")
            text = re.sub(r"[ \t]*\n[ \t]*", " / ", cell.get_text("", strip=True))
            rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
            for dc in range(cs):
                row.append(text if dc == 0 else SpanCopy(text))
                for dr in range(1, rs):
                    pending[(r + dr, c + dc)] = text if dc == 0 else SpanCopy(text)
            c += cs
        while (r, c) in pending:
            row.append(pending.pop((r, c))); c += 1
        grid.append(row)
        if is_header and r == header_rows:
            header_rows += 1
    width = max(len(x) for x in grid)
    grid = [x + [""] * (width - len(x)) for x in grid]
    if header_rows == 0:            # 无显式表头时启发式：首行全非数字视为表头
        if all(not _is_num(v) for v in grid[0]):
            header_rows = 1
    return grid, header_rows

def span_cells(grid):
    """colspan 展开副本的坐标 [[行, 列], ...]。SpanCopy 标记在 JSON 落盘后会丢失，
    所以由适配器把它存进节点属性 span_cells，重新切分时据此判断“真实合并单元格”。"""
    return [[r, c] for r, row in enumerate(grid) for c, v in enumerate(row) if isinstance(v, SpanCopy)]

def _is_num(s):
    try: float(s.replace(",", "").replace("%", "")); return True
    except ValueError: return False

def to_md(rows):
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)

def split_table(html, max_chars=800, caption=""):
    grid, h = html_table_to_grid(html)
    header = grid[:h] if h else []
    # 多行表头压平为一行："一级/二级"
    flat_header = ["/".join(dict.fromkeys(col)) for col in zip(*header)] if header else [f"列{i+1}" for i in range(len(grid[0]))]
    body = grid[h:]
    chunks, cur, start = [], [], 0
    base = len(to_md([flat_header]))
    for i, row in enumerate(body):
        size = len(to_md([flat_header] + cur + [row]))
        if cur and size > max_chars:
            chunks.append({"rows": (start, start + len(cur) - 1), "md": to_md([flat_header] + cur)})
            cur, start = [], i
        cur.append(row)
    if cur:
        chunks.append({"rows": (start, start + len(cur) - 1), "md": to_md([flat_header] + cur)})
    n = len(chunks)
    for k, ch in enumerate(chunks, 1):
        ch["md"] = f"{caption}（续表 {k}/{n}，数据行 {ch['rows'][0]+1}-{ch['rows'][1]+1}）\n" + ch["md"] if n > 1 else ch["md"]
    return chunks

if __name__ == "__main__":
    html = """<table><thead>
      <tr><th rowspan="2">区域</th><th colspan="2">2025 Q3</th><th colspan="2">2025 Q4</th></tr>
      <tr><th>收入</th><th>成本</th><th>收入</th><th>成本</th></tr></thead><tbody>""" + "".join(
      f"<tr><td>区域{i}</td><td>{i*10}</td><td>{i*7}</td><td>{i*11}</td><td>{i*8}</td></tr>" for i in range(1, 30)) + "</tbody></table>"
    for ch in split_table(html, max_chars=400, caption="表3 分区域收支"):
        print(ch["md"], "\n---")
