"""核心解析适配、DocTree 建模、表格合并单元格展开与结构化切分（Chunker v2）回归测试。

运行：cd backend && REDUCIO_KB_ROOT=/tmp/rr_test_kb python -m pytest tests -q
全部用合成输入调用真实的适配器、切分器和流水线函数，不联网、不调用 MinerU。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("REDUCIO_KB_ROOT", tempfile.mkdtemp(prefix="rr_test_kb_"))

import pytest  # noqa: E402

from reducio.core.mineru_adapter import from_mineru_middle  # noqa: E402
from reducio.core.chunker import Chunker  # noqa: E402
from reducio.core.doctree import Document, Locator, Node, SCHEMA_VERSION  # noqa: E402


# ---------------------------------------------------------------- 构造工具
def run(*pages, file_type="pdf", kind="paged"):
    doc = Document(SCHEMA_VERSION, "demo", "v1", "样例", f"demo.{file_type}", file_type, "hash", kind)
    middle = {"metadata": {"producer": {"version": "4.2.3"}}, "extensions": {"mineru": {"tier": "flash"}}, "pages": []}
    for i, blocks in enumerate(pages):
        middle["pages"].append({"page_idx": i, "blocks": [dict(b, index=j) for j, b in enumerate(blocks)]})
    from_mineru_middle(middle, doc, page_kind={"slides": "slide", "sheets": "sheet"}.get(kind, "page"))
    return doc, Chunker(doc).run()


def table(rows, continued=False, raw_html=None):
    html = raw_html or ("<table>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows) + "</table>")
    return {"type": "table", "content": [{"type": "table_body", "content": html}], "continues_prev": continued}


def para(text):
    return {"type": "text", "content": [{"type": "text", "content": text}]}


def heading(text, level):
    return dict(para(text), type="paragraph_title", level=level)


def walk(nodes):
    for n in nodes:
        yield n
        yield from walk(n.children)


# ---------------------------------------------------------------- 7. 写入键唯一
def test_7_vid_unique_within_table_groups():
    # v2：单表上限 2000 字，4 行 × 约 860 字 → 按行均分成 2 组
    _, chunks = run([table([["甲", "乙"]] + [["A", "x" * 850 + str(i)] for i in range(4)])])
    assert len(chunks) == 2 and [c.meta["rows"] for c in chunks] == [[1, 2], [3, 4]]
    assert len({c.chunk_vid for c in chunks}) == 2, "同一表格的不同分组必须有不同的 VID"
    assert len({c.chunk_uid for c in chunks}) == 2


def test_7_vid_stable_across_reruns():
    _, a = run([table([["甲", "乙"]] + [["A", "x" * 850 + str(i)] for i in range(4)])])
    _, b = run([table([["甲", "乙"]] + [["A", "x" * 850 + str(i)] for i in range(4)])])
    assert [c.chunk_vid for c in a] == [c.chunk_vid for c in b], "同一产物重跑时 VID 必须保持不变（幂等）"


# ---------------------------------------------------------------- 9. 跨页继承标题
def test_9_heading_path_carries_over_page_break():
    _, chunks = run([heading("预算", 1), para("第一页正文。" * 8)], [para("第二页正文。" * 8)])
    c = next(c for c in chunks if "第二页正文" in c.body)
    assert c.heading_path == ["预算"]
    assert c.parent_section is not None


def test_9_new_heading_on_next_page_still_closes_previous():
    # v2：两个顶层章节都足够大时各自成块；“二”不能继承“一”的路径
    _, chunks = run([heading("一", 1), para("甲" * 400)], [heading("二", 1), para("乙" * 400)])
    assert next(c for c in chunks if "乙" * 10 in c.body).heading_path == ["二"]


def test_9_small_top_sections_merged_keep_own_headings():
    # v2：两个顶层章节都不足 300 字时合并成一块，块内用小标题区分，乙仍在“二”之下
    _, chunks = run([heading("一", 1), para("甲" * 50)], [heading("二", 1), para("乙" * 50)])
    lines = chunks[0].body.splitlines()
    assert len(chunks) == 1 and lines.index("## 二") < next(i for i, x in enumerate(lines) if "乙" in x)


def test_9_slides_do_not_inherit_across_slides():
    _, chunks = run([heading("第一页标题", 2), heading("小节", 3), para("一" * 40)],
                    [heading("第二页标题", 2), para("二" * 40)], file_type="pptx", kind="slides")
    c = next(c for c in chunks if "二" * 10 in c.body)
    assert "小节" not in " ".join(c.heading_path)


# ---------------------------------------------------------------- 5. 短句不跨节
def test_5_pending_short_sentence_stays_in_its_section():
    """v2：甲、乙都不足 300 字，合并为父章节下的一个块，但各自保留小节标题，短句仍归属甲节"""
    _, chunks = run([heading("父", 1), heading("甲", 2), para("不得报销。"), heading("乙", 2), para("允许申请。" * 10)])
    c = next(c for c in chunks if "不得报销" in c.body)
    lines = c.body.splitlines()
    assert lines.index("## 甲") < lines.index("不得报销。") < lines.index("## 乙"), "短句必须在甲的标题之下、乙的标题之前"
    assert len(c.member_sections) == 2


def test_5_short_sentence_not_attached_to_next_section_when_sections_large():
    _, chunks = run([heading("父", 1), heading("甲", 2), para("不得报销。"), para("甲" * 400),
                     heading("乙", 2), para("允许申请。" * 80)])
    c = next(c for c in chunks if "不得报销" in c.body)
    assert c.heading_path == ["父", "甲"] and "允许申请" not in c.body


def test_5_lead_in_still_merges_into_following_table_in_same_section():
    _, chunks = run([heading("节", 1), para("如下机型："), table([["型号", "数量"], ["A", "1"]])])
    c = next(c for c in chunks if c.kind == "table")
    assert "如下机型" in c.body, "同一节内的引导短句仍应并入后面的表格"


# ---------------------------------------------------------------- 4. 只有真实合并单元格才是分组行 / 表题行
def test_4_equal_value_row_is_data_not_group():
    _, chunks = run([table([["Q1", "Q2"], ["0", "0"], ["1", "2"]])])
    idx = chunks[0].text_for_index
    assert "Q1=0；Q2=0" in idx, "两期都为 0 的普通行必须保留为数据行"
    assert "分组=" not in idx


def test_4_real_colspan_group_row_still_detected():
    html = ("<table><thead><tr><th>概念</th><th>A</th><th>B</th></tr></thead><tbody>"
            "<tr><th colspan=\"3\">请求结构</th></tr><tr><td>端点</td><td>a</td><td>b</td></tr></tbody></table>")
    _, chunks = run([table(None, raw_html=html)])
    assert "分组=请求结构" in chunks[0].text_for_index


def test_4_equal_first_row_is_header_not_title():
    """首行两格同值但没有合并属性：应是表头，不能被当成表题把数据行吞成表头"""
    _, chunks = run([table([["x", "x"], ["1", "2"], ["3", "4"]])])
    lines = chunks[0].text_for_index.splitlines()
    assert lines[-2:] == ["x=1；x=2", "x=3；x=4"]


def test_4_real_colspan_title_row_still_detected():
    html = ("<table><tr><td colspan=\"2\">收益节奏（星辰云侧）</td></tr><tr><td>类别</td><td>2023年</td></tr>"
            "<tr><td>成本优化</td><td>4200w</td></tr></table>")
    _, chunks = run([table(None, raw_html=html)])
    assert "收益节奏" in chunks[0].header
    assert "类别=成本优化" in chunks[0].text_for_index


# ---------------------------------------------------------------- 2. 无有效网格不清待办
def test_2_table_task_without_grid_keeps_needs():
    from reducio import pipeline
    n = Node("n", "Table", spans=[Locator("page", page=1)], attrs={"needs": ["vlm_table"], "ocr_text": "原始OCR"})
    ok = pipeline._apply_vlm(n, "table", {"details": "图中表格不可辨认", "model": "m", "prompt_version": "p"})
    assert ok is False
    assert n.attrs["needs"] == ["vlm_table"]
    assert "grid" not in n.attrs


def test_2_table_task_with_grid_clears_needs():
    from reducio import pipeline
    n = Node("n", "Table", spans=[Locator("page", page=1)], attrs={"needs": ["vlm_table"], "ocr_text": "原始OCR"})
    ok = pipeline._apply_vlm(n, "table", {"details": "| 项 | 值 |\n|---|---|\n| 甲 | 7 |", "model": "m", "prompt_version": "p"})
    assert ok is True and n.attrs["needs"] == [] and n.attrs["grid_source"] == "vlm"
    assert n.attrs["ocr_text"] == "原始OCR", "原始 OCR 不能被模型输出覆盖"


def test_2_describe_task_clears_needs_with_summary():
    from reducio import pipeline
    n = Node("n", "Figure", spans=[Locator("page", page=1)], attrs={"needs": ["vlm"], "asset_id": "a"})
    assert pipeline._apply_vlm(n, "describe", {"summary": "一张架构图", "model": "m", "prompt_version": "p"}) is True
    assert n.attrs["needs"] == []


# ---------------------------------------------------------------- 3. OCR 与来源进入 chunk
def test_3_ocr_and_grid_source_reach_chunk():
    doc = Document(SCHEMA_VERSION, "demo", "v1", "样例", "demo.pdf", "pdf", "hash", "paged")
    token = "仅原始OCR含有的唯一词"
    doc.body.append(Node("n", "Table", text=token, spans=[Locator("page", page=1)],
                         attrs={"ocr_text": token, "grid_source": "vlm", "header_rows": 1, "image_ref": "images/t.jpg",
                                "grid": [["项目", "值"], ["甲", "7"]]}))
    c = Chunker(doc).run()[0]
    assert token in c.text_for_index, "OCR 原文必须进入索引文本"
    assert c.meta.get("grid_source") == "vlm"
    assert c.meta.get("image_ref") == "images/t.jpg"
    assert "模型" in c.header or "估读" in c.body or "VLM" in c.body, "给 LLM 的文本里要能看出表格由模型重建"


def test_3_native_table_unchanged():
    _, chunks = run([table([["项目", "值"], ["甲", "7"]])])
    assert "grid_source" not in chunks[0].meta


# ---------------------------------------------------------------- 8. 发布状态与覆盖率
def _gate(ref_lines, tree_texts, ext="docx"):
    from unittest.mock import patch
    from types import SimpleNamespace
    import docx
    import pypdf
    from reducio import pipeline
    d = Document(SCHEMA_VERSION, "demo", "v1", "t", f"x.{ext}", ext, "h", "paged")
    for i, t in enumerate(tree_texts):
        d.body.append(Node(f"n{i}", "Paragraph", text=t, spans=[Locator("page", page=1)]))
    P = {"gate": Path(tempfile.mkdtemp()) / "gate.json"}
    if ext == "docx":
        ref = SimpleNamespace(paragraphs=[SimpleNamespace(text=s) for s in ref_lines], tables=[])
        with patch.object(docx, "Document", return_value=ref):
            return pipeline._gate(d, Path("x.docx"), "docx", P), json.loads(P["gate"].read_text())
    page = SimpleNamespace(extract_text=lambda: "\n".join(ref_lines))
    with patch.object(pypdf, "PdfReader", return_value=SimpleNamespace(pages=[page])):
        return pipeline._gate(d, Path("x.pdf"), "pdf", P), json.loads(P["gate"].read_text())


def test_8_low_coverage_is_needs_review():
    (state, _), g = _gate(["第一段保留", "第二段丢失"], ["第一段保留"])
    assert state == "warn" and g["publish_state"] == "needs_review"


def test_8_repeated_paragraph_counted_by_multiplicity():
    (state, _), g = _gate(["第一段保留内容", "第一段保留内容"], ["第一段保留内容"])
    assert g["coverage"] < 1.0 and g["publish_state"] == "needs_review"


def test_8_english_numeric_pdf_is_measurable():
    (state, _), g = _gate(["Invoice 2450 USD 2026-11-23"], ["Invoice 2450 USD 2026-11-23"], ext="pdf")
    assert g["coverage"] == 1.0 and g["publish_state"] == "passed"


def test_8_unmeasured_state():
    from reducio import pipeline
    d = Document(SCHEMA_VERSION, "demo", "v1", "t", "x.png", "png", "h", "paged")
    P = {"gate": Path(tempfile.mkdtemp()) / "gate.json"}
    state, _ = pipeline._gate(d, Path("x.png"), "png", P)
    assert state == "skipped" and json.loads(P["gate"].read_text())["publish_state"] == "unmeasured"


# ---------------------------------------------------------------- 6. 列数不同的续表可检索
def test_6_mismatched_continuation_is_searchable():
    doc, chunks = run([table([["甲", "乙"], ["1", "2"]])],
                      [table([["甲", "乙", "丙"], ["续页唯一词", "3", "4"]], continued=True)])
    assert any("续页唯一词" in c.text_for_index for c in chunks)
    c = next(c for c in chunks if "续页唯一词" in c.text_for_index)
    assert {loc["page"] for loc in c.locators} == {2}, "后页切块的定位应指向第 2 页"


def test_6_matching_continuation_still_merged():
    doc, chunks = run([table([["甲", "乙"], ["1", "2"]])], [table([["3", "4"]], continued=True)])
    tables = [n for n in walk(doc.body) if n.type == "Table"]
    assert len(tables) == 1 and tables[0].attrs.get("merged_continuation") == 1


# ---------------------------------------------------------------- 1. 定位符可被 mineru read 回读
def test_1_native_ref_is_one_based_block_no():
    """MinerU 的 read 把块号减 1 后匹配 block.index，所以 index=0 的块对外块号是 1"""
    doc, chunks = run([para("第一块正文" * 10), para("第二块正文" * 10)], [para("次页第一块" * 10)])
    refs = {n.text[:5]: [s.native_ref for s in n.spans] for n in walk(doc.body)}
    assert refs["第一块正文"] == ["tier:flash/page:1/block:1"]
    assert refs["第二块正文"] == ["tier:flash/page:1/block:2"]
    assert refs["次页第一块"] == ["tier:flash/page:2/block:1"]
    assert all(not loc["native_ref"].endswith("/block:0") for c in chunks for loc in c.locators)


# ---------------------------------------------------------------- 讨论确认项：缓存键含上下文（Q3）、只保留最新版（Q4）、无效结果可重试
def test_q3_cache_key_differs_by_context():
    from reducio import pipeline
    cfg = {"model": "deepseek-flash", "image_detail": "original"}
    base = {"sha1": "abc", "task": "describe", "vars": {"doc_title": "A", "heading_path": "一", "page": 1, "near_text": "x", "task": "describe"}}
    other = dict(base, vars=dict(base["vars"], heading_path="二"))
    k1, k2 = pipeline.vlm_cache_key(base, "vlm_enrich@v1", cfg), pipeline.vlm_cache_key(other, "vlm_enrich@v1", cfg)
    assert k1 != k2 and k1.startswith("abc__vlm_enrich@v1__")
    assert k1 == pipeline.vlm_cache_key(dict(base), "vlm_enrich@v1", cfg), "同图同上下文必须命中同一缓存"
    assert k1 != pipeline.vlm_cache_key(base, "vlm_enrich@v2", cfg)


def test_retry_after_unusable_result():
    from reducio import pipeline
    n = Node("n", "Table", spans=[Locator("page", page=1)], attrs={"needs": ["vlm_table"], "ocr_text": "原始OCR"})
    assert pipeline._apply_vlm(n, "table", {"details": "看不清", "model": "m"}) is False
    assert n.attrs["needs"] == ["vlm_table"] and "vlm_last_failure" in n.attrs
    assert pipeline._apply_vlm(n, "table", {"details": "| 项 | 值 |\n|---|---|\n| 甲 | 7 |", "model": "m"}) is True
    assert n.attrs["needs"] == [] and "vlm_last_failure" not in n.attrs and n.attrs["grid"][1] == ["甲", "7"]


def test_q4_prune_old_versions(tmp_path, monkeypatch):
    from reducio import pipeline, registry
    monkeypatch.setattr(pipeline, "KB_ROOT", tmp_path)
    for sub in ("raw", "parsed"):
        for v in ("v_old", "v_new"):
            (tmp_path / sub / "d_x" / v).mkdir(parents=True)
    (tmp_path / "preview" / "d_x").mkdir(parents=True)
    (tmp_path / "preview" / "d_x" / "v_old.pdf").write_text("x"); (tmp_path / "preview" / "d_x" / "v_new.pdf").write_text("x")
    called = {}
    monkeypatch.setattr(registry, "prune_versions", lambda d, k: called.update(d=d, k=k))
    pipeline.prune_old_versions("d_x", "v_new")
    for sub in ("raw", "parsed"):
        assert [p.name for p in (tmp_path / sub / "d_x").iterdir()] == ["v_new"]
    assert [p.name for p in (tmp_path / "preview" / "d_x").iterdir()] == ["v_new.pdf"]
    assert called == {"d": "d_x", "k": "v_new"}


# ================================================================ v2：结构单元优先、字数只当上限
def _sec(title, level, *paras):
    return [heading(title, level)] + [para(p) for p in paras]


def test_v2_leaf_section_whole_when_under_hard():
    """案例 1：2.4 节四段 145+188+167+112=612 字，整节一块（v1 会切成 502 + 112）"""
    _, chunks = run(_sec("2.4 节", 2, "甲" * 145, "乙" * 188, "丙" * 167, "丁" * 112))
    assert len(chunks) == 1 and chunks[0].kind == "text"
    assert all(x * 10 in chunks[0].body for x in "甲乙丙丁")


def test_v2_leaf_over_hard_is_balanced_with_links():
    _, chunks = run(_sec("长节", 1, *["字" * 150] * 12))               # 1800 字 > 1500
    assert len(chunks) == 2 and all(c.part[1] == 2 for c in chunks)
    sizes = [c.body.count("字") for c in chunks]
    assert abs(sizes[0] - sizes[1]) <= 150, "均分：两块大小相近"
    assert chunks[0].next_vid == chunks[1].chunk_vid and chunks[1].prev_vid == chunks[0].chunk_vid
    assert len({c.section_id for c in chunks}) == 1


def test_v2_table_with_summary_after_is_one_chunk():
    """案例 2：表后总结段（本节最后一段，≤100 字）并入表格"""
    _, chunks = run([heading("1.1", 2), table([["资源层", "任务"], ["H800", "训练"]]), para("总体判断：H800 适合主力训练。")])
    assert len(chunks) == 1 and "总体判断" in chunks[0].body


def test_v2_mixed_leaf_section_becomes_section_chunk_with_table_rows_indexed():
    _, chunks = run([heading("4.1", 2), para("H800 具备 CUDA 与 Tensor 计算能力，" * 4),
                     table([["原资源", "判断"], ["A800", "适合"]]), para("补充说明" * 40)])
    c = chunks[0]
    assert len(chunks) == 1 and c.kind == "section"
    assert "原资源=A800；判断=适合" in c.text_for_index, "混合块里每张表仍有逐行“列名=值”"
    assert [p["type"] for p in c.meta["parts"]] == ["Paragraph", "Table", "Paragraph"]
    assert c.meta["parts"][1]["rows"] == [1, 1]


def test_v2_sibling_subsections_separate_small_ones_merged():
    _, chunks = run([heading("二", 1), heading("2.1", 2), para("甲" * 500), heading("2.2", 2), para("乙" * 150),
                     heading("2.3", 2), para("丙" * 160), heading("2.4", 2), para("丁" * 600)])
    by = [(c.body.count("甲"), c.body.count("乙"), c.body.count("丙"), c.body.count("丁")) for c in chunks]
    assert len(chunks) == 3, by
    assert (500, 0, 0, 0) in by, "2.1 单独一块"
    assert (0, 150, 160, 0) in by, "2.2、2.3 都不足 300：先互相合并（合并后 ≥ 300，不再打扰大兄弟）"
    assert (0, 0, 0, 600) in by, "2.4 单独一块"


def test_v2_small_run_still_under_floor_joins_smaller_neighbour():
    _, chunks = run([heading("二", 1), heading("2.1", 2), para("甲" * 500), heading("2.2", 2), para("乙" * 80),
                     heading("2.3", 2), para("丙" * 90), heading("2.4", 2), para("丁" * 900)])
    by = [(c.body.count("甲"), c.body.count("乙"), c.body.count("丙"), c.body.count("丁")) for c in chunks]
    assert by == [(500, 80, 90, 0), (0, 0, 0, 900)], "合并后仍不足 300：并入较小的邻居（2.1），2.4 不动"


def test_v2_parent_intro_goes_to_first_child_block():
    _, chunks = run([heading("二", 1), para("本章从三个方面展开："), heading("2.1", 2), para("甲" * 500), heading("2.2", 2), para("乙" * 500)])
    first = next(c for c in chunks if "本章从三个方面展开" in c.body)
    assert "甲" * 10 in first.body and "乙" * 10 not in first.body


def test_v2_empty_section_heading_is_kept():
    _, chunks = run([heading("二", 1), heading("运营方向", 2), heading("拓展方向", 2), para("内容" * 300)])
    assert any("运营方向" in c.text_for_index for c in chunks), "只有标题的小节，标题也要能检索到"


def test_v2_slide_whole_when_under_cap():
    _, chunks = run([heading("页标题", 2), para("要点一" * 10), table([["a", "b"], ["1", "2"]]), para("要点二" * 10)],
                    file_type="pptx", kind="slides")
    assert len(chunks) == 1 and chunks[0].section_id is not None


def test_v2_list_over_cap_split_by_items_with_lead():
    items = "".join(f"<li>{'项' * 120}{i}</li>" for i in range(15))
    lst = {"type": "list", "content": [{"type": "text", "content": f"- {'项' * 120}{i}"} for i in range(15)]}
    _, chunks = run([heading("节", 1), para("主要措施如下："), lst])
    assert len(chunks) == 2, [len(c.body) for c in chunks]
    assert "主要措施如下" in chunks[0].body and "主要措施如下" not in chunks[1].body
    assert all(len(c.body) <= 1500 + 50 for c in chunks)


def test_v2_no_content_lost_or_duplicated():
    doc, chunks = run(_sec("一", 1, *["句子。" * 60] * 9) + [table([["k", "v"]] + [["r" + str(i), "x" * 90] for i in range(40)])])
    leaf_ids = {n.node_id for n in walk(doc.body) if n.type in ("Paragraph", "Table")}
    covered = {i for c in chunks for i in c.node_ids}
    assert leaf_ids <= covered
    para_text = "".join(n.text for n in walk(doc.body) if n.type == "Paragraph")
    body_text = "".join(c.body for c in chunks if c.kind != "table")
    assert body_text.count("句子。") == para_text.count("句子。"), "正文不能重复也不能丢"
    assert all(len(c.body) <= 2000 + 200 for c in chunks)


def test_v2_untitled_pdf_content_is_packed():
    doc, chunks = run([para("第" * 60) for _ in range(20)], [para("页" * 60) for _ in range(20)])
    assert len(chunks) <= 3 and all(len(c.body) <= 1500 for c in chunks)


def test_v2_caption_and_footnote_reach_chunk():
    blk = table([["GPU", "FP32"], ["L20", "59.8"]])
    blk["content"].append({"type": "table_caption", "content": [{"type": "text", "content": "表中 FP32 为通用 CUDA 计算峰值"}]})
    blk["content"].append({"type": "table_footnote", "content": [{"type": "text", "content": "数据来源：厂商白皮书"}]})
    doc, chunks = run([heading("3.1", 2), blk])
    t = next(n for n in walk(doc.body) if n.type == "Table")
    assert t.attrs["caption"].startswith("表中 FP32") and t.attrs["footnote"] == "数据来源：厂商白皮书"
    assert "表中 FP32" in chunks[0].text_for_index and "数据来源：厂商白皮书" in chunks[0].text_for_llm


def test_v2_small_section_between_large_siblings_never_overflows():
    """小节夹在两个大兄弟之间、并入任何一边都会超上限：宁可单独成块，也不能超过 HARD"""
    _, chunks = run([heading("二", 1), heading("2.1", 2), para("甲" * 1400), heading("2.2", 2), para("乙" * 100),
                     heading("2.3", 2), para("丙" * 1400)])
    assert [c.body.count(x) for c, x in zip(chunks, "甲乙丙")] == [1400, 100, 1400]
    assert all(len(c.body) <= 1500 for c in chunks)


def test_v2_small_section_carried_into_next_sibling_when_it_fits():
    _, chunks = run([heading("二", 1), heading("2.1", 2), para("甲" * 1400), heading("2.2", 2), para("乙" * 100),
                     heading("2.3", 2), para("丙" * 700)])
    assert len(chunks) == 2 and "乙" * 100 in chunks[1].body and "丙" * 700 in chunks[1].body
    assert len(chunks[1].member_sections) == 2


def test_v2_last_small_section_appended_to_previous_block():
    _, chunks = run([heading("二", 1), heading("2.1", 2), para("甲" * 800), heading("2.2", 2), para("乙" * 100)])
    assert len(chunks) == 1 and chunks[0].body.count("乙") == 100


def test_v2_association_fields_consistent():
    doc, chunks = run([heading("一", 1), heading("1.1", 2), para("甲" * 1200), para("乙" * 900),
                       heading("1.2", 2), para("丙" * 500)])
    ids = {n.node_id: n for n in walk(doc.body)}
    for c in chunks:
        assert c.section_id in ids and c.section_path_ids[-1] == c.section_id
        assert all(ids[x].type == "Section" for x in c.section_path_ids)
    split = [c for c in chunks if c.part]
    assert len(split) == 2 and split[0].next_vid == split[1].chunk_vid and split[1].prev_vid == split[0].chunk_vid
    assert split[0].section_id == split[1].section_id
