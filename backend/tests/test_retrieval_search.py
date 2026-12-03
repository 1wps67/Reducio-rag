"""在线检索编排单元测试：校验、ACL 前置过滤、行级定位、DocTree 传播组装、置信门控级联、共形拒答与故障降级。"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from reducio.core.chunker import Chunker
from reducio.core.doctree import Builder, Document, Locator, SCHEMA_VERSION
from reducio.retrieval.records import build_doc_records
from reducio.retrieval.store import IndexStore
from tests.test_retrieval_index import FakeTriModalEmbedder, _make_sample_doc


def _make_split_and_vlm_doc(doc_id: str = "d_pub02") -> Document:
    """公开文档（空 ACL）：含超长切分章节（产生 prev_vid/next_vid）+ 一张 VLM 估读扫描表 + 一页隐藏幻灯片。"""
    doc = Document(
        schema_version=SCHEMA_VERSION,
        doc_id=doc_id,
        version="v_1",
        title="2025 星辰云 IDC 上云容灾规范",
        file_name="idc_spec.pdf",
        file_type="pdf",
        content_hash="sha256:def",
        layout_kind="paged",
        acl={},
    )
    b = Builder(doc)
    sec = b.new(
        "Section",
        None,
        "s_long",
        text="第一章 专线容灾切换细则",
        spans=[Locator("page", page=1, block_index=0)],
        attrs={"level": 1, "heading_path": ["第一章 专线容灾切换细则"]},
    )
    # 构造 >1600 字叶子节，使 Chunker v2 切成 2 个带 prev_vid / next_vid 的相连块
    b.new(
        "Paragraph",
        sec,
        "p_a",
        text="专线主备自动切换触发条件包括丢包率连续30秒超过5%或RTT超过15ms。" + ("主备探测心跳间隔为200毫秒，通过BGP社区属性自动引流。" * 32),
        spans=[Locator("page", page=1, block_index=1)],
    )
    b.new(
        "Paragraph",
        sec,
        "p_b",
        text="切换演练回切窗口固定在凌晨03:00至05:00之间，回切前须核对核心数据库GTID同步零延迟。" + ("演练期间值班SRE需全程监控推流成功率指标。" * 32),
        spans=[Locator("page", page=2, block_index=0)],
    )

    sec_vlm = b.new(
        "Section",
        None,
        "s_vlm",
        text="第二章 扫描件机柜报价表",
        spans=[Locator("page", page=3, block_index=0)],
        attrs={"level": 1, "heading_path": ["第二章 扫描件机柜报价表"]},
    )
    b.new(
        "Table",
        sec_vlm,
        "t_vlm",
        text="机房 机柜月租",
        spans=[Locator("page", page=3, block_index=1)],
        attrs={
            "grid": [["机房区域", "8KW机柜月租"], ["华南番禺节点", "约 6,800 元/月"], ["华东松江节点", "约 7,500 元/月"]],
            "header_rows": 1,
            "caption": "表2 扫描件机柜估读单价",
            "grid_source": "vlm",
            "image_ref": "images/scan_table.jpg",
        },
    )
    return doc


def test_search_validation_and_acl_prefilter(tmp_path: Path):
    from reducio.retrieval.search import SearchEngine

    store = IndexStore(tmp_path / "idx", embedder=FakeTriModalEmbedder())
    # d_sample01 有 ACL: allow_groups=['infra','ai'], deny_users=['guest']
    d1 = _make_sample_doc("d_acl01", "v_1")
    store.upsert_doc("d_acl01", "v_1", build_doc_records(d1, [asdict(c) for c in Chunker(d1).run()]))
    # d_pub02 公开文档
    d2 = _make_split_and_vlm_doc("d_pub02")
    store.upsert_doc("d_pub02", "v_1", build_doc_records(d2, [asdict(c) for c in Chunker(d2).run()]))

    engine = SearchEngine(store)

    with pytest.raises(ValueError, match="查询"):
        engine.search("   ")
    with pytest.raises(ValueError, match="mode"):
        engine.search("H800", mode="invalid_mode")

    # 1) 未传用户组时，受限文档 d_acl01 绝不可被召回
    r_anon = engine.search("RTX6000Ada H800-80G", mode="fast", user_id="bob", user_groups=[])
    assert all(x["doc_id"] != "d_acl01" for x in r_anon["results"])

    # 2) 传 allow_groups=['infra'] 时，可正常命中 d_acl01 并精确定位到第 5 行！
    r_infra = engine.search("RTX6000Ada 回归基准压测", mode="fast", user_id="alice", user_groups=["infra"])
    assert len(r_infra["results"]) >= 1
    top = r_infra["results"][0]
    assert top["doc_id"] == "d_acl01"
    assert 5 in (top.get("matched_rows") or [])
    assert top["table_store_ref"] == "sqlite://kb/t_d_sample01_t1"

    # 3) deny_users 优先级高于 allow_groups
    r_denied = engine.search("RTX6000Ada H800-80G", mode="fast", user_id="guest", user_groups=["infra"])
    assert all(x["doc_id"] != "d_acl01" for x in r_denied["results"])

    # 4) doc_ids 范围过滤
    r_scoped = engine.search("专线切换", mode="fast", doc_ids=["d_pub02"])
    assert all(x["doc_id"] == "d_pub02" for x in r_scoped["results"])


def test_search_vlm_warning_and_split_chunk_context_assembly(tmp_path: Path):
    from reducio.retrieval.search import SearchEngine

    store = IndexStore(tmp_path / "idx", embedder=FakeTriModalEmbedder())
    d2 = _make_split_and_vlm_doc("d_pub02")
    recs = build_doc_records(d2, [asdict(c) for c in Chunker(d2).run()])
    store.upsert_doc("d_pub02", "v_1", recs)
    engine = SearchEngine(store)

    # 1) VLM 估读表格命中必须返回 vlm_warning=True 与原图路径
    res_vlm = engine.search("华南番禺节点 8KW机柜月租", mode="fast")
    top_vlm = res_vlm["results"][0]
    assert top_vlm["grid_source"] == "vlm"
    assert top_vlm["vlm_warning"] is True
    assert top_vlm["vlm_image_path"] == "images/scan_table.jpg"

    # 2) 超长切分章节通过 DocTree 图传播同时进入候选，并在 assembled_context 中按序合并还原
    res_split = engine.search("专线主备自动切换触发条件与凌晨回切窗口GTID同步", mode="fast", budget_chars=6000)
    assert "自动切换触发条件" in res_split["assembled_context"]
    assert "GTID同步零延迟" in res_split["assembled_context"]


def test_cascade_gate_llm_abstention_and_timeout_fallback(tmp_path: Path):
    from reducio.retrieval.search import SearchEngine

    store = IndexStore(tmp_path / "idx", embedder=FakeTriModalEmbedder())
    d2 = _make_split_and_vlm_doc("d_pub02")
    store.upsert_doc("d_pub02", "v_1", build_doc_records(d2, [asdict(c) for c in Chunker(d2).run()]))

    llm_calls = []

    def fake_llm_rerank(query: str, candidates: list[dict]) -> dict[str, float]:
        llm_calls.append(query)
        if "火星基地核聚变预算" in query:
            # 不可答诱饵题：所有候选打 0 分
            return {c["chunk_vid"]: 0.0 for c in candidates}
        # 正常题：给含“松江节点”的块打 3 分
        return {c["chunk_vid"]: (3.0 if "松江" in c["index_body"] else 0.0) for c in candidates}

    engine = SearchEngine(store, llm_reranker=fake_llm_rerank)

    # 1) 不可答诱饵题（词面重叠极低 → 门控 g(q) <= tau_gate → 自动进入 LLM 复核并触发共形拒答！）
    r_unans = engine.search("星辰云2029年火星基地核聚变预算单价是多少", mode="cascade")
    assert len(llm_calls) == 1
    assert r_unans["abstained"] is True
    assert r_unans["confidence"] == "low"

    # 2) quality 模式强制调 LLM 精排，把松江节点排在第一位且不拒答
    r_qual = engine.search("上海那边的机柜一个月大概多少钱", mode="quality")
    assert r_qual["abstained"] is False
    assert "松江" in r_qual["results"][0]["snippet"]
    assert r_qual["results"][0]["rank_source"] == "llm_listwise"

    # 3) 当 LLM 抛超时/网络异常时，严禁 500，自动降级回退并记录 degraded 标记
    def broken_llm(query: str, candidates: list[dict]) -> dict[str, float]:
        raise TimeoutError("DeepSeek API request timed out")

    engine_broken = SearchEngine(store, llm_reranker=broken_llm)
    r_deg = engine_broken.search("华南番禺节点机柜报价", mode="quality")
    assert len(r_deg["results"]) >= 1
    assert "llm_rerank_failed" in r_deg["degraded"]
