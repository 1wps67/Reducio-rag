"""索引记录抽取、分词、CSR-BM25F 与三模态本地存储单元测试（不依赖联网下载大模型）。"""
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from reducio.core.chunker import Chunker
from reducio.core.doctree import Builder, Document, Locator, Node, SCHEMA_VERSION


def _make_sample_doc(doc_id: str = "d_sample01", version: str = "v_001") -> Document:
    doc = Document(
        schema_version=SCHEMA_VERSION,
        doc_id=doc_id,
        version=version,
        title="GPU 算力升级与资源池整合方案",
        file_name="gpu_plan.docx",
        file_type="docx",
        content_hash="sha256:abc",
        layout_kind="paged",
        acl={"allow_groups": ["infra", "ai"], "deny_users": ["guest"]},
    )
    b = Builder(doc)
    sec1 = b.new(
        "Section",
        None,
        "s1",
        text="一、资源分工与技术依据",
        spans=[Locator("page", page=1, block_index=0)],
        attrs={"level": 1, "heading_path": ["一、资源分工与技术依据"]},
    )
    # 独立论述段（>100字、句号结尾，不被当作表前短引导）+ 紧邻 5 行表格（总长 < 1500 字 → Chunker v2 生成 kind='section' 混合块！）
    b.new(
        "Paragraph",
        sec1,
        "p1",
        text=(
            "本节系统阐述新一代算力集群的架构演进目标，结合大模型预训练、强化学习后训练与高并发直播实时推理的实际负载特征，"
            "对存量老旧服务器与新增高性能节点进行统一编排，明确 H800 与 L20 两类算力池的核心职责分工、网络拓扑要求与跨部门容量调度边界。"
        ),
        spans=[Locator("page", page=1, block_index=1)],
        attrs={"inline": [{"type": "bold", "text": "核心职责分工"}, {"type": "link", "text": "容量台账", "href": "http://x"}]},
    )
    grid = [
        ["资源池", "显卡型号", "承载任务", "单机带宽"],
        ["主力训练池", "H800-80G", "Qwen2.5-32B 预训练", "3,200 Gbps"],
        ["多模态池", "H800-SXM", "DiT 数字人生成", "3,200 Gbps"],
        ["在线推理池", "L20-48G", "直播弹幕实时审核", "800 Gbps"],
        ["离线批处理池", "A10-24G", "历史录播转码特征提取", "600 Gbps"],
        ["评测沙箱池", "RTX6000Ada-16G", "回归基准压测", "400 Gbps"],
    ]
    b.new(
        "Table",
        sec1,
        "t1",
        text="资源池 显卡型号",
        spans=[Locator("page", page=1, block_index=2)],
        attrs={
            "grid": grid,
            "header_rows": 1,
            "caption": "表1 算力池资源配置明细",
            "table_store_ref": "sqlite://kb/t_d_sample01_t1",
            "grid_source": "layout",
        },
    )

    sec2 = b.new(
        "Section",
        None,
        "s2",
        text="二、跨机房架构拓扑",
        spans=[Locator("page", page=2, block_index=0)],
        attrs={"level": 1, "heading_path": ["二、跨机房架构拓扑"]},
    )
    long_ocr = "架构固定词头 " * 80 + "尾部唯一OCR词元_ZX99"
    b.new(
        "Figure",
        sec2,
        "f1",
        text="",
        spans=[Locator("page", page=2, block_index=1)],
        attrs={
            "asset_id": "img_topo01",
            "caption": "图2 星辰云双活专线拓扑",
            "ocr_text": long_ocr,
            "vlm": {
                "type": "flowchart",
                "summary": "展示广州与深圳机房通过 2ms 低时延专线互联。",
                "details": "广州核心交换机 -> 专线 -> 深圳推理集群",
                "entities": ["广州核心机房", "深圳推理集群"],
                "keywords": ["双活专线", "RTT小于2ms"],
                "confidence": "high",
            },
        },
    )
    doc.assets["img_topo01"] = {"path": "images/topo01.png", "sha1": "111"}
    return doc


class FakeTriModalEmbedder:
    """确定性纯内存测试编码器：验证缓存复用、三模态写入与向量范数，无需加载 570MB 模型。"""

    model_id = "fake-bge-m3-test"

    def __init__(self):
        self.encode_calls = 0

    def is_ready(self) -> bool:
        return True

    def sanity_ok(self) -> bool:
        return True

    def encode_documents(self, texts: list[str]) -> tuple[np.ndarray, list[dict[str, float]]]:
        self.encode_calls += len(texts)
        vecs = np.zeros((len(texts), 1024), dtype=np.float32)
        sparse_list: list[dict[str, float]] = []
        for i, t in enumerate(texts):
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.standard_normal(1024).astype(np.float32)
            # 注入语义锚点维度以便确定性测试匹配
            if "H800" in t or "训练" in t:
                v[0] += 8.0
            if "专线" in t or "拓扑" in t or "ZX99" in t:
                v[1] += 8.0
            v /= np.linalg.norm(v) + 1e-9
            vecs[i] = v
            sp = {}
            if "H800" in t or "h800" in t.lower():
                sp["tok_h800"] = 1.8
            if "RTX6000Ada" in t or "rtx6000ada" in t.lower():
                sp["tok_rtx6000ada"] = 2.1
            sparse_list.append(sp)
        return vecs, sparse_list

    def encode_sub_passages(self, texts: list[str]) -> np.ndarray:
        vecs, _ = self.encode_documents(texts)
        return vecs

    def encode_query(self, query: str) -> tuple[np.ndarray, dict[str, float]]:
        vecs, sps = self.encode_documents([query])
        return vecs[0], sps[0]


def test_tokenizer_normalizes_numbers_and_splits_alphanum_codes(tmp_path: Path):
    from reducio.retrieval.tokenize import norm_text, tokenize_search

    assert norm_text("Ｈ８００ 带宽 3,200.5 Gbps") == "h800 带宽 3200.5 gbps"
    toks = tokenize_search("RTX6000Ada 与 H800-80G 的吞吐对比")
    assert "rtx6000ada" in toks
    assert "rtx" in toks
    assert "ada" in toks
    assert "h800" in toks
    assert "800" in toks
    assert "80g" in toks

    # 自定义词典热加载
    ud = tmp_path / "userdict.txt"
    ud.write_text("超低时延双活专线 100 n\n", encoding="utf-8")
    toks_custom = tokenize_search("部署超低时延双活专线方案", userdict_path=ud)
    assert "超低时延双活专线" in toks_custom


def test_records_extracts_hidden_section_tables_and_doctree_salient_signals():
    from reducio.retrieval.records import build_doc_records

    doc = _make_sample_doc()
    chunks = [asdict(c) for c in Chunker(doc).run()]
    # 第一个块因为“短引导段 + 表格” ≤ 1500 字，Chunker v2 生成 kind='section'
    assert chunks[0]["kind"] == "section"

    recs = build_doc_records(doc, chunks, publish_state="passed")
    assert len(recs) == 2

    r_sec = recs[0]
    # 1) 即使 kind='section'，也必须从 meta.parts 完整提取表格结构、逐行 KV 与 table_store_ref
    assert len(r_sec["tables"]) == 1
    assert r_sec["tables"][0]["table_store_ref"] == "sqlite://kb/t_d_sample01_t1"
    assert len(r_sec["tables"][0]["row_items"]) == 5
    assert "显卡型号=RTX6000Ada-16G" in r_sec["fields"]["table_kv"]
    # 2) 提取行内加粗词与表头进入 salient 字段
    assert "核心职责分工" in r_sec["fields"]["salient"]
    assert "显卡型号" in r_sec["fields"]["salient"]
    # 3) 含 ≥4 行表格的块触发按需多粒度子向量（>1 条子块）
    assert len(r_sec["sub_passages"]) >= 2
    # 4) 权限与发布状态补齐
    assert r_sec["acl"]["allow_groups"] == ["infra", "ai"]
    assert r_sec["publish_state"] == "passed"

    r_fig = recs[1]
    # 5) 提取 VLM entities/keywords 以及超过 500 字的尾部唯一 OCR 词元！
    assert "双活专线" in r_fig["fields"]["salient"]
    assert "深圳推理集群" in r_fig["fields"]["salient"]
    assert "尾部唯一OCR词元_ZX99" in r_fig["fields"]["ocr"]
    assert r_fig["figure"]["asset_path"] == "images/topo01.png"


def test_index_store_upsert_cache_reuse_remove_and_self_check(tmp_path: Path):
    from reducio.retrieval.records import build_doc_records
    from reducio.retrieval.store import IndexStore

    emb = FakeTriModalEmbedder()
    store = IndexStore(tmp_path / "index", embedder=emb)

    doc = _make_sample_doc("d_01", "v_1")
    chunks = [asdict(c) for c in Chunker(doc).run()]
    recs = build_doc_records(doc, chunks, publish_state="passed")

    info1 = store.upsert_doc("d_01", "v_1", recs)
    assert info1["chunks"] == 2
    assert info1["semantic_ready"] is True
    first_calls = emb.encode_calls
    assert first_calls > 0

    # 改版仅修改第 2 节文字：第 1 块 content_hash 不变，必须命中向量缓存免重算！
    doc2 = _make_sample_doc("d_01", "v_2")
    doc2.body[1].children[0].attrs["vlm"]["summary"] = "更新后的双活专线描述。"
    chunks2 = [asdict(c) for c in Chunker(doc2).run()]
    recs2 = build_doc_records(doc2, chunks2, publish_state="passed")
    calls_before = emb.encode_calls
    info2 = store.upsert_doc("d_01", "v_2", recs2)
    assert info2["cache_hits"] >= 1
    assert emb.encode_calls - calls_before < first_calls

    # 8 项自检报告全部通过
    report = store.self_check()
    assert report["ok"] is True
    assert report["checks"]["unique_vid"] is True
    assert report["checks"]["vector_alignment"] is True
    assert report["checks"]["vector_norm_valid"] is True
    assert report["checks"]["table_kv_complete"] is True
    assert report["checks"]["acl_present"] is True

    # CSR BM25F 能精确搜到超过 500 字尾部的唯一 OCR 词与混合块第 5 行型号
    hit_idx, _, _ = store.search_bm25f("尾部唯一OCR词元_ZX99", top_k=5)
    assert len(hit_idx) >= 1
    assert store.get_record(int(hit_idx[0]))["chunk_vid"] == recs2[1]["chunk_vid"]

    hit_tbl, _, _ = store.search_bm25f("RTX6000Ada", top_k=5)
    assert store.get_record(int(hit_tbl[0]))["chunk_vid"] == recs2[0]["chunk_vid"]

    # 删除文档后零残留
    store.remove_doc("d_01")
    st = store.status()
    assert st["indexed_docs"] == 0
    assert st["indexed_chunks"] == 0
    assert store.self_check()["checks"]["no_orphan_deleted"] is True


def test_index_store_graceful_sparse_only_when_embedder_unavailable(tmp_path: Path):
    from reducio.retrieval.records import build_doc_records
    from reducio.retrieval.store import IndexStore

    class OfflineEmbedder:
        model_id = "offline"
        def is_ready(self) -> bool:
            return False
        def sanity_ok(self) -> bool:
            return False

    store = IndexStore(tmp_path / "index", embedder=OfflineEmbedder())
    doc = _make_sample_doc("d_off", "v_1")
    recs = build_doc_records(doc, [asdict(c) for c in Chunker(doc).run()], publish_state="needs_review")
    info = store.upsert_doc("d_off", "v_1", recs)
    assert info["chunks"] == 2
    assert info["semantic_ready"] is False
    # 即使没有向量模型，BM25F 依然立即可搜！
    hit_idx, _, _ = store.search_bm25f("Qwen2.5-32B 预训练", top_k=5)
    assert len(hit_idx) == 1


def test_real_onnx_models_load_and_pass_sanity_without_deadlock():
    """回归防线：验证真实 ONNX 模型（若本机已安装）惰性加载、RLock 重入与量化健全性自检不死锁且正常通过。"""
    from reducio.retrieval.models import BGEM3TriModalEmbedder, MiniLMCrossReranker

    emb = BGEM3TriModalEmbedder(auto_download=False)
    if emb.is_ready():
        assert emb.sanity_ok() is True
        qd, qsp = emb.encode_query("H800 主力训练池承载哪些任务")
        assert qd.shape == (1024,)
        assert 0.99 <= float(np.linalg.norm(qd)) <= 1.01
        assert len(qsp) > 0

    rr = MiniLMCrossReranker(auto_download=False)
    if rr.is_ready():
        sc = rr.score("H800 训练", ["H800 负责大模型训练", "今天食堂吃红烧肉"])
        assert sc.shape == (2,) and float(sc[0]) > float(sc[1])
