"""Agent 专用重装检索（双轨多子查询 + 跨片整节/整表自动还原 + LOW_WITH_CLUES 保留线索警告）与 MCP Server 协议测试。"""
from __future__ import annotations

from dataclasses import asdict
import io
import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from reducio.core.chunker import Chunker
from reducio.core.doctree import Builder, Document, Locator, SCHEMA_VERSION
from reducio.retrieval.records import build_doc_records
from reducio.retrieval.store import IndexStore
from tests.test_retrieval_index import FakeTriModalEmbedder, _make_sample_doc
from tests.test_retrieval_search import _make_split_and_vlm_doc


def _build_two_doc_store(tmp_path: Path) -> tuple[IndexStore, Path]:
    kb_dir = tmp_path / "kb"
    for sub in ("raw", "parsed", "preview", "index", "config"):
        (kb_dir / sub).mkdir(parents=True, exist_ok=True)

    store = IndexStore(kb_dir / "index", embedder=FakeTriModalEmbedder())

    # 文档 1：公开 GPU 方案（去 ACL 以便默认 local 用户访问）
    d1 = _make_sample_doc("d_gpu01", "v_01")
    d1.acl = {}
    r1 = build_doc_records(d1, [asdict(c) for c in Chunker(d1).run()])
    store.upsert_doc("d_gpu01", "v_01", r1)

    # 文档 2：含超长切分章节（part=[1,2], [2,2]）+ VLM 扫描估读表（模拟原图落盘）
    d2 = _make_split_and_vlm_doc("d_idc02")
    img_dir = kb_dir / "parsed" / "d_idc02" / "v_1" / "mineru" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    scan_img = img_dir / "scan_table.jpg"
    scan_img.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")

    r2 = build_doc_records(d2, [asdict(c) for c in Chunker(d2).run()])
    store.upsert_doc("d_idc02", "v_1", r2)
    return store, kb_dir


def test_agent_search_dual_track_batch_round_robin_and_unsplit_restoration(tmp_path: Path):
    from reducio.retrieval.agent_search import AgentSearchRunner

    store, kb_dir = _build_two_doc_store(tmp_path)
    runner = AgentSearchRunner(store, kb_root=kb_dir)

    # 1) 单次调用传入 2 条独立双轨子查询（跨两份文档）：验证轮转配额防垄断 + 超长切分章节自动拼回整节！
    out = runner.run(
        queries=[
            {
                "question": "帮我查一下那份方案里评测沙箱池用的是什么显卡型号？",
                "keywords": ["RTX6000Ada-16G", "评测沙箱池", "显卡型号"],
            },
            {
                "question": "专线主备自动切换的触发条件是什么？",
                "keywords": ["专线", "自动切换", "丢包率", "RTT"],
            },
        ],
        mode="fast",
        budget_chars=8000,
    )

    assert out["epistemic_status"] in ("HIGH", "MEDIUM", "CONFLICT")
    assert out["abstained"] is False
    assert len(out["subquery_stats"]) == 2
    # 两个子查询的证据都必须进入返回文本（轮转配额保证不被单一高分查询垄断）
    ctx = out["formatted_markdown"]
    assert "RTX6000Ada-16G" in ctx
    assert "自动切换触发条件" in ctx
    # 超长切分章节（part 1/2 命中“自动切换触发条件”）必须自动沿 next_vid 把 part 2/2 的“凌晨03:00至05:00 / GTID同步零延迟”一并还原！
    assert "GTID同步零延迟" in ctx


def test_agent_search_vlm_local_image_path_and_fuzzy_doc_filter(tmp_path: Path):
    from reducio.retrieval.agent_search import AgentSearchRunner

    store, kb_dir = _build_two_doc_store(tmp_path)
    runner = AgentSearchRunner(store, kb_root=kb_dir)

    # 1) 命中 VLM 估读扫描表时，自动解析并透传本地真实原图绝对路径
    out_vlm = runner.run(
        queries=[{"question": "华南番禺节点8KW机柜月租单价是多少？", "keywords": ["华南番禺节点", "8KW机柜月租"]}],
        doc_filter="容灾规范",
        mode="fast",
    )
    assert all(ev["doc_id"] == "d_idc02" for ev in out_vlm["evidences"])
    ev0 = out_vlm["evidences"][0]
    assert ev0["source_fidelity"] == "vlm_estimated"
    assert ev0["original_image_path"].endswith("images/scan_table.jpg")
    assert Path(ev0["original_image_path"]).is_file()
    assert "视觉模型估读" in out_vlm["formatted_markdown"]
    assert ev0["original_image_path"] in out_vlm["formatted_markdown"]

    # 2) 若 doc_filter 完全无匹配文档，自动回退全库并附带库内文档提示（不报错、不漏答案）
    out_fb = runner.run(
        queries=[{"question": "RTX6000Ada-16G 承载什么任务？", "keywords": ["RTX6000Ada-16G"]}],
        doc_filter="不存在的文档名XYZ",
        mode="fast",
    )
    assert out_fb["filter_fallback"] is True
    assert "RTX6000Ada-16G" in out_fb["formatted_markdown"]


def test_agent_search_low_confidence_keeps_top3_clues_with_strong_warning(tmp_path: Path):
    from reducio.retrieval.agent_search import AgentSearchRunner

    store, kb_dir = _build_two_doc_store(tmp_path)

    def zero_llm_reranker(_q: str, cands: list[dict]) -> dict[str, float]:
        return {c["chunk_vid"]: 0.0 for c in cands}

    runner = AgentSearchRunner(store, kb_root=kb_dir, llm_reranker=zero_llm_reranker)
    out = runner.run(
        queries=[{"question": "2030年南极海底数据中心核反应堆冷却水预算多少？", "keywords": ["星辰云", "预算"]}],
        mode="quality",
    )
    assert out["abstained"] is True
    assert out["epistemic_status"] == "LOW_WITH_CLUES"
    # 严格落实 soft_with_warning：保留最多 3 条相近片段线索 + 强警告头 + 库内文档目录清单
    assert 1 <= len(out["evidences"]) <= 3
    assert "LOW_WITH_CLUES" in out["formatted_markdown"]
    assert "GPU 算力升级与资源池整合方案" in out["formatted_markdown"]
    assert "2025 星辰云 IDC 上云容灾规范" in out["formatted_markdown"]


def test_mcp_server_protocol_single_tool_and_dual_transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """验证标准 MCP JSON-RPC 2.0 握手、唯一工具 reducio_search 暴露，以及 8077 优先代理 / 离线进程内直连双模切换。"""
    import reducio.mcp_server as mcp_mod
    import reducio.retrieval as ret_mod
    import reducio.settings as settings_mod

    store, kb_dir = _build_two_doc_store(tmp_path)
    monkeypatch.setattr(settings_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(ret_mod.service, "_bound_kb", kb_dir)
    monkeypatch.setattr(ret_mod.service, "_store", store)

    # 1) initialize 握手
    init_resp = mcp_mod.handle_rpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}},
    })
    assert init_resp["result"]["serverInfo"]["name"] == "reducio-rag"

    # 2) tools/list 严格只暴露唯一重装工具 reducio_search
    tools_resp = mcp_mod.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = tools_resp["result"]["tools"]
    assert len(tools) == 1
    assert tools[0]["name"] == "reducio_search"
    assert "queries" in tools[0]["inputSchema"]["properties"]

    # 3) 当本地 8077 未启动（指向一个不存在的空闲端口）时，自动回退进程内直连索引并返回正确结果
    monkeypatch.setenv("REDUCIO_API_URL", "http://127.0.0.1:59999")
    call_resp = mcp_mod.handle_rpc({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "reducio_search",
            "arguments": {
                "queries": [{"question": "RTX6000Ada-16G 显卡用于哪个池？", "keywords": ["RTX6000Ada-16G", "评测沙箱池"]}],
                "mode": "fast",
            },
        },
    })
    assert call_resp["result"]["isError"] is False
    text_out = call_resp["result"]["content"][0]["text"]
    assert "RTX6000Ada-16G" in text_out
    assert "评测沙箱池" in text_out


def test_http_agent_search_endpoint_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import reducio.retrieval as ret_mod
    import reducio.settings as settings_mod
    from reducio.main import app

    store, kb_dir = _build_two_doc_store(tmp_path)
    monkeypatch.setattr(settings_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(ret_mod.service, "_bound_kb", kb_dir)
    monkeypatch.setattr(ret_mod.service, "_store", store)
    monkeypatch.setattr(ret_mod.service, "_agent_runner", None)

    client = TestClient(app)
    r = client.post(
        "/api/kb/agent/search",
        json={
            "queries": [
                {"question": "RTX6000Ada-16G 显卡用于哪个池？", "keywords": ["RTX6000Ada-16G", "评测沙箱池"]},
                {"question": "华南番禺节点8KW机柜月租是多少？", "keywords": ["华南番禺节点", "8KW机柜月租"]},
            ],
            "mode": "fast",
            "budget_chars": 6000,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert len(body["subquery_stats"]) == 2
    assert "RTX6000Ada-16G" in body["formatted_markdown"]
    assert "华南番禺节点" in body["formatted_markdown"]

    # 空 queries 数组返回 422
    assert client.post("/api/kb/agent/search", json={"queries": []}).status_code == 422
    # 空 question 返回 400
    assert client.post("/api/kb/agent/search", json={"queries": [{"question": "   "}]}).status_code == 400


def test_agent_search_adaptive_budget_rank_decay_and_strict_15k_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """验证论文复盘后的预算策略：
    1) 未传 budget_chars 时按子查询条数 M 自适应计算默认预算：4500 + 2000*(M-1)；
    2) 总输出 formatted_markdown 长度严格不超过 effective_budget，且 API 最大上限收紧至 15000 字；
    3) 单子查询第 3 名及以后的后排候选自动降级为精简 Smart Excerpt（防困难负例膨胀）。
    """
    from reducio.retrieval.agent_search import AgentSearchRunner
    import reducio.retrieval as ret_mod
    import reducio.settings as settings_mod
    from reducio.main import app

    store, kb_dir = _build_two_doc_store(tmp_path)
    # 补充 4 份长段落文档以产生 ≥4 个候选命中
    for idx in range(4):
        extra_d = Document(
            schema_version=SCHEMA_VERSION,
            doc_id=f"d_extra_{idx}",
            version="v_1",
            title=f"扩展算力附录_{idx}",
            file_name=f"extra_{idx}.docx",
            file_type="docx",
            content_hash=f"sha256:ex{idx}",
            layout_kind="paged",
        )
        b = Builder(extra_d)
        sc = b.new("Section", None, "s1", text=f"附录节 {idx}", spans=[Locator("page", page=1, block_index=0)], attrs={"level": 1, "heading_path": [f"附录节 {idx}"]})
        b.new("Paragraph", sc, "p1", text=("RTX6000Ada-16G 评测沙箱池压测说明与补充背景材料。" * 45) + f" 编号E{idx}", spans=[Locator("page", page=1, block_index=1)])
        store.upsert_doc(f"d_extra_{idx}", "v_1", build_doc_records(extra_d, [asdict(c) for c in Chunker(extra_d).run()]))

    runner = AgentSearchRunner(store, kb_root=kb_dir)

    # 1) 1 条子查询未显式传 budget_chars -> effective_budget == 4500，且总输出严格 <= 4500
    r1 = runner.run(queries=[{"question": "RTX6000Ada-16G 评测沙箱池的压测说明", "keywords": ["RTX6000Ada-16G", "评测沙箱池"]}], mode="fast")
    assert r1["effective_budget"] == 4500
    assert len(r1["formatted_markdown"]) <= 4500
    # 第 3 条及以后证据自动降级为精简摘录（tail_rank_smart_excerpt）
    if len(r1["evidences"]) >= 3:
        assert r1["evidences"][2]["restoration_mode"] == "tail_rank_smart_excerpt"
        assert len(r1["evidences"][2]["content"]) <= 450

    # 2) 3 条子查询未显式传 budget_chars -> effective_budget == 8500
    r3 = runner.run(
        queries=[
            {"question": "RTX6000Ada-16G 用途？", "keywords": ["RTX6000Ada-16G"]},
            {"question": "专线切换条件？", "keywords": ["专线"]},
            {"question": "华南番禺机柜报价？", "keywords": ["番禺"]},
        ],
        mode="fast",
    )
    assert r3["effective_budget"] == 8500
    assert len(r3["formatted_markdown"]) <= 8500

    # 3) HTTP 接口拒绝超过 15000 字的预算请求（422）
    monkeypatch.setattr(settings_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(ret_mod.service, "_bound_kb", kb_dir)
    monkeypatch.setattr(ret_mod.service, "_store", store)
    monkeypatch.setattr(ret_mod.service, "_agent_runner", None)
    client = TestClient(app)
    assert client.post(
        "/api/kb/agent/search",
        json={"queries": [{"question": "RTX6000Ada"}], "budget_chars": 20000},
    ).status_code == 422
