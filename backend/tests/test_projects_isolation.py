"""多项目（M:N）细粒度分组、同名文件跨项目防覆盖、毫秒级改绑项目与项目级检索/排序统计完全隔离测试。"""
from __future__ import annotations

from dataclasses import asdict
import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from reducio.core.chunker import Chunker
from reducio.core.doctree import Builder, Document, Locator, SCHEMA_VERSION
from tests.test_retrieval_index import FakeTriModalEmbedder


def _make_budget_doc(doc_id: str, title: str, item_name: str, amount: str, noise_repeats: int = 1) -> Document:
    doc = Document(
        schema_version=SCHEMA_VERSION,
        doc_id=doc_id,
        version="v_1",
        title=title,
        file_name="项目预算表.docx",
        file_type="docx",
        content_hash=f"sha256:{doc_id}",
        layout_kind="paged",
    )
    b = Builder(doc)
    sec = b.new(
        "Section",
        None,
        "s1",
        text="一、年度服务器采购预算",
        spans=[Locator("page", page=1, block_index=0)],
        attrs={"level": 1, "heading_path": ["一、年度服务器采购预算"]},
    )
    b.new(
        "Paragraph",
        sec,
        "p1",
        text=f"{item_name}的核定采购总预算为 {amount}，包含三年原厂维保服务。",
        spans=[Locator("page", page=1, block_index=1)],
    )
    for k in range(noise_repeats):
        sec_n = b.new(
            "Section",
            None,
            f"sn_{k}",
            text=f"附注 {k + 1}",
            spans=[Locator("page", page=2, block_index=k)],
            attrs={"level": 1, "heading_path": [f"附注 {k + 1}"]},
        )
        # 在项目 B 中制造大量包含“专线改造”的高频块，验证是否会污染项目 A 中“专线改造”的 IDF！
        b.new(
            "Paragraph",
            sec_n,
            f"pn_{k}",
            text=("常规机房专线改造巡检记录正常，无新增费用。" * 10) + f" 批次编号 B{k}",
            spans=[Locator("page", page=2, block_index=k)],
        )
    return doc


@pytest.fixture()
def proj_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kb_dir = tmp_path / "kb"
    for sub in ("raw", "parsed", "preview", "vlm_cache", "config", "tmp", "index"):
        (kb_dir / sub).mkdir(parents=True, exist_ok=True)

    import reducio.llm as llm_mod
    import reducio.pipeline as pipe_mod
    import reducio.preview as prev_mod
    import reducio.registry as reg_mod
    import reducio.settings as settings_mod

    monkeypatch.setattr(settings_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(settings_mod, "INDEX_ROOT", kb_dir / "index")
    monkeypatch.setattr(reg_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(reg_mod, "DB", kb_dir / "registry.sqlite")
    monkeypatch.setattr(pipe_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(prev_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(llm_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(llm_mod, "CFG_FILE", kb_dir / "config" / "llm.json")
    monkeypatch.setattr(llm_mod, "PROMPT_FILE", kb_dir / "config" / "prompts.json")
    reg_mod.init()

    import reducio.retrieval as ret_mod

    emb = FakeTriModalEmbedder()
    ret_mod.configure_for_kb(kb_dir, embedder=emb, auto_sync=False)
    from reducio.main import app

    return TestClient(app), kb_dir, reg_mod, ret_mod, emb


def test_project_crud_mn_mounting_and_partition_ranking_isolation(proj_env):
    _, _, reg_mod, ret_mod, emb = proj_env
    from reducio.retrieval.records import build_doc_records

    # 1) 默认内置 default 项目，新建两个业务项目 + 一个共享规范文档
    projs0 = reg_mod.list_projects()
    assert any(p["project_id"] == "default" for p in projs0)

    pa = reg_mod.create_project("星辰云算力升级", "GPU集群扩容")
    pb = reg_mod.create_project("电商云迁移", "跨可用区搬迁")
    with pytest.raises(ValueError, match="已存在"):
        reg_mod.create_project("星辰云算力升级")

    # 2) 分别向两个项目写入同名文档《项目预算表.docx》+ 一份同时挂载到两个项目的共享文档（M:N！）
    doc_a = _make_budget_doc("d_pa_budget", "算力项目预算表", "核心专线改造与H800采购", "3800万元", noise_repeats=0)
    doc_b = _make_budget_doc("d_pb_budget", "电商项目预算表", "边缘节点采购", "920万元", noise_repeats=18)
    doc_shared = Document(
        schema_version=SCHEMA_VERSION, doc_id="d_shared_spec", version="v_1",
        title="集团通用机房安全红线", file_name="safety_spec.docx", file_type="docx",
        content_hash="sha256:shared", layout_kind="paged",
    )
    bs = Builder(doc_shared)
    s_sh = bs.new("Section", None, "s1", text="一、机房供电安全红线", spans=[Locator("page", page=1, block_index=0)], attrs={"level": 1, "heading_path": ["一、机房供电安全红线"]})
    bs.new("Paragraph", s_sh, "p1", text="所有核心生产机柜必须满足双路市电冗余要求，严禁单路裸跑。", spans=[Locator("page", page=1, block_index=1)])

    store = ret_mod.get_store()
    store.upsert_doc(
        "d_pa_budget", "v_1",
        build_doc_records(doc_a, [asdict(c) for c in Chunker(doc_a).run()]),
        project_ids=[pa["project_id"]],
    )
    store.upsert_doc(
        "d_pb_budget", "v_1",
        build_doc_records(doc_b, [asdict(c) for c in Chunker(doc_b).run()]),
        project_ids=[pb["project_id"]],
    )
    store.upsert_doc(
        "d_shared_spec", "v_1",
        build_doc_records(doc_shared, [asdict(c) for c in Chunker(doc_shared).run()]),
        project_ids=[pa["project_id"], pb["project_id"]],
    )

    # 3) 验证完全隔离与 BM25F IDF 统计隔离：
    # 在项目 B 中“专线改造”出现了 18 次（低 IDF），但在项目 A 的独立分区快照中“专线改造”只出现 1 次（高 IDF）！
    snap_a = store.snapshot_for_projects([pa["project_id"]])
    snap_b = store.snapshot_for_projects([pb["project_id"]])
    assert {r["doc_id"] for r in snap_a.records} == {"d_pa_budget", "d_shared_spec"}
    assert {r["doc_id"] for r in snap_b.records} == {"d_pb_budget", "d_shared_spec"}
    assert snap_a.bm25_idf["专线"] > snap_b.bm25_idf["专线"]

    # 4) 按项目 A 检索“预算表 采购总预算”，绝不可能召回项目 B 的 920万元，同时能查到共享规范文档！
    res_a = ret_mod.search(query="预算表 采购总预算", mode="fast", project_ids=[pa["project_id"]])
    assert all(r["doc_id"] != "d_pb_budget" for r in res_a["results"])
    assert "3800万元" in res_a["results"][0]["body"]

    res_shared_in_b = ret_mod.search(query="双路市电冗余要求", mode="fast", project_ids=[pb["project_id"]])
    assert res_shared_in_b["results"][0]["doc_id"] == "d_shared_spec"

    # 5) 未指定项目时，默认检索全部项目（全部文件 chunks）
    res_all = ret_mod.search(query="采购总预算", mode="fast", top_k=10)
    hit_docs = {r["doc_id"] for r in res_all["results"]}
    assert {"d_pa_budget", "d_pb_budget"}.issubset(hit_docs)

    # 6) 上传后修改文件所属项目（把 d_pa_budget 改绑到 pb）：零向量重编码（encode_calls 不增加）且立即在 pb 生效、从 pa 消失！
    calls_before = emb.encode_calls
    store.update_doc_projects("d_pa_budget", [pb["project_id"]])
    assert emb.encode_calls == calls_before
    assert "d_pa_budget" not in {r["doc_id"] for r in store.snapshot_for_projects([pa["project_id"]]).records}
    assert "d_pa_budget" in {r["doc_id"] for r in store.snapshot_for_projects([pb["project_id"]]).records}


def test_same_filename_upload_across_different_projects_never_overwrites_and_mcp_project_scope(proj_env, monkeypatch):
    client, kb_dir, _, _, _ = proj_env
    import reducio.mcp_server as mcp_mod

    # 1) 通过 API 创建两个项目
    p1 = client.post("/api/kb/projects", json={"name": "直播赛事项目", "description": "S16保障"}).json()
    p2 = client.post("/api/kb/projects", json={"name": "海外CDN项目", "description": "东南亚节点"}).json()

    # 2) 两个项目分别上传完全同名但内容不同的《报价清单.csv》→ 绝不可互相覆盖！
    csv_1 = "条目,预算金额\n国内赛事专线,520万\n".encode("utf-8")
    csv_2 = "条目,预算金额\n新加坡边缘带宽,190万\n".encode("utf-8")

    up1 = client.post(
        "/api/kb/upload",
        data={"project_ids": p1["project_id"]},
        files=[("files", ("报价清单.csv", io.BytesIO(csv_1), "text/csv"))],
    ).json()
    up2 = client.post(
        "/api/kb/upload",
        data={"project_ids": p2["project_id"]},
        files=[("files", ("报价清单.csv", io.BytesIO(csv_2), "text/csv"))],
    ).json()

    d1_id, d2_id = up1[0]["doc_id"], up2[0]["doc_id"]
    assert d1_id != d2_id, "不同项目的同名不同内容文件必须生成独立 doc_id，严禁互相覆盖！"

    # 等待两个异步入库完成
    deadline = time.time() + 8.0
    while time.time() < deadline:
        docs_now = client.get("/api/kb/docs").json()
        if len(docs_now) >= 2 and all(not d["running"] and d["status"] in ("done", "warn") for d in docs_now):
            break
        time.sleep(0.05)

    # 3) 按项目 1 检索“报价清单 预算金额”只返回 520万；按项目 2 检索只返回 190万
    s1 = client.post("/api/kb/search", json={"query": "报价清单 预算金额", "mode": "fast", "project_ids": [p1["project_id"]]}).json()
    assert len(s1["results"]) == 1 and "520万" in s1["results"][0]["body"]

    s2 = client.post("/api/kb/search", json={"query": "报价清单 预算金额", "mode": "fast", "project_ids": [p2["project_id"]]}).json()
    assert len(s2["results"]) == 1 and "190万" in s2["results"][0]["body"]

    # 4) 上传后通过 PATCH 修改 d1 同时挂载到 p1 + p2（M:N 多项目归属）
    r_patch = client.patch(f"/api/kb/docs/{d1_id}/projects", json={"project_ids": [p1["project_id"], p2["project_id"]]})
    assert r_patch.status_code == 200
    assert set(r_patch.json()["project_ids"]) == {p1["project_id"], p2["project_id"]}

    s2_after = client.post("/api/kb/search", json={"query": "国内赛事专线 520万", "mode": "fast", "project_ids": [p2["project_id"]]}).json()
    assert any(r["doc_id"] == d1_id for r in s2_after["results"])

    # 校验 /api/kb/index/status 直接透传内存已预编译的按项目 O(1) 索引统计（无需额外重算）
    idx_st = client.get("/api/kb/index/status").json()
    p1_stat = idx_st["project_stats"][p1["project_id"]]
    p2_stat = idx_st["project_stats"][p2["project_id"]]
    assert p1_stat["indexed_docs"] == 1 and p1_stat["indexed_chunks"] >= 1 and p1_stat["semantic_complete"] is True
    assert p2_stat["indexed_docs"] == 2 and p2_stat["indexed_chunks"] >= 2 and p2_stat["semantic_complete"] is True

    # 5) 验证 MCP tools/list 动态注入当前项目名称，且 tools/call 支持按项目名精确/简称隔离检索
    monkeypatch.setenv("REDUCIO_API_URL", "http://127.0.0.1:59999")
    tlist = mcp_mod.handle_rpc({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
    proj_desc = tlist["result"]["tools"][0]["inputSchema"]["properties"]["project"]["description"]
    assert "直播赛事项目" in proj_desc and "海外CDN项目" in proj_desc

    # 指定“直播赛事”只命中 d1，不命中 d2（新加坡 190万）
    mcp_res1 = mcp_mod.handle_rpc({
        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
        "params": {
            "name": "reducio_search",
            "arguments": {
                "queries": [{"question": "报价清单里的预算金额是多少？", "keywords": ["报价清单", "预算金额"]}],
                "project": "直播赛事",
                "mode": "fast",
            },
        },
    })
    txt1 = mcp_res1["result"]["content"][0]["text"]
    assert "520万" in txt1 and "190万" not in txt1

    # 传入不存在的项目名时，绝不静默回退全库串味，而是明确提示有效项目清单
    mcp_bad_proj = mcp_mod.handle_rpc({
        "jsonrpc": "2.0", "id": 12, "method": "tools/call",
        "params": {
            "name": "reducio_search",
            "arguments": {
                "queries": [{"question": "预算金额多少？"}],
                "project": "完全不存在的项目ABC",
                "mode": "fast",
            },
        },
    })
    bad_txt = mcp_bad_proj["result"]["content"][0]["text"]
    assert "未找到匹配的项目" in bad_txt and "直播赛事项目" in bad_txt
