"""流水线自动触发索引构建（上传 → 切分 → 索引 → 检索 → 删除联动）与 FastAPI 接口集成测试。"""
from __future__ import annotations

import io
import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from tests.test_retrieval_index import FakeTriModalEmbedder


@pytest.fixture()
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """为每个测试创建完全隔离的本地 KB_ROOT 与测试用内存编码器，不污染真实 app/kb。"""
    kb_dir = tmp_path / "kb"
    idx_dir = kb_dir / "index"
    for sub in ("raw", "parsed", "preview", "vlm_cache", "config", "tmp", "index"):
        (kb_dir / sub).mkdir(parents=True, exist_ok=True)

    import reducio.llm as llm_mod
    import reducio.pipeline as pipe_mod
    import reducio.preview as prev_mod
    import reducio.registry as reg_mod
    import reducio.settings as settings_mod

    monkeypatch.setattr(settings_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(settings_mod, "INDEX_ROOT", idx_dir)
    monkeypatch.setattr(reg_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(reg_mod, "DB", kb_dir / "registry.sqlite")
    monkeypatch.setattr(pipe_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(prev_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(llm_mod, "KB_ROOT", kb_dir)
    monkeypatch.setattr(llm_mod, "CFG_FILE", kb_dir / "config" / "llm.json")
    monkeypatch.setattr(llm_mod, "PROMPT_FILE", kb_dir / "config" / "prompts.json")
    reg_mod.init()

    import reducio.retrieval as ret_mod

    ret_mod.configure_for_kb(kb_dir, embedder=FakeTriModalEmbedder(), auto_sync=False)

    from reducio.main import app

    return TestClient(app), kb_dir, ret_mod


def test_registry_includes_index_stage():
    from reducio.registry import STAGES, STAGE_LABEL

    assert STAGES[-2:] == ["chunk", "index"]
    assert STAGE_LABEL["index"] == "构建索引"


def test_upload_auto_triggers_chunk_and_index_then_search_and_delete(isolated_app):
    client, _, _ = isolated_app

    csv_content = (
        "池名称,显卡型号,集群规模,核心用途\n"
        "广州训练一池,H800-80G,128卡,Qwen大模型全量微调\n"
        "深圳推理二池,L20-48G,64卡,赛事弹幕超低延迟过滤\n"
        "番禺压测池,RTX6000Ada-16G,16卡,音视频转码基准测试\n"
    ).encode("utf-8")

    # 1) 上传文件 → 自动异步触发 parse -> doctree -> gate -> chunk -> index
    r_up = client.post("/api/kb/upload", files=[("files", ("gpu_clusters.csv", io.BytesIO(csv_content), "text/csv"))])
    assert r_up.status_code == 200
    up_list = r_up.json()
    assert len(up_list) == 1 and not up_list[0].get("error")
    doc_id = up_list[0]["doc_id"]

    # 等待后台线程池处理完成（CSV 无需外部进程，通常 < 0.3s）
    deadline = time.time() + 8.0
    doc_info = None
    while time.time() < deadline:
        doc_info = client.get(f"/api/kb/docs/{doc_id}").json()
        if not doc_info["running"] and doc_info["status"] in ("done", "warn", "failed"):
            break
        time.sleep(0.05)

    assert doc_info is not None
    assert doc_info["status"] in ("done", "warn"), f"处理失败：{doc_info}"
    assert doc_info["stages"]["chunk"]["state"] == "done"
    assert doc_info["stages"]["index"]["state"] == "done"

    # 2) 检查全局索引状态接口
    st = client.get("/api/kb/index/status").json()
    assert st["indexed_docs"] == 1
    assert st["indexed_chunks"] >= 1
    assert st["semantic_chunks"] == st["indexed_chunks"]

    # 3) 调用检索接口，验证命中行号定位与结果字段完整性
    r_s = client.post("/api/kb/search", json={"query": "RTX6000Ada-16G 音视频转码基准测试", "mode": "fast", "top_k": 5})
    assert r_s.status_code == 200
    s_data = r_s.json()
    assert s_data["abstained"] is False
    assert len(s_data["results"]) >= 1
    hit0 = s_data["results"][0]
    assert hit0["doc_id"] == doc_id
    assert 3 in hit0["matched_rows"]
    assert hit0["table_store_ref"].startswith("sqlite://kb/t_")

    # 4) 校验非法请求参数返回 400 / 422
    assert client.post("/api/kb/search", json={"query": "   "}).status_code in (400, 422)
    assert client.post("/api/kb/search", json={"query": "H800", "mode": "bad"}).status_code == 422

    # 5) 触发同步全量重建并验证 8 项自检全绿
    r_rb = client.post("/api/kb/index/rebuild", json={"sync": True})
    assert r_rb.status_code == 200
    assert r_rb.json()["report"]["ok"] is True

    # 6) 删除文档 → 索引同步清理，检索不再返回已删内容
    r_del = client.delete(f"/api/kb/docs/{doc_id}")
    assert r_del.status_code == 200
    assert client.get("/api/kb/index/status").json()["indexed_chunks"] == 0
    assert client.post("/api/kb/search", json={"query": "RTX6000Ada-16G", "mode": "fast"}).json()["results"] == []


def test_index_failure_isolated_does_not_fail_chunk_publication(isolated_app, monkeypatch: pytest.MonkeyPatch):
    """设计原则：索引是派生数据，即使索引阶段抛异常，文档切分产物照常可用（status='warn' 而非 'failed'）。"""
    client, _, ret_mod = isolated_app

    def boom(_doc_id: str):
        raise RuntimeError("模拟磁盘写入索引异常")

    monkeypatch.setattr(ret_mod, "index_doc", boom)

    csv_bytes = "项目,金额\n算力扩容,1200万\n".encode("utf-8")
    r_up = client.post("/api/kb/upload", files=[("files", ("budget.csv", io.BytesIO(csv_bytes), "text/csv"))])
    doc_id = r_up.json()[0]["doc_id"]

    deadline = time.time() + 8.0
    doc_info = None
    while time.time() < deadline:
        doc_info = client.get(f"/api/kb/docs/{doc_id}").json()
        if not doc_info["running"] and doc_info["status"] in ("done", "warn", "failed"):
            break
        time.sleep(0.05)

    assert doc_info is not None
    assert doc_info["stages"]["chunk"]["state"] == "done"
    assert doc_info["stages"]["index"]["state"] == "failed"
    assert doc_info["status"] == "warn"
    # 看板依然可以正常打开查看切分结果
    assert client.get(f"/api/kb/docs/{doc_id}/board").status_code == 200
