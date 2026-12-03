"""Markdown (.md / .markdown) 解析、YAML Frontmatter、双形态表格、代码块/公式、完整度门禁与端到端检索看板测试。"""
from __future__ import annotations

import base64
import io
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from tests.test_retrieval_index import FakeTriModalEmbedder

# 1x1 透明 PNG 用于测试内嵌 data:image 解析
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

SAMPLE_MD = f"""---
title: 星辰云实时推荐特征引擎白皮书
author: 推荐架构组
tags:
  - 实时特征
  - Flink
---

# 一、系统定位与核心指标

本系统面向高并发赛事直播场景，提供毫秒级在线特征拼接能力，核心保障指标包括**特征零穿越**与[端到端SLA看板](https://internal.example.com/sla)，底层通信协议固定采用 `gRPC-FlatBuffers`。

## 1.1 各集群容量规格（GFM 表格）

| 集群代号 | 峰值 QPS | P99 延迟 | 存储引擎 |
| :--- | ---: | ---: | :--- |
| GZ-Online-01 | 450,000 | 3.2ms | RocksDB-NVMe |
| SZ-Disaster-02 | 280,000 | 4.5ms | AeroSpike-SSD |

## 1.2 跨阶段备份策略（内嵌 HTML 合并单元格表格）

<table>
  <thead>
    <tr><th>阶段</th><th>主可用区</th><th>容灾切换RTO</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="2">总决赛保障期</td><td>广州南沙AZ1</td><td>小于 8 秒</td></tr>
    <tr><td>深圳光明AZ2</td><td>小于 12 秒</td></tr>
  </tbody>
</table>

# 二、特征打分公式与代码示例

核心时间衰减权重公式如下：

$$
w(t) = \\exp(-\\lambda \\cdot \\Delta t)
$$

在线拉取特征的客户端调用示例：

```python
def fetch_online_features(uid: int) -> dict:
    return client.get(uid, timeout_ms=5)
```

![特征流向简图](./missing_local_diagram.png)

![内嵌监控小图](data:image/png;base64,{TINY_PNG_B64})
"""


@pytest.fixture()
def md_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    reg_mod.init(force=True)

    import reducio.retrieval as ret_mod

    ret_mod.configure_for_kb(kb_dir, embedder=FakeTriModalEmbedder(), auto_sync=False)
    from reducio.main import app

    return TestClient(app), kb_dir


def test_supported_includes_md_and_markdown():
    from reducio.settings import SUPPORTED

    assert SUPPORTED.get("md") == "flow"
    assert SUPPORTED.get("markdown") == "flow"


def test_markdown_upload_frontmatter_tables_gate_board_and_search(md_app):
    client, kb_dir = md_app

    r_up = client.post(
        "/api/kb/upload",
        files=[("files", ("rec_engine_spec.md", io.BytesIO(SAMPLE_MD.encode("utf-8")), "text/markdown"))],
    )
    assert r_up.status_code == 200
    up_item = r_up.json()[0]
    assert not up_item.get("error"), f"上传报错：{up_item}"
    doc_id = up_item["doc_id"]

    # 等待流水线自动完成 parse -> doctree -> gate -> chunk -> index
    deadline = time.time() + 8.0
    doc_info = None
    while time.time() < deadline:
        doc_info = client.get(f"/api/kb/docs/{doc_id}").json()
        if not doc_info["running"] and doc_info["status"] in ("done", "warn", "failed"):
            break
        time.sleep(0.05)

    assert doc_info is not None
    assert doc_info["status"] in ("done", "warn"), f"Markdown 入库失败：{doc_info}"
    assert doc_info["stages"]["chunk"]["state"] == "done"
    assert doc_info["stages"]["index"]["state"] == "done"
    # 1) Frontmatter 中的 title 被提取为文档正式标题，且不产生伪造二级章节
    assert doc_info["summary"]["title"] == "星辰云实时推荐特征引擎白皮书"
    assert doc_info["summary"]["uncovered"] == 0
    assert (doc_info["summary"]["coverage"] or 0) >= 0.95
    assert doc_info["summary"]["publish_state"] == "passed"

    # 2) 五栏对照看板检查：preview='markdown'、附带原文与行号区间 line_range，且零节点遗漏
    bd = client.get(f"/api/kb/docs/{doc_id}/board").json()
    assert bd["preview"] == "markdown"
    assert "星辰云实时推荐特征引擎白皮书" in bd["raw_text"]
    assert any(b.get("line_range") for b in bd["blocks"])
    assert bd["lineage"]["gaps"]["nodes_without_chunk"] == []
    # 验证 Frontmatter 没有变成 Section 节点
    top_titles = [n["text"] for n in bd["tree"]["body"] if n["type"] == "Section"]
    assert all("author" not in t and "tags" not in t for t in top_titles)

    # 3) 检索验证：GFM 表格行级定位、HTML rowspan 合并表格检索、加粗词 salient 命中及代码块检索
    s_gfm = client.post("/api/kb/search", json={"query": "SZ-Disaster-02 AeroSpike-SSD P99延迟", "mode": "fast"}).json()
    assert len(s_gfm["results"]) >= 1
    assert 2 in s_gfm["results"][0]["matched_rows"]

    s_html_tbl = client.post("/api/kb/search", json={"query": "深圳光明AZ2 容灾切换RTO", "mode": "fast"}).json()
    assert len(s_html_tbl["results"]) >= 1
    assert "总决赛保障期" in s_html_tbl["results"][0]["body"]

    s_code = client.post("/api/kb/agent/search", json={
        "queries": [{"question": "在线拉取特征的客户端函数超时参数是多少？", "keywords": ["fetch_online_features", "timeout_ms"]}],
        "mode": "fast",
    }).json()
    assert "timeout_ms=5" in s_code["formatted_markdown"]
    assert "原生结构解析（精确）" in s_code["formatted_markdown"]


def test_markdown_scan_dir_resolves_local_relative_image_and_blocks_traversal(md_app, tmp_path: Path):
    client, _ = md_app
    docs_folder = tmp_path / "local_md_repo"
    (docs_folder / ".assets").mkdir(parents=True)
    img_bytes = base64.b64decode(TINY_PNG_B64)
    (docs_folder / ".assets" / "arch.png").write_bytes(img_bytes)
    secret_outside = tmp_path / "secret.png"
    secret_outside.write_bytes(img_bytes)

    md_file = docs_folder / "guide.md"
    md_file.write_text(
        "# 部署架构说明\n\n正常本地图：\n\n![部署拓扑](./.assets/arch.png)\n\n越界路径图：\n\n![越界图](../secret.png)\n",
        encoding="utf-8",
    )

    r_scan = client.post("/api/kb/scan", json={"directory": str(docs_folder)})
    assert r_scan.status_code == 200
    md_entry = next(x for x in r_scan.json() if x["file"] == "guide.md")
    doc_id = md_entry["doc_id"]

    deadline = time.time() + 8.0
    while time.time() < deadline:
        d = client.get(f"/api/kb/docs/{doc_id}").json()
        if not d["running"] and d["status"] in ("done", "warn", "failed"):
            break
        time.sleep(0.05)

    bd = client.get(f"/api/kb/docs/{doc_id}/board").json()
    assets = bd["tree"].get("assets") or {}
    # 正常子目录图片已安全拷入解析资产库，而 ../secret.png 越界引用被严格拦截（绝不拷入）
    assert len(assets) == 1
