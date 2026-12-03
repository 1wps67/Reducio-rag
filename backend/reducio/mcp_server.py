"""Reducio-rag 本地标准 MCP Server（JSON-RPC 2.0 over stdio，零外部 SDK 依赖）。

设计特点：
  1. 严格遵循「单工具重装」设计，仅暴露唯一工具 `reducio_search`；
  2. 动态项目感知：`tools/list` 时实时读取当前知识库中的项目列表并注入 `project` 参数说明，支持按项目隔离检索或默认全库检索；
  3. 同机双模通信：优先连接本地已运行的 `http://127.0.0.1:8077` 共享常驻内存模型；未启动时自动在进程内直读本地 `KB_ROOT/index`；
  4. 同时兼容换行分隔 JSON-RPC 与 Content-Length 头部帧格式。
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any
import urllib.error
import urllib.request

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

SERVER_NAME = "reducio-rag"
SERVER_VERSION = "1.3.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

_BASE_REDUCIO_SEARCH_TOOL: dict[str, Any] = {
    "name": "reducio_search",
    "description": (
        "在本地 Reducio-rag 知识库中执行高精度混合检索，并自动拼回完整章节/表格上下文与原文引用。"
        "支持按项目（project）隔离检索范围，并支持单次传入 1~4 条双轨子查询（question 保留完整问句语义，keywords 提炼型号/列名/书面同义词）。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "description": "1~4 条语义独立的原子子查询。单事实查证传 1 条；多对象对比、汇总或多跳核验拆为 2~4 条一次并行检索。",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "脱离上下文可独立理解的完整自然语言问句（保留对象全称、否定词、范围限定与比较方向）。",
                        },
                        "keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 8,
                            "description": "3~6 个高区分度词面锚点：型号编号（如 H800-80G）、表格列名、核心术语及口语词对应的书面同义词。",
                        },
                    },
                    "required": ["question"],
                },
            },
            "project": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ],
                "description": "可选。指定检索的项目名称（或项目名称数组）以实现项目级完全隔离检索，避免不同项目同名关键词混淆；留空则默认检索全部项目。",
            },
            "doc_filter": {
                "type": "string",
                "description": "可选。按文档标题、文件名子串或格式扩展名（如 'GPU'、'上云'、'xlsx'）进一步缩小文件范围；不确定时留空。",
            },
            "mode": {
                "type": "string",
                "enum": ["cascade", "quality", "fast"],
                "default": "cascade",
                "description": "cascade（默认推荐：高共识毫秒级直出，疑难自动升级精排）；quality（强制深度列表精排）；fast（纯本地极速检索）。",
            },
            "budget_chars": {
                "type": "integer",
                "minimum": 1500,
                "maximum": 15000,
                "description": (
                    "可选。返回组装结果的最大总字符预算（上限 15000 字）。"
                    "通常无需填写：不传时服务端按子查询条数 1~4 条自适应分配 4500 / 6500 / 8500 / 10500 字，"
                    "避免过长上下文稀释注意力或触发宿主 10k-token 工具截断。"
                ),
            },
        },
        "required": ["queries"],
    },
}


def _api_base_url() -> str:
    explicit = os.environ.get("REDUCIO_API_URL")
    if explicit:
        return explicit.rstrip("/")
    port = os.environ.get("REDUCIO_PORT", "8077")
    return f"http://127.0.0.1:{port}"


def _fetch_live_projects() -> list[dict[str, Any]]:
    try:
        with urllib.request.urlopen(f"{_api_base_url()}/api/kb/projects", timeout=1.2) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        pass
    try:
        from reducio import registry
        return registry.list_projects()
    except Exception:  # noqa: BLE001
        return []


def _build_dynamic_tool_schema() -> dict[str, Any]:
    tool = deepcopy(_BASE_REDUCIO_SEARCH_TOOL)
    projs = _fetch_live_projects()
    if projs:
        proj_summary = "、".join(f"'{p['name']}'({p['doc_count']}篇)" for p in projs)
        default_env = os.environ.get("REDUCIO_DEFAULT_PROJECT", "").strip()
        env_note = f"（当前环境默认绑定项目：'{default_env}'）" if default_env else "（留空则默认检索全部项目）"
        tool["inputSchema"]["properties"]["project"]["description"] = (
            f"可选。按项目隔离检索与排序范围，当前可选项目：[{proj_summary}] {env_note}。"
        )
    return tool


def _execute_reducio_search(args: dict[str, Any]) -> dict[str, Any]:
    proj_arg = args.get("project")
    if proj_arg is None or proj_arg == "" or proj_arg == []:
        env_default = os.environ.get("REDUCIO_DEFAULT_PROJECT", "").strip()
        proj_arg = env_default if env_default else None

    raw_budget = args.get("budget_chars")
    budget_val = int(raw_budget) if raw_budget is not None else None
    payload: dict[str, Any] = {
        "queries": args.get("queries") or [],
        "project": proj_arg,
        "doc_filter": args.get("doc_filter"),
        "mode": args.get("mode", "cascade"),
    }
    if budget_val is not None:
        payload["budget_chars"] = budget_val
    url = f"{_api_base_url()}/api/kb/agent/search"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        pass

    from reducio import retrieval

    return retrieval.agent_search(
        queries=payload["queries"],
        project=payload["project"],
        doc_filter=payload["doc_filter"],
        mode=payload["mode"],
        budget_chars=budget_val,
    )


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if msg_id is None:
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        client_ver = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
        return ok({
            "protocolVersion": client_ver,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })

    if method == "ping":
        return ok({})

    if method == "tools/list":
        return ok({"tools": [_build_dynamic_tool_schema()]})

    if method == "tools/call":
        tname = params.get("name")
        if tname != "reducio_search":
            return err(-32602, f"未知工具：{tname!r}（仅提供 reducio_search）")
        try:
            res = _execute_reducio_search(params.get("arguments") or {})
            return ok({
                "content": [{"type": "text", "text": res["formatted_markdown"]}],
                "structuredContent": {
                    "epistemic_status": res["epistemic_status"],
                    "abstained": res["abstained"],
                    "active_projects": res.get("active_projects") or [],
                    "took_ms": res["took_ms"],
                    "evidences_count": len(res["evidences"]),
                },
                "isError": False,
            })
        except ValueError as ve:
            return ok({
                "content": [{"type": "text", "text": f"参数错误：{ve}"}],
                "isError": True,
            })
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            return ok({
                "content": [{"type": "text", "text": f"知识库检索执行异常：{type(exc).__name__}: {exc}"}],
                "isError": True,
            })

    return err(-32601, f"Method not found: {method}")


def serve_stdio():
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        line = stdin.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        use_content_length = False
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = stdin.read(length)
        else:
            raw_body = stripped

        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            continue

        resp = handle_rpc(msg)
        if resp is None:
            continue

        out_bytes = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        if use_content_length:
            stdout.write(f"Content-Length: {len(out_bytes)}\r\n\r\n".encode("ascii") + out_bytes)
        else:
            stdout.write(out_bytes + b"\n")
        stdout.flush()


if __name__ == "__main__":
    serve_stdio()
