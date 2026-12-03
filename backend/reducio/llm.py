"""LLM 配置与 Prompt 管理（只保留 deepseek-flash）。

存储（本地 JSON，便于手工查看与备份）：
  KB_ROOT/config/llm.json            连接与调用参数（API key 只存这里，读取接口返回掩码）
  KB_ROOT/config/prompts.json        Prompt 版本库：{active: {name: version}, items: [{name, version, system, user_template, note, created_at}]}
"""
from __future__ import annotations

import base64
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .settings import KB_ROOT

CFG_FILE = KB_ROOT / "config" / "llm.json"
PROMPT_FILE = KB_ROOT / "config" / "prompts.json"
_lock = threading.Lock()

DEFAULT_CONFIG = {
    "provider": "deepseek",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash",
    "api_key": "",
    "thinking": False,                 # 实测：关闭思考后 p50 2.8 秒、表格单元格召回 98.1%
    "image_detail": "original",        # DeepSeek 支持 original / high / low / auto
    "json_mode": True,
    "temperature": 0.0,
    "max_tokens": 8000,
    "timeout_s": 120,
    "concurrency": 8,
    "max_retries": 2,
    "auto_run": True,                  # 解析完成后自动对 needs 节点执行
}

DEFAULT_SYSTEM = """你是企业文档图片解析器。你的输出将被用于检索索引和问答证据，因此准确性优先于完整性。

## 输入
- 一张图片（可能是插图、表格截图、统计图表、整页截图）
- 文档上下文：文档标题、所在章节路径、页码、该图片附近的正文（可能为空）
- 期望任务：describe（描述图片）| table（还原表格）| chart（还原图表数据）

## 任务
1. 判断图片类型 type：chart | table | flowchart | org_chart | screenshot | document | photo | diagram_other | decorative
2. 按类型输出 details（Markdown）：
   - table：完整还原为 Markdown 表格，第一行为表头；合并单元格按展开后填充；看不清的单元格写 [无法辨认]
   - chart：图表类型、标题、坐标轴含义与单位、图例；数据点以 Markdown 表格列出（第一列为类别，其余列为系列），读不准的数值前加“约”
   - flowchart / org_chart：节点列表；连接关系，格式为“A → B（连线文字）”
   - screenshot：系统或页面名称、主要区域、可见字段与取值
   - document：文档类型与关键字段
   - photo：场景与主要对象
   - decorative：details 为空
3. ocr_text：图中所有可见文字，按阅读顺序逐行照录（这是图片中文字的原文，不改写、不翻译）。
4. summary：1–2 句中文，概括“这张图表达了什么”，写出具体对象全称和时间范围。

## 规则
- 只描述图中可见内容；上下文只用于消歧，由上下文推断的信息放入 inferred，不得混入 details。
- 数字、编号、专有名词照抄，不换算单位，不四舍五入。
- 无法辨认写 [无法辨认]，禁止猜测。

## 输出（严格 JSON，不要输出其他内容）
{"type": "...", "summary": "...", "details": "...", "ocr_text": "...", "entities": ["..."],
 "keywords": ["..."], "inferred": "...", "confidence": "high|medium|low"}"""

DEFAULT_USER = "文档：{doc_title}\n章节：{heading_path}\n页码：{page}\n附近正文：{near_text}\n期望任务：{task}"
PROMPT_NAME = "vlm_enrich"
USER_VARS = ["doc_title", "heading_path", "page", "near_text", "task"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- 配置
_ENDPOINT_SUFFIXES = ("/chat/completions", "/completions", "/responses", "/messages")


def normalize_base_url(url: str) -> str:
    """接口地址只填服务根地址。OpenAI SDK 会自动在后面加 /chat/completions，
    如果用户粘贴了完整的请求地址（例如 https://api.deepseek.com/chat/completions），
    实际请求会变成 …/chat/completions/chat/completions，服务端返回 404。这里自动去掉这些后缀。"""
    u = (url or "").strip().rstrip("/")
    if not u:
        return DEFAULT_CONFIG["base_url"]
    changed = True
    while changed:
        changed = False
        for suf in _ENDPOINT_SUFFIXES:
            if u.lower().endswith(suf):
                u = u[: -len(suf)].rstrip("/")
                changed = True
    if u.lower().endswith("/anthropic"):        # 本系统走 OpenAI 兼容接口，Anthropic 格式的地址不能用
        u = u[: -len("/anthropic")]
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    return u


def load_config() -> dict:
    c = dict(DEFAULT_CONFIG)
    if CFG_FILE.exists():
        c.update(json.loads(CFG_FILE.read_text(encoding="utf-8")))
    c["base_url"] = normalize_base_url(c.get("base_url", ""))   # 兼容已保存的完整请求地址
    return c


def public_config() -> dict:
    c = load_config()
    k = c.pop("api_key", "")
    c["api_key_set"] = bool(k)
    c["api_key_hint"] = (k[:5] + "…" + k[-4:]) if len(k) > 12 else ("已设置" if k else "")
    return c


def save_config(patch: dict) -> dict:
    with _lock:
        c = load_config()
        allowed = set(DEFAULT_CONFIG)
        for k, v in patch.items():
            if k not in allowed:
                continue
            if k == "api_key" and not v:      # 空值表示不修改
                continue
            if k == "api_key":
                v = v.strip()
            if k == "base_url":
                v = normalize_base_url(v)
            c[k] = v
        c["provider"], c["model"] = "deepseek", "deepseek-flash"     # 只保留 deepseek-flash
        CFG_FILE.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    return public_config()


# ---------------------------------------------------------------- Prompt 版本库
def _load_prompts() -> dict:
    if PROMPT_FILE.exists():
        return json.loads(PROMPT_FILE.read_text(encoding="utf-8"))
    data = {"active": {PROMPT_NAME: 1}, "items": [
        {"name": PROMPT_NAME, "version": 1, "system": DEFAULT_SYSTEM, "user_template": DEFAULT_USER,
         "note": "实测基线：64 张图片，表格可见单元格召回 98.1%", "created_at": _now()}]}
    PROMPT_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def list_prompts() -> dict:
    d = _load_prompts()
    return {"active": d["active"], "items": sorted(d["items"], key=lambda x: -x["version"]), "user_vars": USER_VARS}


def active_prompt() -> dict:
    d = _load_prompts()
    v = d["active"][PROMPT_NAME]
    return next(i for i in d["items"] if i["name"] == PROMPT_NAME and i["version"] == v)


def save_prompt(system: str, user_template: str, note: str = "", activate: bool = False) -> dict:
    missing = [v for v in USER_VARS if "{" + v + "}" not in user_template and v == "task"]
    if missing:
        raise ValueError("user 模板必须包含 {task}，否则模型不知道要还原表格还是图表")
    with _lock:
        d = _load_prompts()
        ver = max(i["version"] for i in d["items"] if i["name"] == PROMPT_NAME) + 1
        d["items"].append({"name": PROMPT_NAME, "version": ver, "system": system, "user_template": user_template,
                           "note": note, "created_at": _now()})
        if activate:
            d["active"][PROMPT_NAME] = ver
        PROMPT_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return list_prompts()


def activate_prompt(version: int) -> dict:
    with _lock:
        d = _load_prompts()
        if not any(i["version"] == version for i in d["items"]):
            raise ValueError(f"版本 {version} 不存在")
        d["active"][PROMPT_NAME] = version
        PROMPT_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return list_prompts()


# ---------------------------------------------------------------- 调用
def _parse_json(text: str) -> dict:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("模型没有返回 JSON")
    return json.loads(t[i:j + 1])


class LLMNotConfigured(RuntimeError):
    pass


def call_vision(image_path: Path, variables: dict, prompt: dict | None = None, cfg: dict | None = None) -> dict:
    """对一张本地图片调用 deepseek-flash，返回解析后的 JSON + 调用元数据"""
    from openai import OpenAI
    cfg = cfg or load_config()
    if not cfg.get("api_key"):
        raise LLMNotConfigured("还没有设置 DeepSeek API key，请在“模型与 Prompt”页面填写")
    prompt = prompt or active_prompt()
    raw = Path(image_path).read_bytes()
    mime = "image/png" if raw[:4] == b"\x89PNG" else "image/jpeg"
    b64 = base64.b64encode(raw).decode()
    user_text = prompt["user_template"].format(**{k: variables.get(k, "") for k in USER_VARS})
    kw = dict(model=cfg["model"], temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
              messages=[{"role": "system", "content": prompt["system"]},
                        {"role": "user", "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": cfg["image_detail"]}}]}])
    if cfg["json_mode"]:
        kw["response_format"] = {"type": "json_object"}
    kw["extra_body"] = {"thinking": {"type": "enabled" if cfg["thinking"] else "disabled"}}
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], timeout=cfg["timeout_s"], max_retries=cfg["max_retries"])
    t0 = time.time()
    resp = client.chat.completions.create(**kw)
    content = resp.choices[0].message.content or ""
    out = _parse_json(content)
    u = resp.usage
    out.update({"model": cfg["model"], "prompt_version": f"{prompt['name']}@v{prompt['version']}",
                "latency_s": round(time.time() - t0, 2), "finish_reason": resp.choices[0].finish_reason,
                "usage": {"input": u.prompt_tokens, "output": u.completion_tokens} if u else None})
    return out


def test_connection() -> dict:
    from openai import OpenAI
    cfg = load_config()
    if not cfg.get("api_key"):
        raise LLMNotConfigured("还没有设置 DeepSeek API key")
    c = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], timeout=30, max_retries=0)
    t0 = time.time()
    r = c.chat.completions.create(model=cfg["model"], max_tokens=20, messages=[{"role": "user", "content": "回复：连接正常"}],
                                  extra_body={"thinking": {"type": "disabled"}})
    return {"ok": True, "model": r.model, "latency_s": round(time.time() - t0, 2), "reply": r.choices[0].message.content}
