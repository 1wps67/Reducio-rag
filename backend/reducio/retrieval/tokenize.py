"""分词与文本归一化：NFKC 折合、千分位去除、jieba 搜索模式分词 + 字母数字混合型号子串拆分 + 可热更新用户词典。"""
from __future__ import annotations

import re
import threading
import unicodedata
import warnings
from pathlib import Path

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import jieba

jieba.setLogLevel(60)

ALPHANUM_SUB_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
CHAR_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+(?:[.\-_/][a-z0-9]+)*")
CJK_HEAD_RE = re.compile(r"[\u4e00-\u9fff]")

_dict_lock = threading.Lock()
_loaded_dicts: dict[str, float] = {}


def norm_text(text: str) -> str:
    """全角转半角（NFKC）、小写折叠、去除数字千分位逗号、压缩多余空白。"""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def _maybe_load_userdict(userdict_path: Path | None):
    if not userdict_path or not userdict_path.is_file():
        return
    key = str(userdict_path.resolve())
    mtime = userdict_path.stat().st_mtime
    with _dict_lock:
        if _loaded_dicts.get(key) == mtime:
            return
        jieba.load_userdict(key)
        _loaded_dicts[key] = mtime


def tokenize_search(text: str, userdict_path: Path | None = None) -> list[str]:
    """用于 BM25F 索引与查询的统一分词器。
    对字母数字混合词（如 H800-80G、L20-48G、RDMA200G）同时保留完整词与拆出的字母段/数字段，兼顾精确匹配与前缀召回。
    """
    _maybe_load_userdict(userdict_path)
    s = norm_text(text)
    if not s:
        return []
    out: list[str] = []
    for raw_w in jieba.lcut_for_search(s):
        w = raw_w.strip()
        if not w or re.fullmatch(r"[\W_]+", w):
            continue
        out.append(w)
        has_alpha = bool(re.search(r"[a-z]", w))
        has_digit = bool(re.search(r"\d", w))
        if has_alpha and has_digit:
            for sub in ALPHANUM_SUB_RE.findall(w):
                if len(sub) >= 2 and sub != w:
                    out.append(sub)
        if any(sep in w for sep in ("-", "_", "/")) or ("." in w and not re.fullmatch(r"\d+\.\d+%?", w)):
            for part in re.split(r"[\-_/\.]+", w):
                if len(part) >= 2 and part != w:
                    out.append(part)
                    if re.search(r"[a-z]", part) and re.search(r"\d", part):
                        out.extend(x for x in ALPHANUM_SUB_RE.findall(part) if len(x) >= 2 and x != part)
    return out


def char_bigrams(text: str) -> set[str]:
    """用于查询感知智能摘录（Smart Excerpt）句子/表格行快速重合度打分的字符 unigram+bigram 集合。"""
    s = norm_text(text)
    out: set[str] = set()
    for m in CHAR_TOKEN_RE.finditer(s):
        w = m.group(0)
        if CJK_HEAD_RE.match(w):
            out.update(w)
            if len(w) > 1:
                out.update(w[i : i + 2] for i in range(len(w) - 1))
        else:
            out.add(w)
            out.update(ALPHANUM_SUB_RE.findall(w))
    return out
