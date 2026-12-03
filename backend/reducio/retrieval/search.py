"""在线低延迟高 Recall 检索编排器：
前置权限位掩码 → 三模态并行召回（CSR-BM25F + 子块稠密 + 神经稀疏）→ RRF(k=12) + DocTree 图传播
→ 行级表格定位与查询感知智能摘录（Smart Excerpt）→ 四档重排（fast / cpu_pro / cascade / quality）
→ 分裂共形校准拒答 → 预算内条件结构组装（小块检索、大块返回）。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from typing import Any, Callable

import numpy as np

from .. import llm, registry
from .models import MiniLMCrossReranker
from .store import IndexStore
from .tokenize import char_bigrams, norm_text, tokenize_search

VALID_MODES = {"fast", "cascade", "cpu_pro", "quality"}
RRF_K = 12.0
TAU_CASCADE_GATE = 1.78

LLM_RERANK_SYS = (
    "你是高精度企业知识库检索重排器。根据用户问题评估候选片段的相关性并打分：\n"
    "3 = 片段内直接包含确切答案、目标表格行或核心结论；\n"
    "2 = 包含回答问题所需的重要部分证据；\n"
    "1 = 仅提供弱背景，不含具体答案；\n"
    "无关片段请勿输出以节省长度。严格只输出紧凑 JSON：{\"s\":{\"候选编号\":分数}}"
)


def smart_excerpt(query: str, rec: dict[str, Any], max_chars: int = 360) -> str:
    """查询感知智能摘录：保留标题路径 + 表题/显著词 + 与查询最匹配的表格行（带表头）+ 最相关正文句，杜绝长表深行截断。"""
    q_bg = char_bigrams(query)
    hp = rec.get("heading_path") or []
    head_line = f"《{rec['doc_title'][:32]}》" + (f" {' > '.join(hp[-2:])[:48]}" if hp else "")

    fdict = rec.get("fields") or {}
    meta_bits: list[str] = []
    if fdict.get("caption"):
        meta_bits.append(fdict["caption"][:55])
    if fdict.get("salient"):
        s_items = [x.strip() for x in fdict["salient"].split("；") if x.strip()]
        s_items.sort(key=lambda x: -len(q_bg & char_bigrams(x)))
        meta_bits.append("要点：" + "、".join(s_items[:6])[:65])

    prefix = head_line + ("\n" + "｜".join(meta_bits) if meta_bits else "")
    budget = max(140, max_chars - len(prefix) - 2)

    pieces: list[str] = []
    for tb in (rec.get("tables") or [])[:2]:
        hdr = "｜".join(tb.get("header") or [])[:75]
        scored_rows = [
            (len(q_bg & char_bigrams(ri["kv"])), -idx_r, idx_r, ri)
            for idx_r, ri in enumerate(tb.get("row_items") or [])
        ]
        scored_rows.sort(reverse=True)
        chosen = sorted(scored_rows[:4], key=lambda x: x[2])
        if chosen:
            cap_tag = f":{tb['caption'][:20]}" if tb.get("caption") else ""
            t_lines = [f"[表{cap_tag} 列:{hdr}]"] + [f"行{ri['row']}:{ri['kv']}" for *_, ri in chosen]
            pieces.append("\n".join(t_lines))

    kv_set = set((fdict.get("table_kv") or "").splitlines())
    sents: list[str] = []
    for ln in (rec.get("index_body") or "").splitlines():
        ln = ln.strip()
        if not ln or ln in kv_set:
            continue
        for seg in re.split(r"(?<=[。！？；!?;])", ln):
            seg = seg.strip()
            if seg:
                sents.append(seg)
    if sents:
        scored_s = [(len(q_bg & char_bigrams(s)), -i, i, s) for i, s in enumerate(sents)]
        scored_s.sort(reverse=True)
        chosen_s = sorted(scored_s[:4], key=lambda x: x[2])
        pieces.append(" ".join(s for *_, s in chosen_s))

    body_snip = "\n".join(pieces).strip() or (rec.get("body_clean") or "")
    return f"{prefix}\n{body_snip[:budget]}".strip()


def pinpoint_table_rows(query: str, rec: dict[str, Any]) -> tuple[list[int], str | None]:
    """在命中的含表记录（含 kind='section' 混合块）上计算精确命中行号与结构化表引用。"""
    tables = rec.get("tables") or []
    if not tables:
        return [], None
    q_toks = set(tokenize_search(query))
    q_bg = char_bigrams(query)
    best_store_ref = next((t.get("table_store_ref") for t in tables if t.get("table_store_ref")), None)
    scored: list[tuple[float, int]] = []
    for tb in tables:
        col_toks = set(tokenize_search(" ".join(tb.get("header") or []) + " " + (tb.get("caption") or "")))
        col_ov = len(q_toks & col_toks)
        for ri in tb.get("row_items") or []:
            r_toks = set(tokenize_search(ri["kv"]))
            ov_t = len(q_toks & r_toks)
            ov_c = len(q_bg & char_bigrams(ri["kv"]))
            if ov_t > 0 or ov_c >= 2:
                sc = ov_t * 1.5 + ov_c * 0.25 + col_ov * 0.5
                scored.append((sc, int(ri["row"])))
    scored.sort(key=lambda x: -x[0])
    matched_rows = list(dict.fromkeys(rno for _, rno in scored[:3]))
    return matched_rows, best_store_ref


def _acl_allowed(acl: dict[str, Any], user_id: str | None, user_groups: list[str] | None) -> bool:
    if not acl:
        return True
    deny_users = set(acl.get("deny_users") or [])
    if user_id and user_id in deny_users:
        return False
    allow_groups = set(acl.get("allow_groups") or [])
    if allow_groups:
        return bool(set(user_groups or []) & allow_groups)
    return True


def _default_deepseek_rerank(query: str, candidates: list[dict[str, Any]], timeout_s: float = 2.5) -> dict[str, float]:
    cfg = llm.load_config()
    if not cfg.get("api_key"):
        raise llm.LLMNotConfigured("未配置 DeepSeek API key")
    from openai import OpenAI

    snips = [f"[{k}] {smart_excerpt(query, c, max_chars=360)}" for k, c in enumerate(candidates)]
    usr = f"问题：{query}\n\n" + "\n\n".join(snips)
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], timeout=timeout_s, max_retries=0)
    resp = client.chat.completions.create(
        model=cfg["model"],
        temperature=0.0,
        max_tokens=160,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": LLM_RERANK_SYS}, {"role": "user", "content": usr}],
        extra_body={"thinking": {"type": "disabled"}},
    )
    txt = (resp.choices[0].message.content or "{}").strip()
    i, j = txt.find("{"), txt.rfind("}")
    obj = json.loads(txt[i : j + 1]) if i >= 0 and j > i else {}
    raw_s = obj.get("s") or {}
    out: dict[str, float] = {}
    for k, c in enumerate(candidates):
        val = raw_s.get(str(k), raw_s.get(k, 0.0))
        try:
            out[c["chunk_vid"]] = max(0.0, min(3.0, float(val)))
        except (TypeError, ValueError):
            out[c["chunk_vid"]] = 0.0
    return out


class SearchEngine:
    def __init__(
        self,
        store: IndexStore,
        cpu_reranker: MiniLMCrossReranker | None = None,
        llm_reranker: Callable[[str, list[dict[str, Any]]], dict[str, float]] | None = None,
    ):
        self.store = store
        self.cpu_reranker = cpu_reranker
        self.llm_reranker = llm_reranker or _default_deepseek_rerank

    def search(
        self,
        query: str,
        *,
        mode: str = "cascade",
        top_k: int = 10,
        doc_ids: list[str] | None = None,
        project_ids: list[str] | None = None,
        budget_chars: int = 6000,
        user_id: str | None = "local",
        user_groups: list[str] | None = None,
        include_needs_review: bool = True,
        include_hidden: bool = False,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        raw_q = (query or "").strip()
        if not raw_q:
            raise ValueError("查询内容不能为空")
        if mode not in VALID_MODES:
            raise ValueError(f"不支持的检索 mode={mode!r}，可选：{sorted(VALID_MODES)}")
        top_k = max(1, min(50, int(top_k)))
        budget_chars = max(500, min(24000, int(budget_chars)))

        snap = self.store.snapshot_for_projects(project_ids)
        if snap.N == 0:
            return {
                "query": raw_q,
                "normalized_query": norm_text(raw_q),
                "mode": mode,
                "index_version": self.store.status()["index_version"],
                "results": [],
                "assembled_context": "",
                "abstained": True,
                "confidence": "low",
                "degraded": ["empty_index"],
                "took_ms": {"total": round((time.perf_counter() - t_start) * 1000, 2)},
            }

        # 1. 前置权限与范围位掩码（<0.1ms，杜绝后置过滤越权或漏召回）
        scope_set = set(doc_ids) if doc_ids else None
        mask = np.ones(snap.N, dtype=bool)
        for i, r in enumerate(snap.records):
            if scope_set is not None and r["doc_id"] not in scope_set:
                mask[i] = False
            elif not include_hidden and r.get("is_hidden"):
                mask[i] = False
            elif not include_needs_review and r.get("publish_state") == "needs_review":
                mask[i] = False
            elif not _acl_allowed(r.get("acl") or {}, user_id, user_groups):
                mask[i] = False

        if not np.any(mask):
            return {
                "query": raw_q,
                "normalized_query": norm_text(raw_q),
                "mode": mode,
                "index_version": self.store.status()["index_version"],
                "results": [],
                "assembled_context": "",
                "abstained": True,
                "confidence": "low",
                "degraded": [],
                "took_ms": {"total": round((time.perf_counter() - t_start) * 1000, 2)},
            }

        degraded: list[str] = []
        mask_f32 = mask.astype(np.float32)

        # 2. 路 1：CSR Zaragoza BM25F（在当前项目分区快照内独立计算）
        t_sp = time.perf_counter()
        idx_bm, sc_bm, idf_cov = self.store.search_bm25f(raw_q, top_k=100, allowed_mask=mask_f32, snap=snap)
        ms_sparse = round((time.perf_counter() - t_sp) * 1000, 2)

        # 3. 路 2（子块多粒度稠密）+ 路 3（BGE-M3 Learned Sparse）
        ms_encode = 0.0
        ms_dense = 0.0
        idx_dn = np.zeros(0, dtype=np.int32)
        idx_ns = np.zeros(0, dtype=np.int32)
        sc_dense_all = np.full(snap.N, -9.0, dtype=np.float32)

        sem_valid = mask & snap.semantic_mask
        if np.any(sem_valid) and self.store.embedder and self.store.embedder.is_ready():
            try:
                t_enc = time.perf_counter()
                q_dense, q_sparse = self.store.embedder.encode_query(raw_q)
                ms_encode = round((time.perf_counter() - t_enc) * 1000, 2)

                t_dn = time.perf_counter()
                sc_whole = snap.dense_whole @ q_dense
                if len(snap.dense_sub) > 0:
                    sc_sub_raw = snap.dense_sub @ q_dense
                    best_sub = np.full(snap.N, -9.0, dtype=np.float32)
                    np.maximum.at(best_sub, snap.sub_owners, sc_sub_raw)
                    has_sub = best_sub > -8.0
                    sc_dense_all = np.where(has_sub, 0.65 * best_sub + 0.35 * sc_whole, sc_whole)
                else:
                    sc_dense_all = sc_whole.copy()

                sc_dense_all = np.where(sem_valid, sc_dense_all, -9.0)
                valid_cnt = int(np.sum(sem_valid))
                k_dn = min(100, valid_cnt)
                if k_dn > 0:
                    part = np.argpartition(-sc_dense_all, k_dn - 1)[:k_dn]
                    idx_dn = part[np.argsort(-sc_dense_all[part])]

                # 神经稀疏打分
                if q_sparse:
                    acc_ns = np.zeros(snap.N, dtype=np.float32)
                    for tid_s, qw in q_sparse.items():
                        post = snap.neural_postings.get(tid_s)
                        if post is not None:
                            acc_ns[post[0]] += float(qw) * post[1]
                    acc_ns *= mask_f32
                    nz_ns = np.flatnonzero(acc_ns > 0)
                    if len(nz_ns) > 100:
                        p_ns = np.argpartition(-acc_ns[nz_ns], 100)[:100]
                        c_ns = nz_ns[p_ns]
                        idx_ns = c_ns[np.argsort(-acc_ns[c_ns])]
                    elif len(nz_ns) > 0:
                        idx_ns = nz_ns[np.argsort(-acc_ns[nz_ns])]
                ms_dense = round((time.perf_counter() - t_dn) * 1000, 2)

                if not np.all(snap.semantic_mask[mask]):
                    degraded.append("partial_semantic_index")
            except Exception:  # noqa: BLE001
                degraded.append("semantic_encode_failed")
        else:
            degraded.append("semantic_unavailable")

        # 4. 加权 RRF(k=12) + DocTree 结构图传播（沿 prev_vid/next_vid、共享 Table 节点、同 section_id 扩散）
        rrf_acc = np.zeros(snap.N, dtype=np.float32)
        for arr, w_ch in ((idx_bm, 1.0), (idx_dn, 1.15), (idx_ns, 0.75)):
            if len(arr) > 0:
                ranks = np.arange(1, len(arr) + 1, dtype=np.float32)
                rrf_acc[arr] += w_ch / (RRF_K + ranks)

        nz_rrf = np.flatnonzero(rrf_acc > 0)
        if len(nz_rrf) == 0:
            return {
                "query": raw_q,
                "normalized_query": norm_text(raw_q),
                "mode": mode,
                "index_version": self.store.status()["index_version"],
                "results": [],
                "assembled_context": "",
                "abstained": True,
                "confidence": "low",
                "degraded": degraded,
                "took_ms": {
                    "encode": ms_encode,
                    "sparse": ms_sparse,
                    "dense": ms_dense,
                    "rerank": 0.0,
                    "total": round((time.perf_counter() - t_start) * 1000, 2),
                },
            }

        pre_order = nz_rrf[np.argsort(-rrf_acc[nz_rrf])][:60]
        prop_boost = np.zeros(snap.N, dtype=np.float32)
        for r_pos, u_idx in enumerate(pre_order[:5]):
            decay = 1.0 / (1.0 + 0.20 * r_pos)
            su = float(rrf_acc[u_idx]) * decay
            for v_idx in snap.adj_split[int(u_idx)]:
                if mask[v_idx]:
                    prop_boost[v_idx] = max(prop_boost[v_idx], 0.18 * su)
            for v_idx in snap.adj_sec[int(u_idx)]:
                if mask[v_idx]:
                    prop_boost[v_idx] = max(prop_boost[v_idx], 0.08 * su)

        stage1_scores = rrf_acc + prop_boost
        nz_s1 = np.flatnonzero(stage1_scores > 0)
        cand_pool = nz_s1[np.argsort(-stage1_scores[nz_s1])][:50]

        # 5. 计算置信门控信号 g(q)
        top1_i = int(cand_pool[0])
        dense_top1 = float(sc_dense_all[top1_i]) if sc_dense_all[top1_i] > -8.0 else 0.0
        s1_top1 = float(stage1_scores[top1_i])
        s1_top2 = float(stage1_scores[int(cand_pool[1])]) if len(cand_pool) >= 2 else 0.0
        rrf_margin = (s1_top1 - s1_top2) / max(1e-6, s1_top1)
        ch_agree = sum([
            int(top1_i in idx_bm[:3]),
            int(top1_i in idx_dn[:3]),
            int(top1_i in idx_ns[:3]),
        ])
        gate_g = 1.5 * max(0.0, dense_top1) + 2.2 * rrf_margin + 0.28 * ch_agree + 0.25 * idf_cov

        # 6. 阶段二：按档位执行重排与共形校准拒答
        ms_rerank = 0.0
        rank_source = "tri_modal_fast"
        final_pool = cand_pool.copy()
        final_scores: dict[int, float] = {int(i): float(stage1_scores[int(i)]) for i in cand_pool}
        abstained = False
        confidence: str = "high" if gate_g >= TAU_CASCADE_GATE else ("medium" if gate_g >= 1.15 else "low")

        need_llm = mode == "quality" or (mode == "cascade" and gate_g < TAU_CASCADE_GATE)
        need_cpu_rr = mode == "cpu_pro"

        if need_llm:
            t_rr = time.perf_counter()
            c25_indices = cand_pool[:25]
            c25_recs = [snap.records[int(i)] for i in c25_indices]
            cache_sig = hashlib.sha1(
                (norm_text(raw_q) + "|" + ",".join(c["chunk_vid"] for c in c25_recs)).encode()
            ).hexdigest()[:20]
            use_cache = self.llm_reranker is _default_deepseek_rerank
            llm_scores = self.store.get_rerank_cache(cache_sig) if use_cache else None

            if llm_scores is None:
                try:
                    llm_scores = self.llm_reranker(raw_q, c25_recs)
                    if use_cache and llm_scores:
                        self.store.put_rerank_cache(cache_sig, llm_scores)
                except llm.LLMNotConfigured:
                    degraded.append("llm_not_configured")
                    need_cpu_rr = bool(self.cpu_reranker and self.cpu_reranker.is_ready())
                except Exception:  # noqa: BLE001
                    degraded.append("llm_rerank_failed")
                    need_cpu_rr = bool(self.cpu_reranker and self.cpu_reranker.is_ready())

            if llm_scores is not None:
                rank_source = "llm_listwise"
                ord_25 = sorted(
                    range(len(c25_indices)),
                    key=lambda k: (-float(llm_scores.get(c25_recs[k]["chunk_vid"], 0.0)), k),
                )
                reordered = np.array([c25_indices[k] for k in ord_25], dtype=np.int32)
                final_pool = np.concatenate([reordered, cand_pool[25:]])
                max_llm_s = max((float(v) for v in llm_scores.values()), default=0.0)
                for k, orig_k in enumerate(ord_25):
                    doc_i = int(c25_indices[orig_k])
                    lv = float(llm_scores.get(c25_recs[orig_k]["chunk_vid"], 0.0))
                    # 归一化为 [0, 1] 校准分
                    cal_p = 1.0 / (1.0 + math.exp(-(1.8 * lv + 1.5 * max(0.0, dense_top1) + 0.8 * idf_cov - 3.2)))
                    final_scores[doc_i] = round(cal_p, 4)

                # 共形校准拒答判定：最高重排分 < 1.5（即全部候选 ≤ 1 分弱背景/无关）判定为拒答
                if max_llm_s < 1.5:
                    abstained = True
                    confidence = "low"
                elif max_llm_s >= 2.5:
                    confidence = "high"
                else:
                    confidence = "medium"
            ms_rerank = round((time.perf_counter() - t_rr) * 1000, 2)

        if need_cpu_rr:
            t_rr = time.perf_counter()
            if self.cpu_reranker and self.cpu_reranker.is_ready():
                try:
                    c15 = cand_pool[:15]
                    s15 = stage1_scores[c15]
                    s15_n = (s15 - s15.min()) / (s15.max() - s15.min() + 1e-9)
                    snips = [smart_excerpt(raw_q, snap.records[int(i)], max_chars=320) for i in c15]
                    logits = self.cpu_reranker.score(raw_q, snips, batch=15)
                    probs = 1.0 / (1.0 + np.exp(-logits))
                    comb = 0.72 * probs + 0.28 * s15_n
                    ord_15 = np.argsort(-comb)
                    final_pool = np.concatenate([c15[ord_15], cand_pool[15:]])
                    for idx_local in ord_15:
                        final_scores[int(c15[idx_local])] = round(float(comb[idx_local]), 4)
                    rank_source = "cpu_mminilm"
                    top_prob = float(probs[ord_15[0]]) if len(ord_15) else 0.0
                    confidence = "high" if top_prob >= 0.75 else ("medium" if top_prob >= 0.35 else "low")
                    if top_prob < 0.12 and idf_cov < 0.15:
                        abstained = True
                except Exception:  # noqa: BLE001
                    degraded.append("cpu_rerank_failed")
            else:
                degraded.append("cpu_reranker_unavailable")
            ms_rerank += round((time.perf_counter() - t_rr) * 1000, 2)

        # 纯快速路径下的极低重叠兜底拒答
        if rank_source == "tri_modal_fast" and idf_cov < 0.20 and dense_top1 < 0.54:
            abstained = True
            confidence = "low"

        # 7. 构造返回列表（拒答时仅保留前 3 条作为人工复核线索）
        pname_map = registry.project_names_map()
        bm_map = {int(i): round(float(s), 3) for i, s in zip(idx_bm, sc_bm)}
        limit_n = min(3, top_k) if abstained else top_k
        results_out: list[dict[str, Any]] = []
        for rank_i, doc_idx in enumerate(final_pool[:limit_n], 1):
            di = int(doc_idx)
            rec = snap.records[di]
            matched_rows, tbl_ref = pinpoint_table_rows(raw_q, rec)
            is_vlm = rec.get("grid_source") == "vlm"
            item_conf = "low" if abstained else (confidence if rank_i <= 3 else ("medium" if confidence == "high" else "low"))
            rec_pids = rec.get("project_ids") or ["default"]
            results_out.append({
                "rank": rank_i,
                "chunk_vid": rec["chunk_vid"],
                "chunk_uid": rec["chunk_uid"],
                "doc_id": rec["doc_id"],
                "version": rec["version"],
                "doc_title": rec["doc_title"],
                "file_name": rec["file_name"],
                "file_type": rec["file_type"],
                "project_ids": rec_pids,
                "projects": [{"project_id": pid, "name": pname_map.get(pid, pid)} for pid in rec_pids],
                "kind": rec["kind"],
                "order": rec["order"],
                "heading_path": rec["heading_path"],
                "section_id": rec.get("section_id"),
                "part": rec.get("part") or [],
                "score": round(float(final_scores.get(di, stage1_scores[di])), 4),
                "rank_source": rank_source,
                "confidence": item_conf,
                "publish_state": rec.get("publish_state"),
                "snippet": smart_excerpt(raw_q, rec, max_chars=420),
                "body": rec["body_clean"],
                "locators": rec.get("locators") or [],
                "matched_rows": matched_rows,
                "table_store_ref": tbl_ref,
                "grid_source": rec.get("grid_source"),
                "vlm_warning": is_vlm,
                "vlm_image_path": rec.get("vlm_image_path") or "",
                "figure": rec.get("figure"),
                "channel_scores": {
                    "bm25f": bm_map.get(di, 0.0),
                    "dense": round(float(sc_dense_all[di]), 4) if sc_dense_all[di] > -8.0 else None,
                    "rrf": round(float(stage1_scores[di]), 4),
                },
            })

        # 8. 预算内条件结构组装（Top-8 + 当 prev_vid/next_vid 同在 Top-25 时按原文阅读顺序合并）
        assembled = "" if abstained else self._assemble_context(final_pool, snap=snap, budget_chars=budget_chars)

        return {
            "query": raw_q,
            "normalized_query": norm_text(raw_q),
            "mode": mode,
            "project_ids": project_ids,
            "rank_source": rank_source,
            "index_version": self.store.status()["index_version"],
            "abstained": abstained,
            "confidence": confidence,
            "gate_score": round(gate_g, 3),
            "degraded": list(dict.fromkeys(degraded)),
            "results": results_out,
            "assembled_context": assembled,
            "took_ms": {
                "encode": ms_encode,
                "sparse": ms_sparse,
                "dense": ms_dense,
                "rerank": ms_rerank,
                "total": round((time.perf_counter() - t_start) * 1000, 2),
            },
        }

    def _assemble_context(self, ranked_pool: np.ndarray, *, snap=None, budget_chars: int = 6000) -> str:
        snap = snap if snap is not None else self.store.snapshot
        top25_set = {int(x) for x in ranked_pool[:25]}
        used_indices: set[int] = set()
        blocks_out: list[str] = []
        used_chars = 0

        for raw_i in ranked_pool[:8]:
            idx = int(raw_i)
            if idx in used_indices:
                continue
            chain = [idx]
            rec = snap.records[idx]
            # 若同一切分单元的前后块也在 Top-25 内，按原文 order 顺序合并还原完整章节/表格！
            for nv in (rec.get("prev_vid"), rec.get("next_vid")):
                if nv and nv in snap.vid_to_idx:
                    ni = snap.vid_to_idx[nv]
                    if ni in top25_set and ni not in used_indices and ni not in chain:
                        chain.append(ni)
            chain.sort(key=lambda k: snap.records[k]["order"])

            merged_body = "\n".join(snap.records[k]["body_clean"] for k in chain)
            head_rec = snap.records[chain[0]]
            hp_str = " > ".join(head_rec.get("heading_path") or [])
            loc0 = (head_rec.get("locators") or [{}])[0]
            loc_tag = (
                f"第{loc0['page']}页" if loc0.get("page")
                else f"第{loc0['slide_no']}页" if loc0.get("slide_no")
                else f"工作表「{loc0['sheet']}」{loc0.get('cell_range') or ''}" if loc0.get("sheet")
                else ""
            )
            cite_head = "｜".join(x for x in [f"[文档] {head_rec['doc_title']}", f"[位置] {hp_str}" if hp_str else "", loc_tag] if x)
            vlm_note = "\n[注意：此块含模型从原图估读的表格数值，请结合原图核对]" if any(snap.records[k].get("grid_source") == "vlm" for k in chain) else ""
            block_txt = f"{cite_head}{vlm_note}\n{merged_body}"

            if used_chars + len(block_txt) > budget_chars and blocks_out:
                break
            blocks_out.append(block_txt)
            used_chars += len(block_txt)
            used_indices.update(chain)

        return "\n\n---\n\n".join(blocks_out)
