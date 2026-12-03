"""面向同机端侧 Agent 的单工具重装检索引擎（AgentSearchRunner）：
  1. 双轨入参分流：keywords 专供 CSR-BM25F 加权与纯净 idf_cov 计算，question 保留句法语义供 BGE-M3 与重排器；
  2. 多子查询批处理（1~4 条）与轮转配额（Round-Robin）去重合并，避免对比题单侧垄断预算；
  3. 单工具内自适应原位还原：沿 prev_vid/next_vid 与同节伴生块自动拼回完整章节/整表（跨片去重重复表头），透传同机本地原图绝对路径；
  4. 四级认知置信度（HIGH / MEDIUM / CONFLICT / LOW_WITH_CLUES），低置信时保留 Top-3 线索并包裹强警告头与库内文档目录。
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from .. import llm, registry, settings
from .models import MiniLMCrossReranker
from .search import (
    RRF_K,
    TAU_CASCADE_GATE,
    VALID_MODES,
    _acl_allowed,
    _default_deepseek_rerank,
    pinpoint_table_rows,
    smart_excerpt,
)
from .store import IndexStore
from .tokenize import norm_text

SUMMARY_ROW_KEYWORDS = ("合计", "总计", "小计", "汇总", "total", "sum")

# 基于公开检索长度与上下文退化论文（Length-RAG ACL 2024 / Lost in the Middle TACL 2024 /
# Context Length Alone Hurts EMNLP 2025 / Claude Code & Cursor MCP 截断阈值）设定的字符预算参数：
# - 未显式指定 budget_chars 时，按有效子查询条数 M ∈ [1, 4] 自适应分配：4500 + 2000 * (M - 1)
# - 允许范围收紧为 [1500, 15000]，且对最终 formatted_markdown 总字符数施加严格硬上限
MIN_BUDGET_CHARS = 1500
MAX_BUDGET_CHARS = 15000
BASE_ADAPTIVE_BUDGET_CHARS = 4500
PER_EXTRA_SUBQUERY_BUDGET_CHARS = 2000


def compute_effective_budget(budget_chars: int | None, num_subqueries: int) -> int:
    n_sq = max(1, min(4, int(num_subqueries)))
    if budget_chars is None:
        raw = BASE_ADAPTIVE_BUDGET_CHARS + PER_EXTRA_SUBQUERY_BUDGET_CHARS * (n_sq - 1)
    else:
        raw = int(budget_chars)
    return max(MIN_BUDGET_CHARS, min(MAX_BUDGET_CHARS, raw))


def _walk_split_chain(snap, start_idx: int, allowed_mask: np.ndarray) -> list[int]:
    """沿 prev_vid / next_vid 双向链找回同一切分单元的全部有序分片。"""
    head = start_idx
    seen = {head}
    while True:
        pv = snap.records[head].get("prev_vid")
        if pv and pv in snap.vid_to_idx:
            pi = snap.vid_to_idx[pv]
            if pi not in seen and allowed_mask[pi]:
                seen.add(pi)
                head = pi
                continue
        break

    chain = [head]
    cur = head
    while True:
        nv = snap.records[cur].get("next_vid")
        if nv and nv in snap.vid_to_idx:
            ni = snap.vid_to_idx[nv]
            if ni not in chain and allowed_mask[ni]:
                chain.append(ni)
                cur = ni
                continue
        break
    return chain


def _merge_table_markdown_slices(bodies: list[str]) -> str:
    """合并同一张表的多块 Markdown 切片，自动去掉后续分片重复的表头行与 |---| 分隔行。"""
    if len(bodies) <= 1:
        return bodies[0] if bodies else ""
    out_lines: list[str] = []
    first_header_line: str | None = None
    for b_idx, body in enumerate(bodies):
        lines = body.splitlines()
        for i, ln in enumerate(lines):
            stripped = ln.strip()
            if b_idx == 0:
                if first_header_line is None and stripped.startswith("|") and not set(stripped) <= set("|-: "):
                    first_header_line = stripped
                out_lines.append(ln)
            else:
                # 跳过后续切片中重复的表头行与紧随其后的 |---|---| 分隔行
                if first_header_line and stripped == first_header_line:
                    continue
                if stripped.startswith("|") and set(stripped) <= set("|-: "):
                    continue
                out_lines.append(ln)
    return "\n".join(out_lines)


def _resolve_local_image_path(kb_root: Path, rec: dict[str, Any]) -> str:
    """同机部署：解析扫描估读表或图表块对应的真实本地图片绝对路径，不存在时返回空串。"""
    doc_id = rec["doc_id"]
    ver = rec["version"]
    rel = rec.get("vlm_image_path") or ((rec.get("figure") or {}).get("asset_path") or "")
    if rel:
        cand = (kb_root / "parsed" / doc_id / ver / "mineru" / rel).resolve()
        if cand.is_file():
            return str(cand)
    # 若原文件本身就是图片
    if rec.get("file_type") in ("png", "jpg", "jpeg"):
        raw_cand = (kb_root / "raw" / doc_id / ver / rec["file_name"]).resolve()
        if raw_cand.is_file():
            return str(raw_cand)
    # 回退检查已生成的预览页 PNG
    locs = rec.get("locators") or []
    pno = (locs[0].get("page") or locs[0].get("slide_no")) if locs else None
    if pno is not None and int(pno) >= 1:
        pidx = int(pno) - 1
        for w in (1100, 900):
            pv = (kb_root / "preview" / doc_id / f"{ver}_p{pidx}_{w}.png").resolve()
            if pv.is_file():
                return str(pv)
    return ""


class AgentSearchRunner:
    def __init__(
        self,
        store: IndexStore,
        *,
        kb_root: Path | None = None,
        cpu_reranker: MiniLMCrossReranker | None = None,
        llm_reranker: Callable[[str, list[dict[str, Any]]], dict[str, float]] | None = None,
    ):
        self.store = store
        self.kb_root = Path(kb_root or settings.KB_ROOT).resolve()
        self.cpu_reranker = cpu_reranker
        self.llm_reranker = llm_reranker or _default_deepseek_rerank

    def _dual_bm25f(
        self,
        question: str,
        keywords: list[str],
        allowed_mask: np.ndarray,
        snap=None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """双轨稀疏检索：keywords 占 0.70 权重并主导 idf_cov（避免实体名泛匹配掩盖核心词缺失）；question 占 0.30 兜底。"""
        target_snap = snap if snap is not None else self.store.snapshot
        kw_clean = [k.strip() for k in keywords if k and k.strip()]
        if not kw_clean:
            idx_q, sc_q, cov_q = self.store.search_bm25f(question, top_k=100, allowed_mask=allowed_mask, snap=target_snap)
            return idx_q, sc_q, cov_q, cov_q

        kw_str = " ".join(kw_clean)
        idx_k, sc_k, cov_k = self.store.search_bm25f(kw_str, top_k=100, allowed_mask=allowed_mask, snap=target_snap)
        idx_q, sc_q, cov_q = self.store.search_bm25f(question, top_k=100, allowed_mask=allowed_mask, snap=target_snap)

        acc = np.zeros(target_snap.N, dtype=np.float32)
        if len(idx_k) > 0:
            acc[idx_k] += 0.70 * sc_k
        if len(idx_q) > 0:
            acc[idx_q] += 0.30 * sc_q

        nz = np.flatnonzero(acc > 0)
        if len(nz) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), 0.0, 0.0
        if len(nz) > 100:
            sub = acc[nz]
            part = np.argpartition(-sub, 100)[:100]
            cand = nz[part]
            top_idx = cand[np.argsort(-acc[cand])]
        else:
            top_idx = nz[np.argsort(-acc[nz])]
        return top_idx, acc[top_idx], 0.75 * cov_k + 0.25 * cov_q, cov_k

    def _kb_catalog_summary(self, snap, base_mask: np.ndarray) -> list[str]:
        seen: dict[str, str] = {}
        for i, r in enumerate(snap.records):
            if base_mask[i] and r["doc_id"] not in seen:
                seen[r["doc_id"]] = f"《{r['doc_title']}》({r['file_type'].upper()})"
        return list(seen.values())

    def run(
        self,
        queries: list[dict[str, Any]],
        *,
        project: str | list[str] | None = None,
        project_ids: list[str] | None = None,
        doc_filter: str | None = None,
        doc_ids: list[str] | None = None,
        mode: str = "cascade",
        budget_chars: int | None = None,
        top_k_per_query: int = 5,
        user_id: str | None = "local",
        user_groups: list[str] | None = None,
        include_needs_review: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not queries or not isinstance(queries, list):
            raise ValueError("queries 必须是非空数组（1~4 条子查询）")
        if mode not in VALID_MODES:
            raise ValueError(f"不支持的检索 mode={mode!r}，可选：{sorted(VALID_MODES)}")

        parsed_qs: list[tuple[str, list[str]]] = []
        for item in queries[:4]:
            if isinstance(item, str):
                q_txt, kws = item.strip(), []
            elif isinstance(item, dict):
                q_txt = str(item.get("question") or item.get("query") or "").strip()
                raw_kw = item.get("keywords") or []
                kws = [str(x).strip() for x in raw_kw if str(x).strip()][:8] if isinstance(raw_kw, list) else []
            else:
                continue
            if q_txt:
                parsed_qs.append((q_txt, kws))

        if not parsed_qs:
            raise ValueError("queries 中至少需要包含一条非空 question")

        effective_budget = compute_effective_budget(budget_chars, len(parsed_qs))
        top_k_per_query = max(2, min(12, int(top_k_per_query)))

        # 解析项目隔离范围（未传则检索全部项目；传了无效/有歧义项目名则明确拦截并返回现有项目列表）
        resolved_pids: list[str] | None = None
        if project_ids:
            resolved_pids = registry.normalize_project_ids(project_ids)
        elif project is not None:
            try:
                resolved_pids = registry.resolve_project_selector(project)
            except registry.ProjectResolveError as pe:
                valid_list = "、".join(f"「{p['name']}」({p['doc_count']}篇)" for p in pe.available_projects)
                msg = f"[⚠️ 项目范围校验未通过] {pe}。\n当前知识库有效项目列表：{valid_list or '（无）'}。请核对项目名称后重新调用。"
                return {
                    "epistemic_status": "LOW_WITH_CLUES",
                    "abstained": True,
                    "effective_budget": effective_budget,
                    "project_ids": [],
                    "filter_fallback": False,
                    "degraded": ["invalid_project"],
                    "kb_docs": [],
                    "subquery_stats": [],
                    "evidences": [],
                    "formatted_markdown": msg[:effective_budget],
                    "took_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

        pname_map = registry.project_names_map()
        active_project_names = [pname_map.get(pid, pid) for pid in resolved_pids] if resolved_pids else []
        snap = self.store.snapshot_for_projects(resolved_pids)
        if snap.N == 0:
            scope_hint = f"项目「{'、'.join(active_project_names)}」内" if active_project_names else "当前本地知识库"
            msg = f"[⚠️ 检索置信度告警：LOW_WITH_CLUES] {scope_hint}为空，尚未导入或索引任何文档。"
            return {
                "epistemic_status": "LOW_WITH_CLUES",
                "abstained": True,
                "effective_budget": effective_budget,
                "project_ids": resolved_pids,
                "filter_fallback": False,
                "degraded": ["empty_index"],
                "kb_docs": [],
                "subquery_stats": [],
                "evidences": [],
                "formatted_markdown": msg,
                "took_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        # 1. 计算基础权限掩码 + 可选 doc_filter 模糊匹配（零匹配时自动回退全库）
        explicit_ids = set(doc_ids) if doc_ids else None
        base_mask = np.ones(snap.N, dtype=bool)
        for i, r in enumerate(snap.records):
            if r.get("is_hidden"):
                base_mask[i] = False
            elif not include_needs_review and r.get("publish_state") == "needs_review":
                base_mask[i] = False
            elif not _acl_allowed(r.get("acl") or {}, user_id, user_groups):
                base_mask[i] = False
            elif explicit_ids is not None and r["doc_id"] not in explicit_ids:
                base_mask[i] = False

        kb_docs = self._kb_catalog_summary(snap, base_mask)
        filter_fallback = False
        mask = base_mask.copy()
        if doc_filter and doc_filter.strip():
            flt = norm_text(doc_filter.strip()).lstrip(".")
            filtered = np.zeros(snap.N, dtype=bool)
            for i, r in enumerate(snap.records):
                if not base_mask[i]:
                    continue
                hay = norm_text(f"{r['doc_id']} {r['doc_title']} {r['file_name']} {r['file_type']}")
                if flt in hay:
                    filtered[i] = True
            if np.any(filtered):
                mask = filtered
            else:
                filter_fallback = True

        if not np.any(mask):
            return {
                "epistemic_status": "LOW_WITH_CLUES",
                "abstained": True,
                "filter_fallback": filter_fallback,
                "degraded": [],
                "kb_docs": kb_docs,
                "subquery_stats": [],
                "evidences": [],
                "formatted_markdown": "[⚠️ 检索置信度告警：LOW_WITH_CLUES] 当前权限或过滤范围内没有可检索的文档片段。",
                "took_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        degraded: list[str] = []
        mask_f32 = mask.astype(np.float32)
        sem_valid = mask & snap.semantic_mask

        # 2. 一次性批量编码全部子查询的完整自然语言问句（1~4 条仅需一次 ONNX 前向！）
        q_dense_batch: list[np.ndarray | None] = [None] * len(parsed_qs)
        q_sparse_batch: list[dict[str, float]] = [{} for _ in parsed_qs]
        if np.any(sem_valid) and self.store.embedder and self.store.embedder.is_ready():
            try:
                if len(parsed_qs) == 1:
                    vd0, vs0 = self.store.embedder.encode_query(parsed_qs[0][0])
                    q_dense_batch[0], q_sparse_batch[0] = vd0, vs0
                else:
                    vds, vss = self.store.embedder.encode_documents([q for q, _ in parsed_qs], max_len=128, batch=len(parsed_qs))
                    for k in range(len(parsed_qs)):
                        q_dense_batch[k] = vds[k]
                        q_sparse_batch[k] = vss[k]
            except Exception:  # noqa: BLE001
                degraded.append("semantic_encode_failed")
        else:
            degraded.append("semantic_unavailable")

        # 3. 逐子查询执行双轨三模态召回、图传播与按需重排
        per_sub_ranked: list[list[tuple[int, float, str, str]]] = []  # [(doc_idx, score, conf, rank_src)]
        subquery_stats: list[dict[str, Any]] = []

        for sq_idx, (question, keywords) in enumerate(parsed_qs):
            idx_bm, _, idf_cov, kw_cov = self._dual_bm25f(question, keywords, mask_f32, snap=snap)

            idx_dn = np.zeros(0, dtype=np.int32)
            idx_ns = np.zeros(0, dtype=np.int32)
            sc_dense_all = np.full(snap.N, -9.0, dtype=np.float32)
            qd = q_dense_batch[sq_idx]
            qsp = q_sparse_batch[sq_idx]

            if qd is not None:
                sc_whole = snap.dense_whole @ qd
                if len(snap.dense_sub) > 0:
                    sc_sub_raw = snap.dense_sub @ qd
                    best_sub = np.full(snap.N, -9.0, dtype=np.float32)
                    np.maximum.at(best_sub, snap.sub_owners, sc_sub_raw)
                    sc_dense_all = np.where(best_sub > -8.0, 0.65 * best_sub + 0.35 * sc_whole, sc_whole)
                else:
                    sc_dense_all = sc_whole.copy()
                sc_dense_all = np.where(sem_valid, sc_dense_all, -9.0)
                k_dn = min(100, int(np.sum(sem_valid)))
                if k_dn > 0:
                    part = np.argpartition(-sc_dense_all, k_dn - 1)[:k_dn]
                    idx_dn = part[np.argsort(-sc_dense_all[part])]

                if qsp:
                    acc_ns = np.zeros(snap.N, dtype=np.float32)
                    for tid_s, qw in qsp.items():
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

            rrf_acc = np.zeros(snap.N, dtype=np.float32)
            for arr, w_ch in ((idx_bm, 1.0), (idx_dn, 1.15), (idx_ns, 0.75)):
                if len(arr) > 0:
                    ranks = np.arange(1, len(arr) + 1, dtype=np.float32)
                    rrf_acc[arr] += w_ch / (RRF_K + ranks)

            nz_rrf = np.flatnonzero(rrf_acc > 0)
            if len(nz_rrf) == 0:
                per_sub_ranked.append([])
                subquery_stats.append({
                    "index": sq_idx + 1, "question": question, "keywords": keywords,
                    "confidence": "low", "abstained": True, "rank_source": "empty",
                })
                continue

            pre_ord = nz_rrf[np.argsort(-rrf_acc[nz_rrf])][:60]
            prop_boost = np.zeros(snap.N, dtype=np.float32)
            for r_pos, u_idx in enumerate(pre_ord[:5]):
                decay = 1.0 / (1.0 + 0.20 * r_pos)
                su = float(rrf_acc[u_idx]) * decay
                for v_idx in snap.adj_split[int(u_idx)]:
                    if mask[v_idx]:
                        prop_boost[v_idx] = max(prop_boost[v_idx], 0.18 * su)
                for v_idx in snap.adj_sec[int(u_idx)]:
                    if mask[v_idx]:
                        prop_boost[v_idx] = max(prop_boost[v_idx], 0.08 * su)

            s1 = rrf_acc + prop_boost
            nz_s1 = np.flatnonzero(s1 > 0)
            cand_pool = nz_s1[np.argsort(-s1[nz_s1])][:40]

            top1_i = int(cand_pool[0])
            dense_top1 = float(sc_dense_all[top1_i]) if sc_dense_all[top1_i] > -8.0 else 0.0
            s1_top1 = float(s1[top1_i])
            s1_top2 = float(s1[int(cand_pool[1])]) if len(cand_pool) >= 2 else 0.0
            rrf_margin = (s1_top1 - s1_top2) / max(1e-6, s1_top1)
            ch_agree = sum([int(top1_i in idx_bm[:3]), int(top1_i in idx_dn[:3]), int(top1_i in idx_ns[:3])])
            gate_g = 1.5 * max(0.0, dense_top1) + 2.2 * rrf_margin + 0.28 * ch_agree + 0.25 * idf_cov

            rank_src = "tri_modal_fast"
            final_pool = cand_pool.copy()
            score_map = {int(i): float(s1[int(i)]) for i in cand_pool}
            sq_abstained = False
            sq_conf = "high" if gate_g >= TAU_CASCADE_GATE else ("medium" if gate_g >= 1.15 else "low")

            combined_q_for_snip = f"{question} {' '.join(keywords)}".strip()
            need_llm = mode == "quality" or (mode == "cascade" and gate_g < TAU_CASCADE_GATE)
            need_cpu = mode == "cpu_pro"

            if need_llm:
                c20 = cand_pool[:20]
                c20_recs = [snap.records[int(i)] for i in c20]
                cache_sig = hashlib.sha1(
                    (norm_text(combined_q_for_snip) + "|" + ",".join(c["chunk_vid"] for c in c20_recs)).encode()
                ).hexdigest()[:20]
                use_cache = self.llm_reranker is _default_deepseek_rerank
                llm_sc = self.store.get_rerank_cache(cache_sig) if use_cache else None
                if llm_sc is None:
                    try:
                        llm_sc = self.llm_reranker(combined_q_for_snip, c20_recs)
                        if use_cache and llm_sc:
                            self.store.put_rerank_cache(cache_sig, llm_sc)
                    except llm.LLMNotConfigured:
                        degraded.append("llm_not_configured")
                        need_cpu = bool(self.cpu_reranker and self.cpu_reranker.is_ready())
                    except Exception:  # noqa: BLE001
                        degraded.append("llm_rerank_failed")
                        need_cpu = bool(self.cpu_reranker and self.cpu_reranker.is_ready())

                if llm_sc is not None:
                    rank_src = "llm_listwise"
                    ord20 = sorted(
                        range(len(c20)),
                        key=lambda k: (-float(llm_sc.get(c20_recs[k]["chunk_vid"], 0.0)), k),
                    )
                    reord = np.array([c20[k] for k in ord20], dtype=np.int32)
                    final_pool = np.concatenate([reord, cand_pool[20:]])
                    max_ls = max((float(v) for v in llm_sc.values()), default=0.0)
                    for orig_k in ord20:
                        di = int(c20[orig_k])
                        lv = float(llm_sc.get(c20_recs[orig_k]["chunk_vid"], 0.0))
                        cal_p = 1.0 / (1.0 + math.exp(-(1.8 * lv + 1.5 * max(0.0, dense_top1) + 0.8 * idf_cov - 3.2)))
                        score_map[di] = round(cal_p, 4)
                    if max_ls < 1.5:
                        sq_abstained = True
                        sq_conf = "low"
                    elif max_ls >= 2.5:
                        sq_conf = "high"
                    else:
                        sq_conf = "medium"

            if need_cpu and self.cpu_reranker and self.cpu_reranker.is_ready():
                try:
                    c15 = cand_pool[:15]
                    s15 = s1[c15]
                    s15_n = (s15 - s15.min()) / (s15.max() - s15.min() + 1e-9)
                    snips = [smart_excerpt(combined_q_for_snip, snap.records[int(i)], max_chars=320) for i in c15]
                    logits = self.cpu_reranker.score(question, snips, batch=15)
                    probs = 1.0 / (1.0 + np.exp(-logits))
                    comb = 0.72 * probs + 0.28 * s15_n
                    ord15 = np.argsort(-comb)
                    final_pool = np.concatenate([c15[ord15], cand_pool[15:]])
                    for k_loc in ord15:
                        score_map[int(c15[k_loc])] = round(float(comb[k_loc]), 4)
                    rank_src = "cpu_mminilm"
                    top_p = float(probs[ord15[0]]) if len(ord15) else 0.0
                    sq_conf = "high" if top_p >= 0.75 else ("medium" if top_p >= 0.35 else "low")
                    if top_p < 0.12 and idf_cov < 0.15:
                        sq_abstained = True
                except Exception:  # noqa: BLE001
                    degraded.append("cpu_rerank_failed")

            if rank_src == "tri_modal_fast" and (
                (idf_cov < 0.22 and dense_top1 < 0.56)
                or (bool(keywords) and kw_cov < 0.05 and dense_top1 < 0.62)
            ):
                sq_abstained = True
                sq_conf = "low"

            keep_n = 3 if sq_abstained else top_k_per_query
            ranked_items = [
                (int(di), round(float(score_map.get(int(di), s1[int(di)])), 4), ("low" if sq_abstained else sq_conf), rank_src)
                for di in final_pool[:keep_n]
            ]
            per_sub_ranked.append(ranked_items)
            subquery_stats.append({
                "index": sq_idx + 1,
                "question": question,
                "keywords": keywords,
                "confidence": "low" if sq_abstained else sq_conf,
                "abstained": sq_abstained,
                "gate_score": round(gate_g, 3),
                "rank_source": rank_src,
            })

        # 4. 判定整体认知状态（HIGH / MEDIUM / CONFLICT / LOW_WITH_CLUES）
        all_abstained = all(st["abstained"] for st in subquery_stats)
        has_conflict = False
        if not all_abstained:
            for sq_items, st in zip(per_sub_ranked, subquery_stats):
                if not st["abstained"] and len(sq_items) >= 2:
                    d0 = snap.records[sq_items[0][0]]["doc_id"]
                    d1 = snap.records[sq_items[1][0]]["doc_id"]
                    if d0 != d1 and sq_items[0][2] in ("high", "medium") and abs(sq_items[0][1] - sq_items[1][1]) < 0.15:
                        has_conflict = True
                        break

        if all_abstained:
            epistemic_status = "LOW_WITH_CLUES"
        elif has_conflict:
            epistemic_status = "CONFLICT"
        elif any(st["confidence"] == "high" and not st["abstained"] for st in subquery_stats):
            epistemic_status = "HIGH"
        else:
            epistemic_status = "MEDIUM"

        # 5. 轮转配额（Round-Robin）合并各子查询候选：
        #    - 前 2 名（sq_rank <= 2）允许原位拼回完整章节/整表（单条上限 min(2800, 62%*budget)，防超大单节挤占）；
        #    - 第 3 名及以后（sq_rank >= 3）或整体低置信时，自动降级为精简 Smart Excerpt（防困难负例膨胀）；
        #    - 严格把状态头与证据元信息计入 effective_budget，确保 len(formatted_markdown) <= effective_budget。
        dealt_queue: list[tuple[int, int, int, float, str, str]] = []  # (sq_no, sq_rank, doc_idx, score, conf, rank_src)
        max_len_sq = max((len(x) for x in per_sub_ranked), default=0)
        for depth_i in range(max_len_sq):
            for sq_i, sq_items in enumerate(per_sub_ranked):
                if depth_i < len(sq_items):
                    di, sc, cf_s, rsrc = sq_items[depth_i]
                    dealt_queue.append((sq_i + 1, depth_i + 1, di, sc, cf_s, rsrc))

        header_md = self._build_markdown_header(
            epistemic_status=epistemic_status,
            active_project_names=active_project_names,
            filter_fallback=filter_fallback,
            doc_filter=doc_filter,
            kb_docs=kb_docs,
            subquery_stats=subquery_stats,
        )
        if len(header_md) > effective_budget:
            header_md = header_md[:effective_budget]

        used_doc_indices: set[int] = set()
        evidences: list[dict[str, Any]] = []
        assembled_blocks: list[str] = [header_md]
        current_md_len = len(header_md)
        single_unit_cap = min(2800, max(600, int(effective_budget * 0.62)))
        max_evidences = 3 if all_abstained else max(6, len(parsed_qs) * 3)
        sep_len = 7  # len("\n\n---\n\n")

        for sq_no, sq_rank, di, sc, cf_s, rsrc in dealt_queue:
            if len(evidences) >= max_evidences:
                break
            if di in used_doc_indices:
                continue

            q_txt, kw_list = parsed_qs[sq_no - 1]
            combined_q = f"{q_txt} {' '.join(kw_list)}".strip()
            # 预留约 230 字给单条证据的 Markdown 元数据头与分隔符
            est_body_room = min(single_unit_cap, effective_budget - current_md_len - 230)
            if est_body_room < 160 and evidences:
                break

            compact_tail = (sq_rank >= 3) or all_abstained
            ev_unit, consumed_idxs = self._restore_evidence_unit(
                snap=snap,
                hit_idx=di,
                allowed_mask=mask,
                used_indices=used_doc_indices,
                combined_query=combined_q,
                remaining_budget=max(160, est_body_room),
                allow_empty_first=(len(evidences) == 0),
                compact_tail=compact_tail,
            )
            if ev_unit is None:
                continue

            ev_unit.update({
                "evidence_no": len(evidences) + 1,
                "subquery_index": sq_no,
                "subquery_rank": sq_rank,
                "score": sc,
                "confidence": "low" if all_abstained else cf_s,
                "rank_source": rsrc,
                "projects": [pname_map.get(pid, pid) for pid in (ev_unit.get("project_ids") or ["default"])],
            })
            ev_block = self._format_single_evidence_block(ev_unit)

            # 精确校验整块格式化后是否超出 effective_budget
            if current_md_len + sep_len + len(ev_block) > effective_budget:
                meta_overhead = len(ev_block) - len(ev_unit["content"])
                exact_body_room = effective_budget - current_md_len - sep_len - meta_overhead
                if exact_body_room >= 140 or not evidences:
                    if exact_body_room <= 20:
                        break
                    capped_txt = smart_excerpt(combined_q, snap.records[di], max_chars=max(60, exact_body_room))
                    if len(capped_txt) > exact_body_room:
                        capped_txt = capped_txt[:exact_body_room].rstrip()
                    ev_unit["content"] = capped_txt
                    ev_unit["merged_vids"] = [snap.records[di]["chunk_vid"]]
                    ev_unit["restoration_mode"] = (
                        "tail_rank_smart_excerpt" if compact_tail else "smart_excerpt_budget_capped"
                    )
                    consumed_idxs = [di]
                    ev_block = self._format_single_evidence_block(ev_unit)
                    if current_md_len + sep_len + len(ev_block) > effective_budget:
                        break
                else:
                    continue

            used_doc_indices.update(consumed_idxs)
            evidences.append(ev_unit)
            assembled_blocks.append(ev_block)
            current_md_len += sep_len + len(ev_block)

        formatted_md = "\n\n---\n\n".join(assembled_blocks)

        return {
            "epistemic_status": epistemic_status,
            "abstained": all_abstained,
            "effective_budget": effective_budget,
            "project_ids": resolved_pids,
            "active_projects": active_project_names,
            "filter_fallback": filter_fallback,
            "degraded": list(dict.fromkeys(degraded)),
            "kb_docs": kb_docs,
            "subquery_stats": subquery_stats,
            "evidences": evidences,
            "formatted_markdown": formatted_md,
            "took_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def _restore_evidence_unit(
        self,
        *,
        snap,
        hit_idx: int,
        allowed_mask: np.ndarray,
        used_indices: set[int],
        combined_query: str,
        remaining_budget: int,
        allow_empty_first: bool,
        compact_tail: bool = False,
    ) -> tuple[dict[str, Any] | None, list[int]]:
        rec = snap.records[hit_idx]
        if hit_idx in used_indices:
            return None, []

        restoration_mode = "chunk_complete"
        consumed = [hit_idx]
        is_pure_table = rec["kind"] in ("table", "chart")

        if compact_tail:
            # 后排（Rank >= 3）或低置信线索：仅输出高密度查询相关摘录（<=380 字），抑制困难负例噪声
            tail_cap = min(380, max(140, remaining_budget))
            if len(rec["body_clean"]) <= tail_cap:
                content_txt = rec["body_clean"]
                restoration_mode = "tail_rank_compact"
            else:
                content_txt = smart_excerpt(combined_query, rec, max_chars=tail_cap)
                restoration_mode = "tail_rank_smart_excerpt"
        else:
            chain = _walk_split_chain(snap, hit_idx, allowed_mask)
            chain = [i for i in chain if i not in used_indices]
            if not chain:
                return None, []

            if len(chain) > 1:
                if is_pure_table:
                    merged_tbl = _merge_table_markdown_slices([snap.records[i]["body_clean"] for i in chain])
                    if len(merged_tbl) <= min(2600, max(1100, remaining_budget)):
                        content_txt = merged_tbl
                        consumed = chain
                        restoration_mode = f"table_unsplit_merged({len(chain)}_parts)"
                    else:
                        # 超大表：保留表头 + 汇总行 + 命中行邻域
                        content_txt = self._compact_large_table(chain, snap, combined_query)
                        consumed = chain
                        restoration_mode = f"large_table_pinpoint({len(chain)}_parts)"
                else:
                    merged_sec = "\n".join(snap.records[i]["body_clean"] for i in chain)
                    if len(merged_sec) <= min(2800, max(1400, remaining_budget)):
                        content_txt = merged_sec
                        consumed = chain
                        restoration_mode = f"section_unsplit_merged({len(chain)}_parts)"
                    else:
                        # 仅拼接紧邻前后各 1 片
                        pos = chain.index(hit_idx) if hit_idx in chain else 0
                        win = chain[max(0, pos - 1) : min(len(chain), pos + 2)]
                        content_txt = "\n".join(snap.records[i]["body_clean"] for i in win)
                        consumed = win
                        restoration_mode = f"section_window({len(win)}_of_{len(chain)}_parts)"
            else:
                content_txt = rec["body_clean"]
                # 若正文块在同一 section_id 下有紧邻的小表格/备注伴生块（≤800字），自动附带
                if rec["kind"] == "text" and snap.adj_sec[hit_idx]:
                    for sib_i in snap.adj_sec[hit_idx]:
                        sib = snap.records[sib_i]
                        if (
                            sib_i not in used_indices
                            and allowed_mask[sib_i]
                            and abs(sib["order"] - rec["order"]) == 1
                            and len(sib["body_clean"]) <= 800
                            and len(content_txt) + len(sib["body_clean"]) <= min(2200, remaining_budget)
                        ):
                            pair = sorted([hit_idx, sib_i], key=lambda k: snap.records[k]["order"])
                            content_txt = "\n\n".join(snap.records[k]["body_clean"] for k in pair)
                            consumed = pair
                            restoration_mode = "section_with_companion_sibling"
                            break

        if len(content_txt) > remaining_budget:
            if not allow_empty_first:
                # 预算不足整块时，退化为高信噪比智能摘录
                if remaining_budget >= 260:
                    content_txt = smart_excerpt(combined_query, rec, max_chars=min(420, remaining_budget))
                    consumed = [hit_idx]
                    restoration_mode = "smart_excerpt_budget_capped"
                else:
                    return None, []
            else:
                content_txt = smart_excerpt(combined_query, rec, max_chars=remaining_budget)
                if len(content_txt) > remaining_budget:
                    content_txt = content_txt[:remaining_budget].rstrip()
                consumed = [hit_idx]
                restoration_mode = "smart_excerpt_budget_capped"

        # 汇总被合并块的行号定位、页码与原图路径
        matched_rows_all: list[int] = []
        tbl_ref: str | None = None
        all_locs: list[dict[str, Any]] = []
        has_vlm = False
        img_path = ""

        for ci in consumed:
            crec = snap.records[ci]
            m_rows, tref = pinpoint_table_rows(combined_query, crec)
            for rno in m_rows:
                if rno not in matched_rows_all:
                    matched_rows_all.append(rno)
            if not tbl_ref and tref:
                tbl_ref = tref
            all_locs.extend(crec.get("locators") or [])
            if crec.get("grid_source") == "vlm":
                has_vlm = True
            if not img_path and (crec.get("grid_source") == "vlm" or crec["kind"] == "figure" or crec.get("figure")):
                img_path = _resolve_local_image_path(self.kb_root, crec)

        head_rec = snap.records[consumed[0]]
        if has_vlm:
            fidelity = "vlm_estimated"
        elif head_rec["file_type"] in ("docx", "pptx", "xlsx", "csv", "html", "md", "markdown"):
            fidelity = "native_exact"
        else:
            fidelity = "layout_parsed"

        return {
            "chunk_vid": rec["chunk_vid"],
            "merged_vids": [snap.records[i]["chunk_vid"] for i in consumed],
            "doc_id": head_rec["doc_id"],
            "doc_title": head_rec["doc_title"],
            "file_name": head_rec["file_name"],
            "file_type": head_rec["file_type"],
            "project_ids": head_rec.get("project_ids") or ["default"],
            "kind": rec["kind"],
            "heading_path": head_rec.get("heading_path") or [],
            "locators": all_locs,
            "matched_rows": matched_rows_all[:5],
            "table_store_ref": tbl_ref,
            "source_fidelity": fidelity,
            "publish_state": head_rec.get("publish_state"),
            "original_image_path": img_path,
            "restoration_mode": restoration_mode,
            "content": content_txt,
        }, consumed

    @staticmethod
    def _compact_large_table(chain: list[int], snap, combined_query: str) -> str:
        all_rows: list[tuple[int, str]] = []
        header: list[str] = []
        caption = ""
        for ci in chain:
            for tb in snap.records[ci].get("tables") or []:
                if not header and tb.get("header"):
                    header = tb["header"]
                if not caption and tb.get("caption"):
                    caption = tb["caption"]
                for ri in tb.get("row_items") or []:
                    all_rows.append((int(ri["row"]), ri["kv"]))
        if not all_rows:
            return snap.records[chain[0]]["body_clean"][:2000]

        # 选命中行（带上下各 1 行邻行）+ 任何含“合计/总计/小计”的汇总行
        hit_rnos: set[int] = set()
        has_summary_row = False
        for ci in chain:
            mr, _ = pinpoint_table_rows(combined_query, snap.records[ci])
            for r in mr:
                hit_rnos.update({r - 1, r, r + 1})
        for rno, kv in all_rows:
            if any(k in kv.lower() for k in SUMMARY_ROW_KEYWORDS):
                hit_rnos.add(rno)
                has_summary_row = True
        if not hit_rnos:
            hit_rnos = {rno for rno, _ in all_rows[:6]}

        picked = [(rno, kv) for rno, kv in all_rows if rno in hit_rnos][:14]
        sum_warn = "；注意表内自带汇总/合计行，计算总额时切勿与明细行重复相加" if has_summary_row else ""
        head_note = (
            f"[大表精准摘录：{caption or '表格'}｜原表共 {len(all_rows)} 行，已提取表头与相关行{sum_warn}]\n"
            f"列名：{' ｜ '.join(header)}"
        )
        body_lines = [f"第{rno}行：{kv}" for rno, kv in picked]
        return head_note + "\n" + "\n".join(body_lines)

    @staticmethod
    def _format_loc_citation(ev: dict[str, Any]) -> str:
        locs = ev.get("locators") or []
        loc_s = ""
        if locs:
            l0 = locs[0]
            if l0.get("sheet"):
                loc_s = f"工作表「{l0['sheet']}」{l0.get('cell_range') or ''}".strip()
            elif l0.get("slide_no"):
                pages = sorted({int(x["slide_no"]) for x in locs if x.get("slide_no")})
                loc_s = f"幻灯片第 {pages[0]}–{pages[-1]} 页" if len(pages) > 1 else f"幻灯片第 {pages[0]} 页"
            elif l0.get("page") and ev.get("file_type") not in ("md", "markdown", "html", "htm"):
                pages = sorted({int(x["page"]) for x in locs if x.get("page")})
                loc_s = f"第 {pages[0]}–{pages[-1]} 页" if len(pages) > 1 else f"第 {pages[0]} 页"
        hp = " > ".join(ev.get("heading_path") or [])
        proj_tag = f"项目：{'/'.join(ev['projects'])}" if ev.get("projects") else ""
        bits = [x for x in [proj_tag, f"《{ev['doc_title']}》（{ev['file_type'].upper()}）"] if x]
        if hp:
            bits.append(f"章节：{hp}")
        if loc_s:
            bits.append(loc_s)
        if ev.get("matched_rows"):
            bits.append(f"命中表格第 {'、'.join(map(str, ev['matched_rows']))} 行")
        return "｜".join(bits)

    @staticmethod
    def _build_markdown_header(
        *,
        epistemic_status: str,
        active_project_names: list[str],
        filter_fallback: bool,
        doc_filter: str | None,
        kb_docs: list[str],
        subquery_stats: list[dict[str, Any]],
    ) -> str:
        header_lines: list[str] = []
        if active_project_names:
            header_lines.append(f"[检索项目隔离范围] 仅检索项目：{'、'.join(f'「{n}」' for n in active_project_names)}")
        else:
            header_lines.append("[检索项目范围] 全部项目（全库检索）")
        if filter_fallback and doc_filter:
            header_lines.append(
                f"[范围过滤提示] 未找到标题/文件名匹配 `{doc_filter}` 的文档，已自动回退为全库检索。当前库内文档：{'、'.join(kb_docs[:20])}"
            )

        if epistemic_status == "LOW_WITH_CLUES":
            header_lines.append(
                "[⚠️ 检索置信度告警：LOW_WITH_CLUES（低置信线索）]\n"
                "当前查询未通过高置信相关性校准。下方仍为你保留了最相近的候选片段供甄别：\n"
                "1) 请严格审读片段是否确实包含所问事实，切勿将相近实体的无关数值张冠李戴；\n"
                "2) 若确认下方线索不足以作答，你可参考【当前库内已索引文档】最多换用同义词/专业术语补搜 1 次；若仍无确切依据，请明确告知用户当前知识库未记载该信息。\n"
                f"【当前库内已索引文档（共 {len(kb_docs)} 份）】：{'、'.join(kb_docs[:25]) or '（空）'}"
            )
        elif epistemic_status == "CONFLICT":
            header_lines.append(
                "[检索状态：CONFLICT（多份文档高相关并存）] 检测到多份不同文档均包含高相关内容，请核对各文档标题与版本背景并向用户分列说明，勿单边覆盖。"
            )
        elif epistemic_status == "HIGH":
            header_lines.append(
                "[检索状态：HIGH（高置信确切命中）] 证据充分，请基于下方还原后的证据作答，并在关键结论与数字后附上《文档名》及页码/行号引用。"
            )
        else:
            header_lines.append(
                "[检索状态：MEDIUM（中等置信证据）] 已返回相关上下文；若发现仍缺少局部限定条件，可调整 keywords 补充检索一次。"
            )

        if len(subquery_stats) > 1:
            sq_line = "；".join(
                f"子查询#{s['index']}({s['confidence'].upper()}{'·疑似无依据' if s['abstained'] else ''})"
                for s in subquery_stats
            )
            header_lines.append(f"[子查询覆盖概况] {sq_line}")

        return "\n".join(header_lines)

    def _format_single_evidence_block(self, ev: dict[str, Any]) -> str:
        cite = self._format_loc_citation(ev)
        fid_map = {
            "native_exact": "原生结构解析（精确）",
            "layout_parsed": "版面解析",
            "vlm_estimated": "⚠️ 视觉模型估读表格/图像（关键数值建议核对原图并在回答中注明模型估读）",
        }
        fid_str = fid_map.get(ev["source_fidelity"], ev["source_fidelity"])
        if ev.get("publish_state") == "needs_review":
            fid_str += "｜⚠️ 文档解析完整度待复核"
        img_note = f"\n- **原图本地路径**：`{ev['original_image_path']}`" if ev.get("original_image_path") else ""
        restore_note = f"｜还原方式：{ev['restoration_mode']}" if ev["restoration_mode"] != "chunk_complete" else ""

        return (
            f"### [证据 {ev['evidence_no']} | 置信度: {ev['confidence'].upper()} | 对应子查询: #{ev['subquery_index']}]\n"
            f"- **出处引用**：{cite}\n"
            f"- **数据保真度**：{fid_str}{restore_note}{img_note}\n\n"
            f"{ev['content']}"
        )

    def _format_agent_markdown(
        self,
        *,
        epistemic_status: str,
        active_project_names: list[str],
        filter_fallback: bool,
        doc_filter: str | None,
        kb_docs: list[str],
        subquery_stats: list[dict[str, Any]],
        evidences: list[dict[str, Any]],
    ) -> str:
        blocks: list[str] = [
            self._build_markdown_header(
                epistemic_status=epistemic_status,
                active_project_names=active_project_names,
                filter_fallback=filter_fallback,
                doc_filter=doc_filter,
                kb_docs=kb_docs,
                subquery_stats=subquery_stats,
            )
        ]
        for ev in evidences:
            blocks.append(self._format_single_evidence_block(ev))
        return "\n\n---\n\n".join(blocks)
