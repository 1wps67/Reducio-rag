"""本地索引存储与项目级分区内存加速快照：
  1. SQLite WAL 源记录持久化（自动迁移补齐 project_ids_json）；
  2. 全局快照（_global_snap，未指定项目时检索全库）+ 按项目独立编译的分区快照（_project_snaps[pid]，独立计算 BM25F IDF、字段平均长度、稠密子矩阵与 DocTree 邻接图，实现 100% 检索与排序统计隔离）；
  3. 上传后修改文档所属项目（M:N）仅更新元数据并重编内存分区（< 15ms，零向量重编码）。
"""
from __future__ import annotations

import collections
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from ..core.chunker import CHUNKER_VERSION
from ..settings import KB_ROOT
from .tokenize import tokenize_search

BM25F_WEIGHTS: dict[str, float] = {
    "doc_title": 0.5,
    "heading": 2.2,
    "salient": 2.4,
    "caption": 1.8,
    "table_kv": 1.4,
    "body": 1.0,
    "ocr": 0.8,
}
BM25F_B: dict[str, float] = {
    "doc_title": 0.30,
    "heading": 0.30,
    "salient": 0.30,
    "caption": 0.40,
    "table_kv": 0.50,
    "body": 0.75,
    "ocr": 0.50,
}
BM25F_K1 = 1.2
SCHEMA_VER = "reducio-index/2.1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _CompiledSnapshot:
    """不可变内存检索快照（既可代表全库，也可代表某个独立隔离的项目分区）。"""

    def __init__(
        self,
        records: list[dict[str, Any]],
        bm25_postings: dict[str, tuple[np.ndarray, np.ndarray]],
        bm25_idf: dict[str, float],
        neural_postings: dict[str, tuple[np.ndarray, np.ndarray]],
        dense_whole: np.ndarray,
        semantic_mask: np.ndarray,
        dense_sub: np.ndarray,
        sub_owners: np.ndarray,
        adj_split: list[list[int]],
        adj_sec: list[list[int]],
    ):
        self.records = records
        self.N = len(records)
        self.doc_count = len({r["doc_id"] for r in records})
        self.semantic_chunks = int(semantic_mask.sum()) if len(semantic_mask) else 0
        self.vid_to_idx = {r["chunk_vid"]: i for i, r in enumerate(records)}
        self.bm25_postings = bm25_postings
        self.bm25_idf = bm25_idf
        self.neural_postings = neural_postings
        self.dense_whole = dense_whole
        self.semantic_mask = semantic_mask
        self.dense_sub = dense_sub
        self.sub_owners = sub_owners
        self.adj_split = adj_split
        self.adj_sec = adj_sec


def _empty_snapshot() -> _CompiledSnapshot:
    return _CompiledSnapshot(
        records=[],
        bm25_postings={},
        bm25_idf={},
        neural_postings={},
        dense_whole=np.zeros((0, 1024), dtype=np.float32),
        semantic_mask=np.zeros(0, dtype=bool),
        dense_sub=np.zeros((0, 1024), dtype=np.float32),
        sub_owners=np.zeros(0, dtype=np.int32),
        adj_split=[],
        adj_sec=[],
    )


class IndexStore:
    def __init__(self, index_dir: Path, embedder=None, userdict_path: Path | None = None):
        self.index_dir = Path(index_dir)
        self.vec_dir = self.index_dir / "vec"
        self.cache_dir = self.index_dir / "emb_cache"
        self.db_path = self.index_dir / "records.sqlite"
        self.manifest_path = self.index_dir / "manifest.json"
        self.report_path = self.index_dir / "index_report.json"
        for p in (self.index_dir, self.vec_dir, self.cache_dir):
            p.mkdir(parents=True, exist_ok=True)

        self.embedder = embedder
        self.userdict_path = userdict_path or (KB_ROOT / "config" / "userdict.txt")
        self._lock = threading.RLock()
        self._init_db()
        self._raw_items: list[dict[str, Any]] = []
        self._snap: _CompiledSnapshot = _empty_snapshot()
        self._project_snaps: dict[str, _CompiledSnapshot] = {}
        self._multi_snap_cache: dict[tuple[str, ...], _CompiledSnapshot] = {}
        self._reload_and_compile()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=NORMAL;")
        return c

    def _init_db(self):
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS records (
                    chunk_vid TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    ord INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    has_semantic INTEGER NOT NULL DEFAULT 0,
                    project_ids_json TEXT NOT NULL DEFAULT '["default"]',
                    record_json TEXT NOT NULL,
                    sparse_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_records_doc ON records(doc_id);
                CREATE TABLE IF NOT EXISTS rerank_cache (
                    cache_key TEXT PRIMARY KEY,
                    scores_json TEXT NOT NULL,
                    created_ts REAL NOT NULL
                );
                """
            )
            cols = {r["name"] for r in c.execute("PRAGMA table_info(records)").fetchall()}
            if "project_ids_json" not in cols:
                c.execute('ALTER TABLE records ADD COLUMN project_ids_json TEXT NOT NULL DEFAULT \'["default"]\'')

    # ---------------------------------------------------------------- 向量内容级缓存（跨版本、跨项目复用）
    def _cache_file(self, content_hash: str) -> Path:
        mid = getattr(self.embedder, "model_id", "none")
        safe = "".join(ch if ch.isalnum() else "_" for ch in mid)
        return self.cache_dir / f"{safe}__{content_hash}.npz"

    def _encode_with_cache(self, records: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, float]], list[np.ndarray], bool, int]:
        N = len(records)
        if not self.embedder or not self.embedder.is_ready():
            return (
                np.zeros((N, 1024), dtype=np.float32),
                [{} for _ in range(N)],
                [np.zeros((0, 1024), dtype=np.float32) for _ in range(N)],
                False,
                0,
            )

        whole_vecs = np.zeros((N, 1024), dtype=np.float32)
        sparse_list: list[dict[str, float]] = [{} for _ in range(N)]
        sub_per_rec: list[np.ndarray] = [np.zeros((0, 1024), dtype=np.float32) for _ in range(N)]

        miss_indices: list[int] = []
        cache_hits = 0
        for i, r in enumerate(records):
            sub_sig = hashlib.sha1("\n".join(r.get("sub_passages") or []).encode()).hexdigest()[:10]
            ck = f"{r['content_hash']}_{sub_sig}"
            cf = self._cache_file(ck)
            if cf.is_file():
                try:
                    z = np.load(cf, allow_pickle=False)
                    whole_vecs[i] = z["whole"].astype(np.float32)
                    sparse_list[i] = json.loads(str(z["sparse_json"]))
                    sub_per_rec[i] = z["sub"].astype(np.float32)
                    cache_hits += 1
                    continue
                except Exception:  # noqa: BLE001
                    cf.unlink(missing_ok=True)
            miss_indices.append(i)

        if miss_indices:
            miss_texts = [records[i]["dense_text"] for i in miss_indices]
            vd, vs = self.embedder.encode_documents(miss_texts)
            flat_subs: list[str] = []
            sub_slices: list[tuple[int, int]] = []
            for idx_m in miss_indices:
                sps = records[idx_m].get("sub_passages") or []
                s0 = len(flat_subs)
                flat_subs.extend(sps)
                sub_slices.append((s0, len(flat_subs)))

            flat_sub_vecs = self.embedder.encode_sub_passages(flat_subs) if flat_subs else np.zeros((0, 1024), dtype=np.float32)

            for k, rec_i in enumerate(miss_indices):
                whole_vecs[rec_i] = vd[k]
                sparse_list[rec_i] = vs[k]
                lo, hi = sub_slices[k]
                sv = flat_sub_vecs[lo:hi] if hi > lo else np.zeros((0, 1024), dtype=np.float32)
                sub_per_rec[rec_i] = sv
                r = records[rec_i]
                sub_sig = hashlib.sha1("\n".join(r.get("sub_passages") or []).encode()).hexdigest()[:10]
                cf = self._cache_file(f"{r['content_hash']}_{sub_sig}")
                np.savez(
                    cf,
                    whole=vd[k].astype(np.float16),
                    sub=sv.astype(np.float16),
                    sparse_json=np.array(json.dumps(vs[k], ensure_ascii=False)),
                )

        return whole_vecs, sparse_list, sub_per_rec, True, cache_hits

    # ---------------------------------------------------------------- 增删、秒级改项目与分区编译
    def upsert_doc(
        self,
        doc_id: str,
        version: str,
        records: list[dict[str, Any]],
        project_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        vids = [r["chunk_vid"] for r in records]
        if len(vids) != len(set(vids)):
            raise ValueError(f"文档 {doc_id} 存在重复的 chunk_vid，拒绝写入索引")

        pids = list(dict.fromkeys(p.strip() for p in (project_ids or ["default"]) if p and p.strip())) or ["default"]
        pids_json = json.dumps(pids, ensure_ascii=False)
        for r in records:
            r["project_ids"] = pids

        whole_vecs, sparse_list, sub_per_rec, sem_ok, cache_hits = self._encode_with_cache(records)

        with self._lock:
            vec_file = self.vec_dir / f"{doc_id}.npz"
            if sem_ok and records:
                sub_cat = (
                    np.concatenate([s for s in sub_per_rec if len(s) > 0], axis=0).astype(np.float16)
                    if any(len(s) > 0 for s in sub_per_rec)
                    else np.zeros((0, 1024), dtype=np.float16)
                )
                sub_counts = np.array([len(s) for s in sub_per_rec], dtype=np.int32)
                np.savez(
                    vec_file,
                    version=np.array(version),
                    vids=np.array(vids),
                    whole=whole_vecs.astype(np.float16),
                    sub=sub_cat,
                    sub_counts=sub_counts,
                )
            else:
                vec_file.unlink(missing_ok=True)

            now_s = _utc_now()
            with self._conn() as c:
                c.execute("DELETE FROM records WHERE doc_id=?", (doc_id,))
                c.executemany(
                    "INSERT INTO records(chunk_vid, doc_id, version, ord, content_hash, has_semantic, project_ids_json, record_json, sparse_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            r["chunk_vid"],
                            doc_id,
                            version,
                            int(r["order"]),
                            r["content_hash"],
                            1 if sem_ok else 0,
                            pids_json,
                            json.dumps(r, ensure_ascii=False),
                            json.dumps(sparse_list[i], ensure_ascii=False),
                            now_s,
                        )
                        for i, r in enumerate(records)
                    ],
                )

            self._reload_and_compile()
            self._write_manifest()

        return {
            "doc_id": doc_id,
            "version": version,
            "chunks": len(records),
            "project_ids": pids,
            "semantic_ready": sem_ok,
            "cache_hits": cache_hits,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def update_doc_projects(self, doc_id: str, project_ids: list[str] | None):
        """上传后秒级修改文档挂载的项目集合（M:N），仅更新记录元数据并重编内存分区，零模型调用。"""
        pids = list(dict.fromkeys(p.strip() for p in (project_ids or ["default"]) if p and p.strip())) or ["default"]
        pids_json = json.dumps(pids, ensure_ascii=False)
        now_s = _utc_now()
        with self._lock:
            with self._conn() as c:
                rows = c.execute("SELECT chunk_vid, record_json FROM records WHERE doc_id=?", (doc_id,)).fetchall()
                if not rows:
                    return
                updates = []
                for r in rows:
                    rec = json.loads(r["record_json"])
                    rec["project_ids"] = pids
                    updates.append((pids_json, json.dumps(rec, ensure_ascii=False), now_s, r["chunk_vid"]))
                c.executemany(
                    "UPDATE records SET project_ids_json=?, record_json=?, updated_at=? WHERE chunk_vid=?",
                    updates,
                )
            # 直接更新内存缓存的 _raw_items 并重编各项目快照，甚至无需重读磁盘 .npz 向量文件！
            for item in self._raw_items:
                if item["record"]["doc_id"] == doc_id:
                    item["project_ids"] = pids
                    item["record"]["project_ids"] = pids
            self._recompile_from_raw_items()
            self._write_manifest()

    def remove_doc(self, doc_id: str):
        with self._lock:
            with self._conn() as c:
                c.execute("DELETE FROM records WHERE doc_id=?", (doc_id,))
            (self.vec_dir / f"{doc_id}.npz").unlink(missing_ok=True)
            self._reload_and_compile()
            self._write_manifest()

    def _compile_subset(self, subset: list[dict[str, Any]]) -> _CompiledSnapshot:
        """从指定记录子集独立编译完整的 BM25F IDF、稠密矩阵、神经稀疏倒排与 DocTree 邻接图。"""
        if not subset:
            return _empty_snapshot()

        N = len(subset)
        records = [x["record"] for x in subset]
        dense_whole = np.ascontiguousarray(np.stack([x["whole_vec"] for x in subset], axis=0), dtype=np.float32)
        sem_mask = np.array([x["sem_ok"] for x in subset], dtype=bool)

        sub_vecs_all: list[np.ndarray] = []
        sub_owners_all: list[int] = []
        for local_i, x in enumerate(subset):
            sv = x["sub_vecs"]
            if len(sv) > 0:
                sub_vecs_all.append(sv)
                sub_owners_all.extend([local_i] * len(sv))
        dense_sub = (
            np.ascontiguousarray(np.concatenate(sub_vecs_all, axis=0), dtype=np.float32)
            if sub_vecs_all
            else np.zeros((0, 1024), dtype=np.float32)
        )
        sub_owners = np.array(sub_owners_all, dtype=np.int32)

        # 独立计算本分区专属的字段长度均值与 IDF（彻底杜绝其他项目高频词污染本分区排序！）
        lens = {f: np.zeros(N, dtype=np.float32) for f in BM25F_WEIGHTS}
        df = collections.Counter()
        for i, x in enumerate(subset):
            tf_d = x["tf_by_field"]
            seen_t = set()
            for f in BM25F_WEIGHTS:
                lens[f][i] = x["len_by_field"][f]
                seen_t.update(tf_d[f].keys())
            df.update(seen_t)

        avg_len = {f: float(lens[f].mean()) or 1.0 for f in BM25F_WEIGHTS}
        bm25_idf = {t: math.log(1.0 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        raw_bm25: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
        for i, x in enumerate(subset):
            tf_d = x["tf_by_field"]
            terms_i = set(t for f in BM25F_WEIGHTS for t in tf_d[f])
            for t in terms_i:
                tf_tilde = 0.0
                for f, w in BM25F_WEIGHTS.items():
                    c_tf = tf_d[f].get(t, 0)
                    if c_tf:
                        bf = BM25F_B[f]
                        tf_tilde += w * (c_tf / (1.0 - bf + bf * (float(lens[f][i]) / avg_len[f])))
                score_td = bm25_idf[t] * tf_tilde * (BM25F_K1 + 1.0) / (tf_tilde + BM25F_K1)
                raw_bm25[t].append((i, score_td))

        bm25_postings = {
            t: (
                np.array([p[0] for p in plist], dtype=np.int32),
                np.array([p[1] for p in plist], dtype=np.float32),
            )
            for t, plist in raw_bm25.items()
        }

        raw_neural: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
        for i, x in enumerate(subset):
            if not x["sem_ok"]:
                continue
            for tid_s, w in x["sparse_dict"].items():
                if w > 0.02:
                    raw_neural[tid_s].append((i, float(w)))
        neural_postings = {
            t: (
                np.array([p[0] for p in plist], dtype=np.int32),
                np.array([p[1] for p in plist], dtype=np.float32),
            )
            for t, plist in raw_neural.items()
        }

        vid_to_idx = {r["chunk_vid"]: i for i, r in enumerate(records)}
        adj_split: list[list[int]] = [[] for _ in range(N)]
        adj_sec: list[list[int]] = [[] for _ in range(N)]
        by_tbl_node: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
        by_sec_id: dict[tuple[str, str], list[int]] = collections.defaultdict(list)

        for i, r in enumerate(records):
            for nv in (r.get("prev_vid"), r.get("next_vid")):
                if nv and nv in vid_to_idx:
                    adj_split[i].append(vid_to_idx[nv])
            for tb in r.get("tables") or []:
                if tb.get("node_id"):
                    by_tbl_node[(r["doc_id"], tb["node_id"])].append(i)
            if r.get("section_id"):
                by_sec_id[(r["doc_id"], r["section_id"])].append(i)

        for idxs in by_tbl_node.values():
            if 1 < len(idxs) <= 8:
                for a in idxs:
                    for b in idxs:
                        if a != b and b not in adj_split[a]:
                            adj_split[a].append(b)
        for idxs in by_sec_id.values():
            if 1 < len(idxs) <= 6:
                for a in idxs:
                    for b in idxs:
                        if a != b and b not in adj_split[a]:
                            adj_sec[a].append(b)

        return _CompiledSnapshot(
            records=records,
            bm25_postings=bm25_postings,
            bm25_idf=bm25_idf,
            neural_postings=neural_postings,
            dense_whole=dense_whole,
            semantic_mask=sem_mask,
            dense_sub=dense_sub,
            sub_owners=sub_owners,
            adj_split=adj_split,
            adj_sec=adj_sec,
        )

    def _reload_and_compile(self):
        with self._conn() as c:
            rows = c.execute(
                "SELECT chunk_vid, doc_id, has_semantic, project_ids_json, record_json, sparse_json FROM records ORDER BY doc_id, ord"
            ).fetchall()

        if not rows:
            self._raw_items = []
            self._snap = _empty_snapshot()
            self._project_snaps = {}
            self._multi_snap_cache = {}
            return

        # 一次性按 doc_id 读取磁盘 .npz 向量分片并预分词，随后全库与各项目分区共享这份内存原料
        vec_by_doc: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        doc_ids_seen = {r["doc_id"] for r in rows}
        for doc_id in doc_ids_seen:
            vf = self.vec_dir / f"{doc_id}.npz"
            if not vf.is_file():
                continue
            try:
                z = np.load(vf, allow_pickle=False)
                vids_saved = [str(x) for x in z["vids"].tolist()]
                whole_f32 = z["whole"].astype(np.float32)
                sub_f32 = z["sub"].astype(np.float32)
                sub_counts = z["sub_counts"].astype(np.int32)
                offsets = np.zeros(len(sub_counts) + 1, dtype=np.int32)
                np.cumsum(sub_counts, out=offsets[1:])
                d_map = {}
                for pos, vid in enumerate(vids_saved):
                    if pos < len(whole_f32):
                        lo, hi = int(offsets[pos]), int(offsets[pos + 1])
                        sv = sub_f32[lo:hi] if hi > lo else np.zeros((0, 1024), dtype=np.float32)
                        d_map[vid] = (whole_f32[pos], sv)
                vec_by_doc[doc_id] = d_map
            except Exception:  # noqa: BLE001
                continue

        raw_items: list[dict[str, Any]] = []
        for r in rows:
            rec = json.loads(r["record_json"])
            try:
                pids = json.loads(r["project_ids_json"] or '["default"]')
                if not isinstance(pids, list) or not pids:
                    pids = ["default"]
            except Exception:  # noqa: BLE001
                pids = ["default"]
            rec["project_ids"] = pids

            vid = rec["chunk_vid"]
            v_pair = (vec_by_doc.get(rec["doc_id"]) or {}).get(vid)
            if v_pair is not None:
                whole_v, sub_v = v_pair
                sem_ok = True
            else:
                whole_v = np.zeros(1024, dtype=np.float32)
                sub_v = np.zeros((0, 1024), dtype=np.float32)
                sem_ok = False

            fdict = rec.get("fields") or {}
            tf_by_f = {}
            len_by_f = {}
            for f in BM25F_WEIGHTS:
                ts = tokenize_search(fdict.get(f, ""), self.userdict_path)
                len_by_f[f] = len(ts)
                tf_by_f[f] = collections.Counter(ts)

            raw_items.append({
                "record": rec,
                "project_ids": pids,
                "whole_vec": whole_v,
                "sub_vecs": sub_v,
                "sem_ok": sem_ok,
                "sparse_dict": json.loads(r["sparse_json"] or "{}"),
                "tf_by_field": tf_by_f,
                "len_by_field": len_by_f,
            })

        self._raw_items = raw_items
        self._recompile_from_raw_items()

    def _recompile_from_raw_items(self):
        self._snap = self._compile_subset(self._raw_items)
        by_proj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in self._raw_items:
            for pid in item["project_ids"]:
                by_proj[pid].append(item)
        self._project_snaps = {pid: self._compile_subset(items) for pid, items in by_proj.items()}
        self._multi_snap_cache = {}

    def snapshot_for_projects(self, project_ids: list[str] | None = None) -> _CompiledSnapshot:
        """获取指定项目集合对应的隔离快照；project_ids 为 None 或空时返回全库快照。"""
        if not project_ids:
            return self._snap
        uniq = tuple(sorted(set(p for p in project_ids if p)))
        if not uniq:
            return self._snap
        if len(uniq) == 1:
            return self._project_snaps.get(uniq[0], _empty_snapshot())
        with self._lock:
            cached = self._multi_snap_cache.get(uniq)
            if cached is not None:
                return cached
            pset = set(uniq)
            subset = [x for x in self._raw_items if pset.intersection(x["project_ids"])]
            compiled = self._compile_subset(subset)
            if len(self._multi_snap_cache) > 32:
                self._multi_snap_cache.clear()
            self._multi_snap_cache[uniq] = compiled
            return compiled

    def _index_version_hash(self, snap: _CompiledSnapshot) -> str:
        mid = getattr(self.embedder, "model_id", "none")
        sig = json.dumps(
            {
                "schema": SCHEMA_VER,
                "chunker": CHUNKER_VERSION,
                "embed_model": mid,
                "weights": BM25F_WEIGHTS,
                "b": BM25F_B,
                "n_chunks": snap.N,
                "projects": sorted(self._project_snaps.keys()),
            },
            sort_keys=True,
        )
        return hashlib.sha1(sig.encode()).hexdigest()[:12]

    def _write_manifest(self):
        snap = self._snap
        docs_meta: dict[str, dict[str, Any]] = {}
        for i, r in enumerate(snap.records):
            d = docs_meta.setdefault(
                r["doc_id"],
                {"version": r["version"], "project_ids": r.get("project_ids") or ["default"], "chunks": 0, "semantic_chunks": 0},
            )
            d["chunks"] += 1
            d["semantic_chunks"] += int(snap.semantic_mask[i])
        manifest = {
            "index_version": self._index_version_hash(snap),
            "schema_version": SCHEMA_VER,
            "chunker_version": CHUNKER_VERSION,
            "embed_model": getattr(self.embedder, "model_id", "none"),
            "updated_at": _utc_now(),
            "total_docs": len(docs_meta),
            "total_chunks": snap.N,
            "semantic_chunks": int(snap.semantic_mask.sum()),
            "sub_vectors": int(len(snap.dense_sub)),
            "project_partitions": {pid: ps.N for pid, ps in self._project_snaps.items()},
            "docs": docs_meta,
        }
        self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- 查询原语与状态自检
    @property
    def snapshot(self) -> _CompiledSnapshot:
        return self._snap

    def get_record(self, idx: int) -> dict[str, Any]:
        return self._snap.records[idx]

    def search_bm25f(
        self,
        query: str,
        top_k: int = 100,
        allowed_mask: np.ndarray | None = None,
        snap: _CompiledSnapshot | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        target_snap = snap if snap is not None else self._snap
        if target_snap.N == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), 0.0
        q_terms = list(dict.fromkeys(tokenize_search(query, self.userdict_path)))
        if not q_terms:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), 0.0

        acc = np.zeros(target_snap.N, dtype=np.float32)
        tot_idf = sum(max(0.1, target_snap.bm25_idf.get(t, 2.5)) for t in q_terms)
        hit_idf = 0.0
        for t in q_terms:
            post = target_snap.bm25_postings.get(t)
            if post is not None:
                acc[post[0]] += post[1]
                hit_idf += max(0.1, target_snap.bm25_idf.get(t, 0.0))
        if allowed_mask is not None:
            acc *= allowed_mask

        nz = np.flatnonzero(acc > 0)
        if len(nz) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), 0.0
        if len(nz) > top_k:
            sub = acc[nz]
            part = np.argpartition(-sub, top_k)[:top_k]
            cand = nz[part]
            top_idx = cand[np.argsort(-acc[cand])]
        else:
            top_idx = nz[np.argsort(-acc[nz])]
        return top_idx, acc[top_idx], hit_idf / max(1e-6, tot_idf)

    def get_rerank_cache(self, key: str, ttl_s: float = 86400.0) -> dict[str, float] | None:
        with self._conn() as c:
            row = c.execute("SELECT scores_json, created_ts FROM rerank_cache WHERE cache_key=?", (key,)).fetchone()
        if not row or (time.time() - float(row["created_ts"])) > ttl_s:
            return None
        return json.loads(row["scores_json"])

    def put_rerank_cache(self, key: str, scores: dict[str, float]):
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO rerank_cache(cache_key, scores_json, created_ts) VALUES (?, ?, ?)",
                (key, json.dumps(scores, ensure_ascii=False), time.time()),
            )

    def status(self) -> dict[str, Any]:
        snap = self._snap
        emb_ready = bool(self.embedder and self.embedder.is_ready())
        return {
            "index_version": self._index_version_hash(snap),
            "chunker_version": CHUNKER_VERSION,
            "indexed_docs": snap.doc_count,
            "indexed_chunks": snap.N,
            "semantic_chunks": snap.semantic_chunks,
            "sub_vectors": int(len(snap.dense_sub)),
            "project_partitions": {pid: ps.N for pid, ps in self._project_snaps.items()},
            "project_stats": {
                pid: {
                    "indexed_docs": ps.doc_count,
                    "indexed_chunks": ps.N,
                    "semantic_chunks": ps.semantic_chunks,
                    "semantic_complete": ps.N > 0 and ps.semantic_chunks == ps.N,
                }
                for pid, ps in self._project_snaps.items()
            },
            "embed_model": getattr(self.embedder, "model_id", "none"),
            "embed_model_ready": emb_ready,
            "semantic_complete": snap.N > 0 and snap.semantic_chunks == snap.N,
        }

    def self_check(self) -> dict[str, Any]:
        snap = self._snap
        vids = [r["chunk_vid"] for r in snap.records]
        unique_vid = len(vids) == len(set(vids))

        sem_indices = np.flatnonzero(snap.semantic_mask)
        if len(sem_indices) > 0:
            norms = np.linalg.norm(snap.dense_whole[sem_indices], axis=1)
            norm_ok = bool(np.all((norms >= 0.98) & (norms <= 1.02)))
        else:
            norm_ok = True

        vec_files_docs = {p.stem for p in self.vec_dir.glob("*.npz")}
        active_docs = {r["doc_id"] for r in snap.records}
        no_orphan = len(vec_files_docs - active_docs) == 0

        acl_ok = all(isinstance(r.get("acl"), dict) for r in snap.records)
        tbl_ok = all(
            all(len(tb.get("row_items") or []) > 0 for tb in (r.get("tables") or []) if (tb.get("n_total_rows") or 0) > 0)
            for r in snap.records
        )

        sample_step = max(1, snap.N // 15) if snap.N else 1
        sample_idxs = list(range(0, snap.N, sample_step))[:15]
        self_hits = 0
        for idx in sample_idxs:
            q_probe = (snap.records[idx]["index_body"] or snap.records[idx]["doc_title"])[:120]
            top, _, _ = self.search_bm25f(q_probe, top_k=5)
            if idx in top[:3]:
                self_hits += 1
        self_ret_ok = True if not sample_idxs else (self_hits / len(sample_idxs) >= 0.90)

        model_ok = bool(self.embedder.sanity_ok()) if (self.embedder and self.embedder.is_ready()) else True
        vec_align = len(snap.dense_whole) == snap.N and len(snap.semantic_mask) == snap.N

        checks = {
            "unique_vid": unique_vid,
            "vector_alignment": vec_align,
            "vector_norm_valid": norm_ok,
            "table_kv_complete": tbl_ok,
            "acl_present": acl_ok,
            "no_orphan_deleted": no_orphan,
            "self_retrieval_top3": self_ret_ok,
            "model_sanity": model_ok,
        }
        report = {
            "ok": all(checks.values()),
            "checked_at": _utc_now(),
            "total_chunks": snap.N,
            "semantic_chunks": int(snap.semantic_mask.sum()),
            "checks": checks,
        }
        self.report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
