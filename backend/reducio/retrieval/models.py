"""本地纯 CPU ONNX 模型管理（BGE-M3 单次前向三模态编码器 + mMiniLM 架构自适应轻量交叉重排器）。

设计约束与跨平台工程防线：
  1. 强制固定 providers=['CPUExecutionProvider']，不依赖 GPU / CUDA / MPS，三端（macOS / Linux / Windows）一致；
  2. 按 CPU 指令集（arm64/aarch64 vs x86_64/AMD64）自动匹配最优量化图，彻底规避 x86 AVX2 上有符号 S8S8 算子饱和失真；
  3. 内置零 PyTorch 依赖的 sparse_linear.pt 精确解包器，Linux / Windows 环境无需安装数 GB 的 torch 即可生成 heads.npz；
  4. 模型加载时自动执行量化健全性自检（同义句余弦 > 0.60 且无关句余弦 < 0.42），损坏模型拒绝上线并自动回退稀疏检索。
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import pickle
import platform
import threading
import zipfile

import numpy as np

from ..settings import AUTO_DOWNLOAD_MODELS, KB_ROOT, MODEL_DIR

_SPECIAL_TOKEN_IDS = {0, 1, 2, 3}  # XLM-RoBERTa: <s>, <pad>, </s>, <unk>


def _is_arm64_arch(machine: str | None = None) -> bool:
    m = (machine or platform.machine() or "").strip().lower()
    return m in ("arm64", "aarch64")


def _preferred_bgem3_onnx(machine: str | None = None) -> str:
    """ARM64 使用 model_int8.onnx；x86_64 使用无激活饱和失真的 model_uint8.onnx。"""
    return "onnx/model_int8.onnx" if _is_arm64_arch(machine) else "onnx/model_uint8.onnx"


def _preferred_minilm_onnx(machine: str | None = None) -> str:
    """ARM64 使用 model_qint8_arm64.onnx；x86_64 使用官方 AVX2 量化图 model_quint8_avx2.onnx。"""
    return "onnx/model_qint8_arm64.onnx" if _is_arm64_arch(machine) else "onnx/model_quint8_avx2.onnx"


def _load_torch_zip_tensors_pure_python(pt_path: Path) -> dict[str, np.ndarray]:
    """无需安装 PyTorch，直接从标准 torch.save ZIP 归档中安全还原浮点权重张量。"""
    with zipfile.ZipFile(pt_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]

        class _StorageView:
            def __init__(self, key: str, dtype_cls, count: int):
                raw = zf.read(f"{prefix}data/{key}")
                self.arr = np.frombuffer(raw, dtype=dtype_cls, count=count).copy()

        def _rebuild_tensor_v2(storage: _StorageView, storage_offset: int, size: tuple, _stride: tuple, *_rest):
            total = int(np.prod(size)) if size else 1
            return storage.arr[storage_offset : storage_offset + total].reshape(size)

        class _RestrictedTorchUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch":
                    dtype_map = {
                        "FloatStorage": np.float32,
                        "HalfStorage": np.float16,
                        "DoubleStorage": np.float64,
                        "LongStorage": np.int64,
                        "IntStorage": np.int32,
                    }
                    if name in dtype_map:
                        return dtype_map[name]
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                # 兼容离线单测合成的本地 Storage 占位类型
                if name.endswith("FloatStorage"):
                    return np.float32
                raise pickle.UnpicklingError(f"禁止反序列化非预期类型：{module}.{name}")

            def persistent_load(self, pid):
                _, dtype_cls, key, _loc, count = pid
                if not isinstance(dtype_cls, type) or not issubclass(dtype_cls, np.generic):
                    dtype_cls = np.float32
                return _StorageView(str(key), dtype_cls, int(count))

        return dict(_RestrictedTorchUnpickler(io.BytesIO(zf.read(pkl_name))).load())


def _candidate_model_roots() -> list[Path]:
    roots = [MODEL_DIR, KB_ROOT / "models"]
    out: list[Path] = []
    seen = set()
    for r in roots:
        p = r.expanduser()
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def _find_existing_subdir(sub: str, required_files: tuple[str, ...]) -> Path | None:
    for root in _candidate_model_roots():
        cand = root / sub
        if all((cand / f).is_file() for f in required_files):
            return cand
    return None


def _writable_model_root() -> Path:
    for root in (MODEL_DIR, KB_ROOT / "models"):
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return root
        except OSError:
            continue
    return KB_ROOT / "models"


def _make_ort_session(onnx_path: Path, threads: int = 8):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(threads, os.cpu_count() or 8))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])


class BGEM3TriModalEmbedder:
    """BGE-M3 (ONNX 8-bit) 单次前向同时导出 1024d CLS 稠密向量与 Learned Sparse 词项权重。"""

    model_id = "bge-m3-int8-v1"

    def __init__(self, model_dir: Path | None = None, auto_download: bool | None = None):
        self._explicit_dir = model_dir
        self._auto_dl = AUTO_DOWNLOAD_MODELS if auto_download is None else auto_download
        self._lock = threading.RLock()
        self._sess = None
        self._tok = None
        self._onnx_path: Path | None = None
        self._sp_w: np.ndarray | None = None
        self._sp_b: np.ndarray | None = None
        self._sanity_passed = False
        self._load_error = ""

    @staticmethod
    def _candidate_onnx_relpaths() -> tuple[str, ...]:
        pref = _preferred_bgem3_onnx()
        fallbacks = ("onnx/model_int8.onnx", "onnx/model_uint8.onnx", "onnx/model_quantized.onnx")
        return tuple(dict.fromkeys((pref, *fallbacks)))

    def _resolve_existing_dir(self) -> tuple[Path, Path] | None:
        onnx_cands = self._candidate_onnx_relpaths()
        roots = [self._explicit_dir] if self._explicit_dir else [r / "bge-m3" for r in _candidate_model_roots()]
        for cand_dir in roots:
            if not cand_dir or not (cand_dir / "tokenizer.json").is_file():
                continue
            onnx_hit = next((cand_dir / rel for rel in onnx_cands if (cand_dir / rel).is_file()), None)
            if not onnx_hit:
                continue
            if not (cand_dir / "heads.npz").is_file() and (cand_dir / "sparse_linear.pt").is_file():
                self._convert_sparse_pt_to_npz(cand_dir)
            if (cand_dir / "heads.npz").is_file():
                return cand_dir, onnx_hit
        return None

    def _ensure_files(self) -> tuple[Path, Path] | None:
        hit = self._resolve_existing_dir()
        if hit or self._explicit_dir or not self._auto_dl:
            return hit
        if self.download():
            return self._resolve_existing_dir()
        return None

    @staticmethod
    def _convert_sparse_pt_to_npz(target_dir: Path):
        pt_file = target_dir / "sparse_linear.pt"
        try:
            sp_sd = _load_torch_zip_tensors_pure_python(pt_file)
            w = np.asarray(sp_sd["weight"], dtype=np.float32)
            b = np.asarray(sp_sd["bias"], dtype=np.float32)
        except Exception:  # noqa: BLE001
            import torch

            raw_sd = torch.load(pt_file, map_location="cpu", weights_only=True)
            w = raw_sd["weight"].numpy().astype(np.float32)
            b = raw_sd["bias"].numpy().astype(np.float32)
        np.savez(target_dir / "heads.npz", sparse_w=w, sparse_b=b)

    def download(self) -> Path | None:
        try:
            from huggingface_hub import hf_hub_download

            dest = _writable_model_root() / "bge-m3"
            dest.mkdir(parents=True, exist_ok=True)
            onnx_rel = _preferred_bgem3_onnx()
            hf_hub_download("onnx-community/bge-m3-ONNX", onnx_rel, local_dir=str(dest))
            hf_hub_download("onnx-community/bge-m3-ONNX", "tokenizer.json", local_dir=str(dest))
            hf_hub_download("BAAI/bge-m3", "sparse_linear.pt", local_dir=str(dest))
            self._convert_sparse_pt_to_npz(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            self._load_error = f"{type(e).__name__}: {e}"
            return None

    def _lazy_load(self) -> bool:
        if self._sess is not None:
            return self._sanity_passed
        with self._lock:
            if self._sess is not None:
                return self._sanity_passed
            resolved = self._ensure_files()
            if not resolved:
                if not self._load_error:
                    self._load_error = "本地未找到 BGE-M3 ONNX 模型文件"
                return False
            mdir, onnx_path = resolved
            try:
                from tokenizers import Tokenizer

                self._onnx_path = onnx_path
                self._sess = _make_ort_session(self._onnx_path, threads=8)
                self._tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
                heads = np.load(mdir / "heads.npz")
                self._sp_w = heads["sparse_w"].astype(np.float32)
                self._sp_b = heads["sparse_b"].astype(np.float32)
                self._sanity_passed = self._run_sanity_check()
                if not self._sanity_passed:
                    self._load_error = "BGE-M3 量化模型相似度健全性自检未通过"
            except Exception as e:  # noqa: BLE001
                self._load_error = f"{type(e).__name__}: {e}"
                self._sanity_passed = False
            return self._sanity_passed

    def _run_sanity_check(self) -> bool:
        v, _ = self._forward_batch(
            self._sess,
            [
                "算力资源池承担大模型预训练任务",
                "GPU集群负责运行大语言模型训练工作",
                "今日食堂午饭供应西红柿炒鸡蛋",
            ],
            max_len=64,
        )
        sim_pos = float(v[0] @ v[1])
        sim_neg = float(v[0] @ v[2])
        return sim_pos > 0.60 and sim_neg < 0.42 and (sim_pos - sim_neg) > 0.25

    def is_ready(self) -> bool:
        return self._lazy_load()

    def sanity_ok(self) -> bool:
        return self._lazy_load() and self._sanity_passed

    @property
    def error(self) -> str:
        return self._load_error

    def _forward_batch(self, sess, texts: list[str], max_len: int = 640) -> tuple[np.ndarray, list[dict[str, float]]]:
        with self._lock:
            self._tok.enable_truncation(max_len)
            enc = self._tok.encode_batch(texts)
        L = max(len(e.ids) for e in enc)
        ids = np.full((len(enc), L), 1, dtype=np.int64)
        am = np.zeros((len(enc), L), dtype=np.int64)
        for i, e in enumerate(enc):
            ids[i, : len(e.ids)] = e.ids
            am[i, : len(e.ids)] = 1
        H = sess.run(None, {"input_ids": ids, "attention_mask": am})[0]
        cls = H[:, 0]
        dense = (cls / (np.linalg.norm(cls, axis=1, keepdims=True) + 1e-9)).astype(np.float32)

        sp_scores = np.maximum(0.0, H @ self._sp_w.T + self._sp_b)[..., 0]
        sparse_out: list[dict[str, float]] = []
        for k in range(len(enc)):
            vlen = int(am[k].sum())
            d_sp: dict[str, float] = {}
            for pos in range(1, max(1, vlen - 1)):
                tid = int(ids[k, pos])
                if tid not in _SPECIAL_TOKEN_IDS:
                    w = float(sp_scores[k, pos])
                    if w > 0.02 and w > d_sp.get(str(tid), 0.0):
                        d_sp[str(tid)] = round(w, 4)
            sparse_out.append(d_sp)
        return dense, sparse_out

    def encode_query(self, query: str) -> tuple[np.ndarray, dict[str, float]]:
        if not self._lazy_load():
            raise RuntimeError(self._load_error or "BGE-M3 模型不可用")
        vecs, sps = self._forward_batch(self._sess, [query], max_len=128)
        return vecs[0], sps[0]

    def encode_documents(self, texts: list[str], max_len: int = 640, batch: int = 12) -> tuple[np.ndarray, list[dict[str, float]]]:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32), []
        if not self._lazy_load():
            raise RuntimeError(self._load_error or "BGE-M3 模型不可用")

        with self._lock:
            self._tok.enable_truncation(max_len)
            enc_all = self._tok.encode_batch(texts)
        order = np.argsort([len(e.ids) for e in enc_all])
        batches = [order[s : s + batch] for s in range(0, len(order), batch)]

        dense_all = np.zeros((len(texts), 1024), dtype=np.float32)
        sparse_all: list[dict[str, float]] = [{} for _ in range(len(texts))]

        # 小规模单文档上传直接用常驻单例会话（零额外内存开销）；大批量重建（≥64 条）临时开 3×4 并行会话加速，用完立即释放
        if len(texts) < 64:
            for idx in batches:
                sub_t = [texts[int(i)] for i in idx]
                vd, vs = self._forward_batch(self._sess, sub_t, max_len=max_len)
                for k, orig_i in enumerate(idx):
                    dense_all[int(orig_i)] = vd[k]
                    sparse_all[int(orig_i)] = vs[k]
        else:
            workers = [_make_ort_session(self._onnx_path, threads=4) for _ in range(3)]
            try:
                def _run_worker(wid: int):
                    wsess = workers[wid]
                    for b_i in range(wid, len(batches), 3):
                        idx = batches[b_i]
                        sub_t = [texts[int(i)] for i in idx]
                        vd, vs = self._forward_batch(wsess, sub_t, max_len=max_len)
                        for k, orig_i in enumerate(idx):
                            dense_all[int(orig_i)] = vd[k]
                            sparse_all[int(orig_i)] = vs[k]

                with ThreadPoolExecutor(max_workers=3) as ex:
                    for fut in [ex.submit(_run_worker, w) for w in range(3)]:
                        fut.result()
            finally:
                del workers
        return dense_all, sparse_all

    def encode_sub_passages(self, texts: list[str]) -> np.ndarray:
        vecs, _ = self.encode_documents(texts, max_len=350, batch=16)
        return vecs


class MiniLMCrossReranker:
    """本地纯 CPU 轻量交叉编码器（mmarco-mMiniLMv2-L12-H384-v1，按 ARM64 / x86_64 自动匹配 8-bit 量化图）。"""

    model_id = "mminilm-l12-8bit"

    def __init__(self, model_dir: Path | None = None, auto_download: bool | None = None):
        self._explicit_dir = model_dir
        self._auto_dl = AUTO_DOWNLOAD_MODELS if auto_download is None else auto_download
        self._lock = threading.RLock()
        self._sess = None
        self._tok = None
        self._in_names: list[str] = []
        self._pad_id = 0
        self._ready = False
        self._error = ""

    @staticmethod
    def _candidate_onnx_relpaths() -> tuple[str, ...]:
        pref = _preferred_minilm_onnx()
        fallbacks = (
            "onnx/model_qint8_arm64.onnx",
            "onnx/model_quint8_avx2.onnx",
            "onnx/model_O4.onnx",
            "onnx/model.onnx",
        )
        return tuple(dict.fromkeys((pref, *fallbacks)))

    def _resolve_existing(self) -> tuple[Path, Path] | None:
        cands = self._candidate_onnx_relpaths()
        roots = [self._explicit_dir] if self._explicit_dir else [r / "mminilm-rr" for r in _candidate_model_roots()]
        for cand_dir in roots:
            if not cand_dir or not (cand_dir / "tokenizer.json").is_file():
                continue
            onnx_hit = next((cand_dir / rel for rel in cands if (cand_dir / rel).is_file()), None)
            if onnx_hit:
                return cand_dir, onnx_hit
        return None

    def _ensure_files(self) -> tuple[Path, Path] | None:
        hit = self._resolve_existing()
        if hit or self._explicit_dir or not self._auto_dl:
            return hit
        try:
            from huggingface_hub import hf_hub_download

            dest = _writable_model_root() / "mminilm-rr"
            dest.mkdir(parents=True, exist_ok=True)
            onnx_rel = _preferred_minilm_onnx()
            hf_hub_download("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", onnx_rel, local_dir=str(dest))
            hf_hub_download("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "tokenizer.json", local_dir=str(dest))
            return self._resolve_existing()
        except Exception as e:  # noqa: BLE001
            self._error = f"{type(e).__name__}: {e}"
            return None

    def is_ready(self) -> bool:
        if self._sess is not None:
            return self._ready
        with self._lock:
            if self._sess is not None:
                return self._ready
            resolved = self._ensure_files()
            if not resolved:
                return False
            mdir, onnx_path = resolved
            try:
                from tokenizers import Tokenizer

                self._sess = _make_ort_session(onnx_path, threads=8)
                self._tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
                self._tok.enable_truncation(240)
                self._in_names = [x.name for x in self._sess.get_inputs()]
                pad = self._tok.token_to_id("<pad>")
                self._pad_id = pad if pad is not None else (self._tok.token_to_id("[PAD]") or 0)
                self._ready = True
            except Exception as e:  # noqa: BLE001
                self._error = f"{type(e).__name__}: {e}"
                self._ready = False
            return self._ready

    def score(self, query: str, passages: list[str], batch: int = 16) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        if not self.is_ready():
            raise RuntimeError(self._error or "MiniLM 重排模型不可用")
        order = np.argsort([len(p) for p in passages])
        out = np.zeros(len(passages), dtype=np.float32)
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            with self._lock:
                eb = self._tok.encode_batch([(query, passages[int(j)]) for j in idx])
            L = max(len(e.ids) for e in eb)
            ids = np.full((len(eb), L), self._pad_id, dtype=np.int64)
            am = np.zeros((len(eb), L), dtype=np.int64)
            for k, e in enumerate(eb):
                ids[k, : len(e.ids)] = e.ids
                am[k, : len(e.ids)] = 1
            feed = {"input_ids": ids, "attention_mask": am}
            if "token_type_ids" in self._in_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            sc = self._sess.run(None, feed)[0].reshape(-1)
            out[idx] = sc
        return out
