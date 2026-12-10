"""
RanSMAP Vectorized Data Preprocessing Pipeline
Transforms raw CSV execution traces into 300x23 feature sequences.
Based on Section 4.1, Appendix D.1 and D.2 of Hirano & Kobayashi (2025).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from research.config import (
    TD, TW, EPSILON, N_STEPS, N_FEATURES,
    TYPE_4KB, TYPE_2MB, TYPE_MMIO
)
from research.features import LOG_MASK


@dataclass
class StorageTrace:
    t: np.ndarray       # relative time in seconds (float64)
    addr: np.ndarray    # LBA (float64)
    size: np.ndarray    # sector size in bytes (float64)
    ent: np.ndarray     # Shannon entropy [0..1] or -1 (float64)


@dataclass
class MemoryTrace:
    t: np.ndarray       # relative time in seconds (float64)
    addr: np.ndarray    # GPA (float64)
    size: np.ndarray    # size in bytes (float64)
    ent: np.ndarray     # Shannon entropy [0..1] or -1 (float64)
    typ: np.ndarray     # page type code (int32)


def empty_storage_trace() -> StorageTrace:
    return StorageTrace(
        t=np.empty(0, dtype=np.float64),
        addr=np.empty(0, dtype=np.float64),
        size=np.empty(0, dtype=np.float64),
        ent=np.empty(0, dtype=np.float64),
    )


def empty_memory_trace() -> MemoryTrace:
    return MemoryTrace(
        t=np.empty(0, dtype=np.float64),
        addr=np.empty(0, dtype=np.float64),
        size=np.empty(0, dtype=np.float64),
        ent=np.empty(0, dtype=np.float64),
        typ=np.empty(0, dtype=np.int32),
    )


def read_first_timestamp(file_path: Path) -> Optional[float]:
    """Quickly peeks at the first row of a CSV to get earliest timestamp."""
    if not file_path.exists():
        return None
    try:
        df = pd.read_csv(file_path, header=None, nrows=1, dtype=np.float64)
        if not df.empty and len(df.columns) >= 2:
            return float(df.iloc[0, 0]) + float(df.iloc[0, 1]) * 1e-9
    except Exception:
        pass
    return None


def load_raw_csv_fast(file_path: Path, abs_cutoff: Optional[float] = None) -> pd.DataFrame:
    """Reads a RanSMAP CSV with C-engine speed, stopping when timestamps exceed abs_cutoff."""
    if not file_path.exists():
        return pd.DataFrame()
    try:
        if abs_cutoff is None:
            df = pd.read_csv(file_path, header=None, dtype=np.float64, engine="c")
            return df
        else:
            chunks = []
            for ch in pd.read_csv(file_path, header=None, dtype=np.float64, engine="c", chunksize=25000):
                filtered = ch[ch.iloc[:, 0] <= abs_cutoff]
                if not filtered.empty:
                    chunks.append(filtered)
                if ch.iloc[:, 0].max() > abs_cutoff:
                    break
            return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    except Exception:
        # Fallback in case of formatting variations
        try:
            df = pd.read_csv(file_path, header=None, on_bad_lines="skip")
            df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=[0, 1, 2])
            return df
        except Exception:
            return pd.DataFrame()


def parse_execution_traces(
    exec_dir: Path,
    td: float = TD
) -> Tuple[Dict[str, StorageTrace], Dict[str, MemoryTrace]]:
    """Loads all 6 CSVs from an execution folder with cutoff optimization for td duration."""
    all_stems = ("ata_read", "ata_write", "mem_read", "mem_write", "mem_readwrite", "mem_exec")
    
    # 1. Quick pass to find t0 (earliest timestamp across available files)
    earliest_time = float("inf")
    for stem in all_stems:
        t_first = read_first_timestamp(exec_dir / f"{stem}.csv")
        if t_first is not None and t_first < earliest_time:
            earliest_time = t_first

    if earliest_time == float("inf"):
        earliest_time = 0.0

    # Cutoff time: only need events up to t0 + td + 2 seconds buffer
    abs_cutoff = (earliest_time + td + 2.0) if earliest_time > 0 else None

    # 2. Fast load storage traces
    storage: Dict[str, StorageTrace] = {}
    for stem in ("ata_read", "ata_write"):
        df = load_raw_csv_fast(exec_dir / f"{stem}.csv", abs_cutoff=abs_cutoff)
        if df.empty or len(df.columns) < 5:
            storage[stem] = empty_storage_trace()
            continue
        t = (df.iloc[:, 0].to_numpy(dtype=np.float64) + df.iloc[:, 1].to_numpy(dtype=np.float64) * 1e-9) - earliest_time
        addr = df.iloc[:, 2].to_numpy(dtype=np.float64)
        size = df.iloc[:, 3].to_numpy(dtype=np.float64)
        ent = df.iloc[:, 4].to_numpy(dtype=np.float64)
        storage[stem] = StorageTrace(t=t, addr=addr, size=size, ent=ent)

    # 3. Fast load memory traces
    memory: Dict[str, MemoryTrace] = {}
    for stem in ("mem_read", "mem_write", "mem_readwrite", "mem_exec"):
        df = load_raw_csv_fast(exec_dir / f"{stem}.csv", abs_cutoff=abs_cutoff)
        if df.empty or len(df.columns) < 6:
            memory[stem] = empty_memory_trace()
            continue
        t = (df.iloc[:, 0].to_numpy(dtype=np.float64) + df.iloc[:, 1].to_numpy(dtype=np.float64) * 1e-9) - earliest_time
        addr = df.iloc[:, 2].to_numpy(dtype=np.float64)
        size = df.iloc[:, 3].to_numpy(dtype=np.float64)
        ent = df.iloc[:, 4].to_numpy(dtype=np.float64)
        typ = df.iloc[:, 5].to_numpy(dtype=np.int32)
        memory[stem] = MemoryTrace(t=t, addr=addr, size=size, ent=ent, typ=typ)

    return storage, memory


def sample_variance(arr: np.ndarray) -> float:
    """Computes sample variance with N-1 denominator (paper Eq. 2). Returns 0.0 if N < 2."""
    n = len(arr)
    if n < 2:
        return 0.0
    return float(np.var(arr, ddof=1))


def extract_features_sequence(
    exec_dir: Path,
    td: float = TD,
    tw: float = TW,
    epsilon: float = EPSILON
) -> np.ndarray:
    """
    Computes the (300, 23) feature sequence for a single execution directory.
    Follows Hirano & Kobayashi (2025) Appendix D algorithms.
    """
    storage, memory = parse_execution_traces(exec_dir, td=td)

    n_windows = int(np.floor((td - tw) / epsilon + 1e-9)) + 1
    window_starts = np.arange(n_windows) * epsilon
    window_ends = window_starts + tw

    feats = np.zeros((n_windows, N_FEATURES), dtype=np.float32)

    # -------------------------------------------------------------
    # 1. Storage Features (5 dimensions) - Appendix D.1
    # -------------------------------------------------------------
    rd = storage["ata_read"]
    wr = storage["ata_write"]

    # Bounds for ata_read
    lo_rd = np.searchsorted(rd.t, window_starts, side="left")
    hi_rd = np.searchsorted(rd.t, window_ends, side="left")

    # Bounds for ata_write
    lo_wr = np.searchsorted(wr.t, window_starts, side="left")
    hi_wr = np.searchsorted(wr.t, window_ends, side="left")

    # Throughput prefix sums
    cum_rd_size = np.concatenate(([0.0], np.cumsum(rd.size)))
    cum_wr_size = np.concatenate(([0.0], np.cumsum(wr.size)))

    # Feature 0: T_s_r (read throughput bytes/s)
    feats[:, 0] = (cum_rd_size[hi_rd] - cum_rd_size[lo_rd]) / tw

    # Feature 1: T_s_w (write throughput bytes/s)
    feats[:, 1] = (cum_wr_size[hi_wr] - cum_wr_size[lo_wr]) / tw

    # Feature 2: V_s_r (read LBA sample variance)
    for k in range(n_windows):
        l, h = lo_rd[k], hi_rd[k]
        if h - l >= 2:
            feats[k, 2] = sample_variance(rd.addr[l:h])

    # Feature 3: V_s_w (write LBA sample variance)
    # Feature 4: H_s_w (average write entropy)
    for k in range(n_windows):
        l, h = lo_wr[k], hi_wr[k]
        if h - l >= 2:
            feats[k, 3] = sample_variance(wr.addr[l:h])
        if h > l:
            w_ent = wr.ent[l:h]
            valid = w_ent >= 0.0
            if np.any(valid):
                feats[k, 4] = np.mean(w_ent[valid])

    # -------------------------------------------------------------
    # 2. Memory Features (18 dimensions) - Appendix D.2
    # -------------------------------------------------------------
    ops = ["r", "w", "rw", "x"]
    stems = ["mem_read", "mem_write", "mem_readwrite", "mem_exec"]

    for op_idx, (op, stem) in enumerate(zip(ops, stems)):
        m = memory[stem]
        if len(m.t) == 0:
            continue

        lo_m = np.searchsorted(m.t, window_starts, side="left")
        hi_m = np.searchsorted(m.t, window_ends, side="left")

        # Page type counts prefix sums
        for type_idx, code in enumerate((TYPE_4KB, TYPE_2MB, TYPE_MMIO)):
            is_type = (m.typ == code).astype(np.int32)
            cum_type = np.concatenate(([0], np.cumsum(is_type)))
            col = 7 + 4 * type_idx + op_idx  # 7..18
            feats[:, col] = cum_type[hi_m] - cum_type[lo_m]

        # GPA sample variance
        for k in range(n_windows):
            l, h = lo_m[k], hi_m[k]
            if h - l >= 2:
                feats[k, 19 + op_idx] = sample_variance(m.addr[l:h])

        # Shannon entropy of memory writes (w -> H_m_w, rw -> H_m_rw)
        if op in ("w", "rw"):
            ent_col = 5 if op == "w" else 6
            for k in range(n_windows):
                l, h = lo_m[k], hi_m[k]
                if h > l:
                    # Non-MMIO accesses with valid entropy
                    valid = (m.ent[l:h] >= 0.0) & (m.size[l:h] > 0)
                    if np.any(valid):
                        feats[k, ent_col] = np.mean(m.ent[l:h][valid])

    return feats


class RanSMAPScaler:
    """Standardizes 23-D features with log1p on heavy-tailed columns."""
    def __init__(self, mean: np.ndarray, std: np.ndarray, cols: Optional[List[int]] = None):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.cols = cols if cols is not None else list(range(len(self.mean)))
        self.mask = LOG_MASK[self.cols]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transforms 3D array (samples, 300, n_features) or 2D array (300, n_features)."""
        X_out = np.asarray(X, dtype=np.float64)[..., self.cols].copy()
        X_out[..., self.mask] = np.log1p(np.maximum(X_out[..., self.mask], 0.0))
        X_out = (X_out - self.mean) / self.std
        return X_out.astype(np.float32)


def fit_scaler(X_train: np.ndarray, cols: Optional[List[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Fits mean and std on training samples flattened across time steps."""
    if cols is None:
        cols = list(range(X_train.shape[-1]))
    X_sub = np.asarray(X_train, dtype=np.float64)[..., cols].copy()
    mask = LOG_MASK[cols]
    X_sub[..., mask] = np.log1p(np.maximum(X_sub[..., mask], 0.0))

    flat = X_sub.reshape(-1, len(cols))
    mean = np.mean(flat, axis=0)
    std = np.std(flat, axis=0)
    std[std < 1e-8] = 1.0  # Avoid zero division
    return mean, std
