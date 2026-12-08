"""Dynamic Inoperability Input-Output Model (ml/Final_stuff.ipynb IIM cells 1-5).

A[i, j] = 0.1*same_country + 0.1*same_type + 0.2*exp(-|dt|/TAU), top-K pruned
per row, row-normalised and scaled by ROW_SCALE (1.2 in the notebook code).
q(t+1) = clip(alpha * A q(t) + (1 - alpha) * c, 0, 1), c = one-hot source.

The matrix is built row-block by row-block straight into a sparse CSR matrix,
so it never allocates the dense n x n array the notebook used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

TAU = 10.0
TOP_K = 200
ROW_SCALE = 1.2
IIM_ALPHA = 0.85
IIM_T = 30
IIM_TOL = 1e-5


def build_adjacency(events: pd.DataFrame, tau=TAU, top_k=TOP_K, row_scale=ROW_SCALE, block=512):
    country = events["iso3"].astype(str).str.upper().to_numpy()
    typ = events["disastertype"].astype(str).to_numpy()
    year = events["year"].to_numpy(dtype=np.float32)
    n = len(events)
    k = min(top_k, n - 1)
    rows, cols, vals = [], [], []
    for start in range(0, n, block):
        sl = slice(start, min(start + block, n))
        w = (
            0.1 * (country[sl, None] == country[None, :])
            + 0.1 * (typ[sl, None] == typ[None, :])
            + 0.2 * np.exp(-np.abs(year[sl, None] - year[None, :]) / tau)
        ).astype(np.float32)
        r_idx = np.arange(sl.start, sl.stop)
        w[np.arange(len(r_idx)), r_idx] = 0.0
        top = np.argpartition(-w, k - 1, axis=1)[:, :k]
        tv = np.take_along_axis(w, top, axis=1)
        tv = tv / (tv.sum(axis=1, keepdims=True) + 1e-8) * row_scale
        rows.append(np.repeat(r_idx, k))
        cols.append(top.ravel())
        vals.append(tv.ravel())
    A = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n), dtype=np.float32
    )
    return A


def run_iim(A, source_idx: int, alpha=IIM_ALPHA, steps=IIM_T, tol=IIM_TOL) -> np.ndarray:
    """Return the history matrix (n_steps + 1, n)."""
    n = A.shape[0]
    q = np.zeros(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    q[source_idx] = c[source_idx] = 1.0
    hist = [q.copy()]
    for _ in range(steps):
        q_new = np.clip(alpha * (A @ q) + (1.0 - alpha) * c, 0.0, 1.0).astype(np.float32)
        done = np.allclose(q, q_new, atol=tol)
        q = q_new
        hist.append(q.copy())
        if done:
            break
    return np.vstack(hist)


@dataclass
class IIMBundle:
    A: sparse.csr_matrix
    node_ids: list
    params: dict

    def __post_init__(self):
        self.node2idx = {n: i for i, n in enumerate(self.node_ids)}

    def simulate(self, source: str, steps=IIM_T, alpha=IIM_ALPHA, top_k=10):
        src = self.node2idx[source]
        hist = run_iim(self.A, src, alpha=alpha, steps=steps)
        q = hist[-1]
        order = [i for i in np.argsort(-q) if i != src and q[i] > 1e-4][:top_k]
        return hist, order

    def save(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(out_dir / "A.npz", self.A)
        (out_dir / "meta.json").write_text(json.dumps({"node_ids": self.node_ids, "params": self.params}))

    @classmethod
    def load(cls, out_dir: Path) -> "IIMBundle":
        out_dir = Path(out_dir)
        meta = json.loads((out_dir / "meta.json").read_text())
        return cls(A=sparse.load_npz(out_dir / "A.npz").tocsr(), node_ids=meta["node_ids"], params=meta["params"])


def build_iim(events: pd.DataFrame) -> IIMBundle:
    A = build_adjacency(events)
    return IIMBundle(
        A=A,
        node_ids=events["disasterno"].astype(str).tolist(),
        params={"tau": TAU, "top_k": TOP_K, "row_scale": ROW_SCALE, "alpha": IIM_ALPHA, "steps": IIM_T},
    )
