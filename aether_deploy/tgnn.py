"""Temporal GNN cascade link predictor (Final_stuff.ipynb cells 29-33).

* ``TemporalGNN`` is the notebook architecture, unchanged, so a state_dict
  trained in the notebook loads into it.
* ``NumpyTGNN`` re-implements the forward pass in NumPy; the API server uses
  it, so the deployed container does not need PyTorch.
* ``train_tgnn`` reproduces the notebook's training with two fixes:
    1. negatives get the same type-derived ``query_relation`` as positives
       (the notebook gave every negative ``no_cascade``, so the relation
       embedding alone revealed the label);
    2. the epoch is picked on a validation split carved out of the training
       years, and the held-out future test split is only scored once.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .gdis import query_relation

RELATIONS = [
    "CausalRelation",
    "EnhancingRelation",
    "HomologyRelation",
    "Spatial_Adjacent",
    "Spatial_Direction",
    "Spatial_Distance",
    "SubordinateRelation",
    "Temporal_CoStarting",
    "Temporal_Connect",
    "Temporal_Disjoint",
    "UrgeRelation",
    "no_cascade",
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def time_encoding_np(t: np.ndarray, dim: int) -> np.ndarray:
    t = np.asarray(t, dtype=np.float32).reshape(-1)
    half = dim // 2
    freqs = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / half))
    ang = t[:, None] * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


def build_torch_model(num_nodes, num_relations, embed_dim=32, time_dim=16, rel_dim=8):
    import torch
    import torch.nn as nn

    class TimeEncoding(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, t):
            t = t.float().view(-1)
            half_dim = self.dim // 2
            freqs = torch.exp(
                torch.arange(half_dim, device=t.device) * -(math.log(10000.0) / half_dim)
            )
            angles = t.unsqueeze(1) * freqs
            return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    class TemporalGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.node_emb = nn.Embedding(num_nodes, embed_dim)
            self.rel_emb = nn.Embedding(num_relations, rel_dim)
            self.time_enc = TimeEncoding(time_dim)
            self.msg_mlp = nn.Sequential(nn.Linear(embed_dim + time_dim + rel_dim, embed_dim), nn.ReLU())
            self.update_mlp = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.ReLU())
            self.link_mlp = nn.Sequential(nn.Linear(embed_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, src, dst, time_diff, rel_idx):
            h_src = self.node_emb(src)
            h_dst = self.node_emb(dst)
            h_rel = self.rel_emb(rel_idx)
            t_enc = self.time_enc(time_diff)
            msg = self.msg_mlp(torch.cat([h_src, t_enc, h_rel], dim=1))
            h_dst_updated = self.update_mlp(torch.cat([h_dst, msg], dim=1))
            return self.link_mlp(torch.cat([h_src, h_dst_updated], dim=1)).squeeze(-1)

    return TemporalGNN()


class NumpyTGNN:
    """Pure-NumPy forward pass of ``TemporalGNN`` from an exported state_dict."""

    def __init__(self, weights: dict[str, np.ndarray], time_dim: int):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.time_dim = time_dim

    def _lin(self, name, x):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def logits(self, src, dst, time_diff_norm, rel_idx) -> np.ndarray:
        E = self.w["node_emb.weight"]
        R = self.w["rel_emb.weight"]
        h_src, h_dst, h_rel = E[src], E[dst], R[rel_idx]
        t_enc = time_encoding_np(time_diff_norm, self.time_dim)
        msg = np.maximum(self._lin("msg_mlp.0", np.concatenate([h_src, t_enc, h_rel], 1)), 0)
        h_upd = np.maximum(self._lin("update_mlp.0", np.concatenate([h_dst, msg], 1)), 0)
        hid = np.maximum(self._lin("link_mlp.0", np.concatenate([h_src, h_upd], 1)), 0)
        return self._lin("link_mlp.2", hid).reshape(-1)

    def proba(self, *args) -> np.ndarray:
        return _sigmoid(self.logits(*args))


# ───────────────────────────── deployable bundle ─────────────────────────────


@dataclass
class TGNNBundle:
    net: NumpyTGNN
    node_ids: list[str]
    relations: list[str]
    mean_t: float
    std_t: float
    threshold: float
    cal_pos_nonconf: np.ndarray
    cal_neg_nonconf: np.ndarray
    metrics: dict

    def __post_init__(self):
        self.node2idx = {n: i for i, n in enumerate(self.node_ids)}
        self.rel2idx = {r: i for i, r in enumerate(self.relations)}

    @staticmethod
    def year_of(node_id: str) -> int:
        return int(str(node_id).split("-")[0])

    def score(self, src_ids, dst_ids, relations) -> np.ndarray:
        src = np.array([self.node2idx[s] for s in src_ids])
        dst = np.array([self.node2idx[d] for d in dst_ids])
        rel = np.array([self.rel2idx.get(r, self.rel2idx["CausalRelation"]) for r in relations])
        td = np.array(
            [self.year_of(d) - self.year_of(s) for s, d in zip(src_ids, dst_ids)], dtype=np.float32
        )
        td = (td - self.mean_t) / self.std_t
        return self.net.proba(src, dst, td, rel)

    def conformal(self, prob: float) -> dict:
        """Same p-value construction as notebook cell 33."""
        n_pos, n_neg = len(self.cal_pos_nonconf), len(self.cal_neg_nonconf)
        p_pos = (1 + np.sum(self.cal_pos_nonconf >= 1.0 - prob)) / (n_pos + 1)
        p_neg = (1 + np.sum(self.cal_neg_nonconf >= prob)) / (n_neg + 1)
        if p_pos >= 0.9:
            verdict = "Very strong conformal support for cascade"
        elif p_pos >= 0.75:
            verdict = "Strong conformal support for cascade"
        elif p_pos >= 0.5:
            verdict = "Moderate conformal support for cascade"
        else:
            verdict = "Weak / borderline conformal support"
        return {
            "p_value_cascade": round(float(p_pos), 4),
            "p_value_no_cascade": round(float(p_neg), 4),
            "conformal_confidence": round(float(1.0 - p_neg), 4),
            "verdict": verdict,
        }

    def save(self, out_dir: Path, torch_state=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "weights.npz", **self.net.w)
        np.savez_compressed(
            out_dir / "calibration.npz", pos=self.cal_pos_nonconf, neg=self.cal_neg_nonconf
        )
        (out_dir / "meta.json").write_text(
            json.dumps(
                {
                    "node_ids": self.node_ids,
                    "relations": self.relations,
                    "mean_t": self.mean_t,
                    "std_t": self.std_t,
                    "threshold": self.threshold,
                    "time_dim": self.net.time_dim,
                    "metrics": self.metrics,
                },
                indent=1,
            )
        )
        if torch_state is not None:
            import torch

            torch.save(torch_state, out_dir / "model.pt")

    @classmethod
    def load(cls, out_dir: Path) -> "TGNNBundle":
        out_dir = Path(out_dir)
        meta = json.loads((out_dir / "meta.json").read_text())
        w = dict(np.load(out_dir / "weights.npz"))
        cal = np.load(out_dir / "calibration.npz")
        return cls(
            net=NumpyTGNN(w, meta["time_dim"]),
            node_ids=meta["node_ids"],
            relations=meta["relations"],
            mean_t=meta["mean_t"],
            std_t=meta["std_t"],
            threshold=meta["threshold"],
            cal_pos_nonconf=cal["pos"],
            cal_neg_nonconf=cal["neg"],
            metrics=meta["metrics"],
        )


# ───────────────────────────────── training ─────────────────────────────────


def _metrics(y, p, threshold):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    pred = (p > threshold).astype(int)
    out = {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    if len(set(y)) > 1:
        out["roc_auc"] = roc_auc_score(y, p)
        out["avg_precision"] = average_precision_score(y, p)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def _best_threshold(y, p):
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 81):
        f1 = f1_score(y, (p > t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _sample_negatives(pos_df, dst_pool, type_of, real_pairs, n, seed):
    rng = random.Random(seed)
    srcs = pos_df["src"].tolist()
    out, tries = [], 0
    while len(out) < n and tries < max(200 * n, 5000):
        tries += 1
        s, d = rng.choice(srcs), rng.choice(dst_pool)
        if s == d or (s, d) in real_pairs or (d, s) in real_pairs:
            continue
        out.append((s, d))
    neg = pd.DataFrame(out, columns=["src", "dst"])
    neg["relation"] = [query_relation(type_of[s], type_of[d]) for s, d in out]
    neg["label"] = 0
    return neg


def train_tgnn(
    events: pd.DataFrame,
    pairs: pd.DataFrame,
    epochs: int = 300,
    lr: float = 1e-3,
    patience: int = 40,
    seed: int = 42,
    log=print,
) -> tuple[TGNNBundle, dict]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    year_of = TGNNBundle.year_of
    node_ids = events["disasterno"].astype(str).tolist()
    node2idx = {n: i for i, n in enumerate(node_ids)}
    rel2idx = {r: i for i, r in enumerate(RELATIONS)}
    type_of = dict(zip(events["disasterno"], events["disastertype"]))

    pos = pairs[["src", "dst", "relation"]].drop_duplicates(["src", "dst"]).copy()
    pos["label"] = 1
    pos["dst_year"] = pos["dst"].map(year_of)
    years = sorted(pos["dst_year"].unique())
    if len(years) < 3:
        raise ValueError("Need cascades in at least 3 distinct years for a time split.")

    # time split: train (incl. validation) <= split_year < test, as in the notebook
    split_year = years[max(1, int(0.8 * len(years))) - 1]
    trainval = pos[pos["dst_year"] <= split_year]
    test_pos = pos[pos["dst_year"] > split_year]
    tv_years = sorted(trainval["dst_year"].unique())
    val_year = tv_years[max(1, int(0.85 * len(tv_years))) - 1]
    train_pos = trainval[trainval["dst_year"] <= val_year]
    val_pos = trainval[trainval["dst_year"] > val_year]
    if len(val_pos) == 0 or len(test_pos) == 0:
        raise ValueError("Time split left validation or test empty.")

    real = set(zip(pairs["src"], pairs["dst"]))
    pool = lambda lo, hi: [n for n in node_ids if lo < year_of(n) <= hi]  # noqa: E731
    lo = min(year_of(n) for n in node_ids) - 1
    hi = max(year_of(n) for n in node_ids)
    splits = {
        "train": pd.concat([train_pos, _sample_negatives(train_pos, pool(lo, val_year), type_of, real, len(train_pos), seed)]),
        "val": pd.concat([val_pos, _sample_negatives(val_pos, pool(val_year, split_year), type_of, real, len(val_pos), seed + 1)]),
        "test": pd.concat([test_pos, _sample_negatives(test_pos, pool(split_year, hi), type_of, real, len(test_pos), seed + 2)]),
    }

    def tensors(df):
        s = torch.tensor([node2idx[x] for x in df["src"]])
        d = torch.tensor([node2idx[x] for x in df["dst"]])
        r = torch.tensor([rel2idx[x] for x in df["relation"]])
        t = torch.tensor([year_of(b) - year_of(a) for a, b in zip(df["src"], df["dst"])], dtype=torch.float32)
        y = torch.tensor(df["label"].to_numpy(), dtype=torch.float32)
        return s, d, r, t, y

    T = {k: tensors(v) for k, v in splits.items()}
    mean_t = float(T["train"][3].mean())
    std_t = float(T["train"][3].std().clamp(min=1e-6))
    T = {k: (s, d, r, (t - mean_t) / std_t, y) for k, (s, d, r, t, y) in T.items()}

    model = build_torch_model(len(node_ids), len(RELATIONS))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    def predict(split):
        s, d, r, t, y = T[split]
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(s, d, t, r)).numpy(), y.numpy().astype(int)

    from sklearn.metrics import roc_auc_score

    best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        s, d, r, t, y = T["train"]
        loss = loss_fn(model(s, d, t, r), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        pv, yv = predict("val")
        auc = roc_auc_score(yv, pv)
        if auc > best_auc + 1e-4:
            best_auc, best_epoch, bad = auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 25 == 0 or epoch == 1:
            log(f"  epoch {epoch:4d}  loss {loss.item():.4f}  val AUC {auc:.4f}")
        if bad >= patience:
            log(f"  early stop at epoch {epoch} (best val AUC {best_auc:.4f} @ {best_epoch})")
            break
    model.load_state_dict(best_state)

    pv, yv = predict("val")
    threshold = _best_threshold(yv, pv)
    pt, yt = predict("test")
    ptr, ytr = predict("train")
    metrics = {
        "split_year": int(split_year),
        "val_year": int(val_year),
        "best_epoch": best_epoch,
        "threshold_from_val": round(threshold, 3),
        "train": _metrics(ytr, ptr, threshold),
        "val": _metrics(yv, pv, threshold),
        "test": _metrics(yt, pt, threshold),
    }

    weights = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    bundle = TGNNBundle(
        net=NumpyTGNN(weights, time_dim=16),
        node_ids=node_ids,
        relations=RELATIONS,
        mean_t=mean_t,
        std_t=std_t,
        threshold=threshold,
        cal_pos_nonconf=(1.0 - pv[yv == 1]).astype(np.float32),
        cal_neg_nonconf=pv[yv == 0].astype(np.float32),
        metrics=metrics,
    )
    return bundle, {"torch_state": model.state_dict(), "model": model, "tensors": T}
