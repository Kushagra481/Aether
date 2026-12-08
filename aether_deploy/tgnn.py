"""Temporal GNN cascade link predictor (ml/Final_stuff.ipynb cells 29-33).

Two architectures share one message-passing layout
(src -> message(src, Δt, relation[, edge]) -> update(dst) -> link MLP):

* ``id``       the notebook's ``TemporalGNN``: one learned embedding per event.
               Transductive: events from test years never get trained, so it
               cannot generalise to the future (test ROC-AUC ≈ 0.55 on GDIS).
               Kept so weights exported from the notebook still load.
* ``features`` (default) inductive: each event is encoded from its features
               (disaster type one-hot, xyz position on the unit sphere,
               normalised year, learned country embedding) and each link
               carries edge features (log distance, distance decay, same
               country). Works for any event, including unseen years.

``NumpyTGNN`` re-implements both forward passes in NumPy; the API server uses
it, so the deployed container does not need PyTorch.

Training fixes over the notebook:
  1. negatives get the same type-derived ``query_relation`` as positives (the
     notebook gave every negative ``no_cascade``, so the relation embedding
     alone revealed the label);
  2. the epoch is picked on a validation split carved out of the training
     years; the future test split is scored once;
  3. half of the negatives are *hard*: nearby (≤ 500 km, Δt ≤ 3 y) event pairs
     that are not cascades, so the model has to learn more than "far apart =
     no cascade". Metrics are reported on all negatives and on hard ones only.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .gdis import haversine_np, query_relation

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
NODE_TYPES = ["flood", "earthquake", "landslide", "dry mass movement", "wildfire", "storm", "volcanic activity"]
YEAR0, YEAR_SPAN = 1960.0, 60.0
HARD_NEG_KM, HARD_NEG_YEARS = 500.0, 3
EDGE_DIM = 3


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def time_encoding_np(t: np.ndarray, dim: int) -> np.ndarray:
    t = np.asarray(t, dtype=np.float32).reshape(-1)
    half = dim // 2
    freqs = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / half))
    ang = t[:, None] * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


# ───────────────────────────── features ─────────────────────────────


@dataclass
class NodeTable:
    """Per-event inputs for the feature model, aligned with ``node_ids``."""

    x: np.ndarray  # (N, F) float32: type one-hot, xyz, year
    country: np.ndarray  # (N,) int, 0 = unknown
    lat: np.ndarray
    lon: np.ndarray
    countries: list = field(default_factory=list)  # vocabulary, index 0 = <unk>

    @classmethod
    def from_events(cls, events: pd.DataFrame, countries: list | None = None) -> "NodeTable":
        typ = events["disastertype"].astype(str).to_numpy()
        onehot = (typ[:, None] == np.array(NODE_TYPES)[None, :]).astype(np.float32)
        lat = events["latitude"].to_numpy(np.float64)
        lon = events["longitude"].to_numpy(np.float64)
        la, lo = np.radians(lat), np.radians(lon)
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1).astype(np.float32)
        year = ((events["year"].to_numpy(np.float32) - YEAR0) / YEAR_SPAN)[:, None]
        iso = events["iso3"].astype(str).str.upper().to_numpy()
        if countries is None:
            countries = ["<unk>"] + sorted(set(iso))
        cidx = {c: i for i, c in enumerate(countries)}
        return cls(
            x=np.concatenate([onehot, xyz, year], 1).astype(np.float32),
            country=np.array([cidx.get(c, 0) for c in iso], np.int64),
            lat=lat.astype(np.float32),
            lon=lon.astype(np.float32),
            countries=list(countries),
        )

    def edge(self, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        d = haversine_np(self.lat[src], self.lon[src], self.lat[dst], self.lon[dst])
        same = (self.country[src] == self.country[dst]) & (self.country[src] > 0)
        return np.stack(
            [np.log1p(d) / np.log1p(20000.0), np.exp(-d / 150.0), same.astype(np.float64)], 1
        ).astype(np.float32)


# ───────────────────────────── torch models ─────────────────────────────


def _time_encoding_module(dim):
    import torch
    import torch.nn as nn

    class TimeEncoding(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = dim

        def forward(self, t):
            t = t.float().view(-1)
            half_dim = self.dim // 2
            freqs = torch.exp(torch.arange(half_dim, device=t.device) * -(math.log(10000.0) / half_dim))
            angles = t.unsqueeze(1) * freqs
            return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    return TimeEncoding()


def build_torch_model(num_nodes, num_relations, embed_dim=32, time_dim=16, rel_dim=8):
    """The notebook's ``TemporalGNN`` (``id`` architecture), unchanged."""
    import torch
    import torch.nn as nn

    class TemporalGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.node_emb = nn.Embedding(num_nodes, embed_dim)
            self.rel_emb = nn.Embedding(num_relations, rel_dim)
            self.time_enc = _time_encoding_module(time_dim)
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


def build_feature_model(nodes: NodeTable, num_relations, hid=32, time_dim=16, rel_dim=8, country_dim=8):
    """Inductive ``features`` architecture."""
    import torch
    import torch.nn as nn

    class FeatureTGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("node_x", torch.tensor(nodes.x))
            self.register_buffer("node_country", torch.tensor(nodes.country))
            self.country_emb = nn.Embedding(len(nodes.countries), country_dim)
            self.node_enc = nn.Sequential(
                nn.Linear(nodes.x.shape[1] + country_dim, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU()
            )
            self.rel_emb = nn.Embedding(num_relations, rel_dim)
            self.time_enc = _time_encoding_module(time_dim)
            self.msg_mlp = nn.Sequential(nn.Linear(hid + time_dim + rel_dim + EDGE_DIM, hid), nn.ReLU())
            self.update_mlp = nn.Sequential(nn.Linear(hid * 2, hid), nn.ReLU())
            self.link_mlp = nn.Sequential(nn.Linear(hid * 2, 64), nn.ReLU(), nn.Linear(64, 1))

        def encode(self, idx):
            return self.node_enc(torch.cat([self.node_x[idx], self.country_emb(self.node_country[idx])], 1))

        def forward(self, src, dst, time_diff, rel_idx, edge):
            h_src, h_dst = self.encode(src), self.encode(dst)
            msg = self.msg_mlp(torch.cat([h_src, self.time_enc(time_diff), self.rel_emb(rel_idx), edge], 1))
            h_dst_updated = self.update_mlp(torch.cat([h_dst, msg], 1))
            return self.link_mlp(torch.cat([h_src, h_dst_updated], 1)).squeeze(-1)

    return FeatureTGNN()


# ───────────────────────────── numpy inference ─────────────────────────────


class NumpyTGNN:
    """Pure-NumPy forward pass of either architecture from an exported state_dict."""

    def __init__(self, weights: dict[str, np.ndarray], time_dim: int):
        self.w = {k: np.asarray(v) for k, v in weights.items()}
        self.time_dim = time_dim
        self.arch = "features" if "node_enc.0.weight" in self.w else "id"

    def _lin(self, name, x):
        return x @ self.w[f"{name}.weight"].T.astype(np.float32) + self.w[f"{name}.bias"].astype(np.float32)

    def _encode(self, idx):
        if self.arch == "id":
            return self.w["node_emb.weight"].astype(np.float32)[idx]
        x = self.w["node_x"][idx].astype(np.float32)
        c = self.w["country_emb.weight"].astype(np.float32)[self.w["node_country"][idx]]
        h = np.maximum(self._lin("node_enc.0", np.concatenate([x, c], 1)), 0)
        return np.maximum(self._lin("node_enc.2", h), 0)

    def logits(self, src, dst, time_diff_norm, rel_idx, edge=None) -> np.ndarray:
        h_src, h_dst = self._encode(src), self._encode(dst)
        parts = [h_src, time_encoding_np(time_diff_norm, self.time_dim), self.w["rel_emb.weight"].astype(np.float32)[rel_idx]]
        if self.arch == "features":
            parts.append(np.asarray(edge, np.float32))
        msg = np.maximum(self._lin("msg_mlp.0", np.concatenate(parts, 1)), 0)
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
    nodes: NodeTable | None = None  # required for the ``features`` architecture

    def __post_init__(self):
        self.node2idx = {n: i for i, n in enumerate(self.node_ids)}
        self.rel2idx = {r: i for i, r in enumerate(self.relations)}

    @property
    def arch(self) -> str:
        return self.net.arch

    @staticmethod
    def year_of(node_id: str) -> int:
        return int(str(node_id).split("-")[0])

    def score(self, src_ids, dst_ids, relations) -> np.ndarray:
        src = np.array([self.node2idx[s] for s in src_ids])
        dst = np.array([self.node2idx[d] for d in dst_ids])
        rel = np.array([self.rel2idx.get(r, self.rel2idx["CausalRelation"]) for r in relations])
        td = np.array([self.year_of(d) - self.year_of(s) for s, d in zip(src_ids, dst_ids)], dtype=np.float32)
        td = (td - self.mean_t) / self.std_t
        edge = self.nodes.edge(src, dst) if self.arch == "features" else None
        return self.net.proba(src, dst, td, rel, edge)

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
        np.savez_compressed(out_dir / "calibration.npz", pos=self.cal_pos_nonconf, neg=self.cal_neg_nonconf)
        meta = {
            "arch": self.arch,
            "node_ids": self.node_ids,
            "relations": self.relations,
            "mean_t": self.mean_t,
            "std_t": self.std_t,
            "threshold": self.threshold,
            "time_dim": self.net.time_dim,
            "metrics": self.metrics,
        }
        if self.nodes is not None:
            meta["countries"] = self.nodes.countries
            np.savez_compressed(out_dir / "nodes.npz", lat=self.nodes.lat, lon=self.nodes.lon)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        if torch_state is not None:
            import torch

            torch.save(torch_state, out_dir / "model.pt")

    @classmethod
    def load(cls, out_dir: Path) -> "TGNNBundle":
        out_dir = Path(out_dir)
        meta = json.loads((out_dir / "meta.json").read_text())
        w = dict(np.load(out_dir / "weights.npz"))
        cal = np.load(out_dir / "calibration.npz")
        nodes = None
        if (out_dir / "nodes.npz").exists():
            nz = np.load(out_dir / "nodes.npz")
            nodes = NodeTable(x=w["node_x"], country=w["node_country"], lat=nz["lat"], lon=nz["lon"], countries=meta["countries"])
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
            nodes=nodes,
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
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y, (p > t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _random_negatives(pos_df, dst_pool, real_pairs, n, rng):
    srcs = pos_df["src"].tolist()
    out, tries = [], 0
    while len(out) < n and tries < max(200 * n, 5000):
        tries += 1
        s, d = rng.choice(srcs), rng.choice(dst_pool)
        if s == d or (s, d) in real_pairs or (d, s) in real_pairs:
            continue
        out.append((s, d))
    return out


def hard_negative_pairs(events: pd.DataFrame, real_pairs: set, km=HARD_NEG_KM, years=HARD_NEG_YEARS, block=1024):
    """All ordered (a, b) with 0 <= Δyear <= years, distance <= km, that are not cascades."""
    ids = events["disasterno"].to_numpy()
    yr = events["year"].to_numpy()
    lat = events["latitude"].to_numpy()
    lon = events["longitude"].to_numpy()
    out = []
    for start in range(0, len(ids), block):
        sl = slice(start, min(start + block, len(ids)))
        dy = yr[None, :] - yr[sl, None]
        d = haversine_np(lat[sl, None], lon[sl, None], lat[None, :], lon[None, :])
        ii, jj = np.nonzero((dy >= 0) & (dy <= years) & (d <= km))
        for i, j in zip(ii + start, jj):
            if i != j and (ids[i], ids[j]) not in real_pairs and (ids[j], ids[i]) not in real_pairs:
                out.append((ids[i], ids[j]))
    return out


def train_tgnn(
    events: pd.DataFrame,
    pairs: pd.DataFrame,
    arch: str = "features",
    epochs: int = 300,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 40,
    hard_fraction: float = 0.5,
    seed: int = 42,
    log=print,
) -> tuple[TGNNBundle, dict]:
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    year_of = TGNNBundle.year_of
    events = events.reset_index(drop=True)
    node_ids = events["disasterno"].astype(str).tolist()
    node2idx = {n: i for i, n in enumerate(node_ids)}
    rel2idx = {r: i for i, r in enumerate(RELATIONS)}
    type_of = dict(zip(events["disasterno"], events["disastertype"]))
    nodes = NodeTable.from_events(events)

    pos = pairs[["src", "dst"]].drop_duplicates().copy()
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
    split_pos = {
        "train": trainval[trainval["dst_year"] <= val_year],
        "val": trainval[trainval["dst_year"] > val_year],
        "test": test_pos,
    }
    if len(split_pos["val"]) == 0 or len(test_pos) == 0:
        raise ValueError("Time split left validation or test empty.")

    real = set(zip(pairs["src"], pairs["dst"]))
    lo = min(year_of(n) for n in node_ids) - 1
    hi = max(year_of(n) for n in node_ids)
    bounds = {"train": (lo, val_year), "val": (val_year, split_year), "test": (split_year, hi)}
    hard_all = hard_negative_pairs(events, real) if hard_fraction > 0 else []
    log(f"  hard-negative pool: {len(hard_all):,} nearby non-cascade pairs")

    splits = {}
    for name, p in split_pos.items():
        a, b = bounds[name]
        n_hard = int(round(hard_fraction * len(p)))
        hard_pool = [(s, d) for s, d in hard_all if a < year_of(d) <= b]
        hard = rng.sample(hard_pool, min(n_hard, len(hard_pool)))
        dst_pool = [n for n in node_ids if a < year_of(n) <= b]
        rand = _random_negatives(p, dst_pool, real, len(p) - len(hard), rng)
        neg = pd.DataFrame(hard + rand, columns=["src", "dst"])
        neg["label"] = 0
        neg["hard"] = [1] * len(hard) + [0] * len(rand)
        p = p.assign(hard=0)
        df = pd.concat([p[["src", "dst", "label", "hard"]], neg], ignore_index=True)
        df["relation"] = [query_relation(type_of[s], type_of[d]) for s, d in zip(df["src"], df["dst"])]
        splits[name] = df

    def tensors(df):
        s = np.array([node2idx[x] for x in df["src"]])
        d = np.array([node2idx[x] for x in df["dst"]])
        return {
            "s": torch.tensor(s),
            "d": torch.tensor(d),
            "r": torch.tensor([rel2idx[x] for x in df["relation"]]),
            "t": torch.tensor([year_of(b) - year_of(a) for a, b in zip(df["src"], df["dst"])], dtype=torch.float32),
            "e": torch.tensor(nodes.edge(s, d)),
            "y": torch.tensor(df["label"].to_numpy(), dtype=torch.float32),
            "hard": df["hard"].to_numpy(),
        }

    T = {k: tensors(v) for k, v in splits.items()}
    mean_t = float(T["train"]["t"].mean())
    std_t = float(T["train"]["t"].std().clamp(min=1e-6))
    for v in T.values():
        v["t"] = (v["t"] - mean_t) / std_t

    if arch == "features":
        model = build_feature_model(nodes, len(RELATIONS))
        run = lambda b: model(b["s"], b["d"], b["t"], b["r"], b["e"])  # noqa: E731
    elif arch == "id":
        model = build_torch_model(len(node_ids), len(RELATIONS))
        run = lambda b: model(b["s"], b["d"], b["t"], b["r"])  # noqa: E731
    else:
        raise ValueError(f"unknown arch {arch!r}")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    def predict(split):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(run(T[split])).numpy(), T[split]["y"].numpy().astype(int)

    best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss = loss_fn(run(T["train"]), T["train"]["y"])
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
    metrics = {"arch": arch, "split_year": int(split_year), "val_year": int(val_year), "best_epoch": best_epoch, "threshold_from_val": round(threshold, 3)}
    for name in ("train", "val", "test"):
        p, y = predict(name)
        metrics[name] = _metrics(y, p, threshold)
        keep = (y == 1) | (T[name]["hard"] == 1)
        if (T[name]["hard"] == 1).any():
            metrics[f"{name}_hard_negatives_only"] = _metrics(y[keep], p[keep], threshold)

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
        nodes=nodes if arch == "features" else None,
    )
    return bundle, {"torch_state": model.state_dict(), "model": model, "tensors": T}
