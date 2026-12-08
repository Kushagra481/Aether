"""Export the models trained *inside* ml/Final_stuff.ipynb into the deploy bundle.

Use this if you'd rather ship the exact weights from your Kaggle run instead
of retraining with ``python -m aether_deploy.train``.

Important: cell 44 rebinds ``model`` to the IsolationForest, which throws the
TGNN away. Run ``tgnn_model = model`` right after cell 33 (before the IIM /
Isolation Forest cells), then at the end of the notebook:

    import sys; sys.path.insert(0, "/kaggle/working/Aether")   # where the repo is
    from aether_deploy.export_notebook import export_from_notebook
    export_from_notebook(
        "/kaggle/working/artifacts",
        events=events, cascade_pairs=cascade_pairs, chain_groups=chain_groups,
        tgnn_model=tgnn_model, node2idx=node2idx, rel2idx=rel2idx,
        mean_t=mean_t, std_t=std_t,
        cal_pos_nonconf=cal_pos_nonconf, cal_neg_nonconf=cal_neg_nonconf,
        fire_forest=model, fire_scaler=scaler, fire_threshold=threshold,
    )

Then download /kaggle/working/artifacts and point the service at it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .fire import FEATURES, FireModel
from .gdis import build_chains, query_relation
from .iim import build_iim
from .tgnn import NumpyTGNN, TGNNBundle


def export_from_notebook(
    out,
    *,
    events: pd.DataFrame,
    cascade_pairs: list,
    tgnn_model,
    node2idx: dict,
    rel2idx: dict,
    mean_t,
    std_t,
    cal_pos_nonconf,
    cal_neg_nonconf,
    chain_groups=None,
    threshold: float = 0.5,
    fire_forest=None,
    fire_scaler=None,
    fire_threshold=None,
):
    out = Path(out)
    (out / "graph").mkdir(parents=True, exist_ok=True)

    ev = events[["disasterno", "year", "disastertype", "iso3", "country", "admin1", "latitude", "longitude"]].copy()
    ev["year"] = ev["year"].astype(int)
    ev.to_csv(out / "graph" / "events.csv", index=False)
    types = dict(zip(ev["disasterno"], ev["disastertype"]))

    pairs = pd.DataFrame(
        [(a, b, float(d), int(y)) for a, b, d, _days, y in cascade_pairs],
        columns=["src", "dst", "distance_km", "year_delta"],
    )
    pairs["src_type"] = pairs["src"].map(types)
    pairs["dst_type"] = pairs["dst"].map(types)
    pairs["relation"] = [query_relation(a, b) for a, b in zip(pairs["src_type"], pairs["dst_type"])]
    pairs.to_csv(out / "graph" / "cascade_pairs.csv", index=False)
    chains = [sorted(c) for c in chain_groups] if chain_groups is not None else build_chains(pairs)
    chains.sort(key=lambda c: (-len(c), c[0]))
    (out / "graph" / "chains.json").write_text(json.dumps(chains))

    state = {k: v.detach().cpu().numpy() for k, v in tgnn_model.state_dict().items()}
    node_ids = [n for n, _ in sorted(node2idx.items(), key=lambda kv: kv[1])]
    relations = [r for r, _ in sorted(rel2idx.items(), key=lambda kv: kv[1])]
    as_float = lambda x: float(x.item() if hasattr(x, "item") else x)  # noqa: E731
    bundle = TGNNBundle(
        net=NumpyTGNN(state, time_dim=tgnn_model.time_enc.dim),
        node_ids=node_ids,
        relations=relations,
        mean_t=as_float(mean_t),
        std_t=as_float(std_t),
        threshold=float(threshold),
        cal_pos_nonconf=np.asarray(cal_pos_nonconf, np.float32),
        cal_neg_nonconf=np.asarray(cal_neg_nonconf, np.float32),
        metrics={"source": "exported from Final_stuff.ipynb"},
    )
    bundle.save(out / "tgnn", torch_state=tgnn_model.state_dict())

    iim = build_iim(ev)
    iim.save(out / "iim")

    if fire_forest is not None and fire_scaler is not None and fire_threshold is not None:
        FireModel(fire_scaler, fire_forest, float(fire_threshold), list(FEATURES)).save(out / "fire" / "model.joblib")

    (out / "manifest.json").write_text(
        json.dumps({"created_unix": int(time.time()), "source": "Final_stuff.ipynb export"}, indent=2)
    )
    print(f"exported -> {out}")
