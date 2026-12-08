"""FastAPI service for the deployed models.

    AETHER_ARTIFACTS=artifacts uvicorn aether_deploy.service:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health                     model status + metrics
  GET  /events                     browse GDIS events (filters: country, year, type)
  POST /cascade/score              TGNN probability + conformal p-values for src -> dst
  POST /cascade/predict            rank likely follow-on disasters for a source event
  POST /iim/simulate               IIM inoperability propagation from a source event
  POST /fire/alert                 Isolation Forest alert for one or more sensor readings
  GET  /viz/cascade.rrd            Rerun 3D recording of the cascade graph (+ optional IIM run)
"""
from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .fire import FireModel
from .gdis import bearing_direction, haversine_np, query_relation
from .iim import IIMBundle
from .tgnn import TGNNBundle

ART = Path(os.environ.get("AETHER_ARTIFACTS", "artifacts"))


class Models:
    def __init__(self, root: Path):
        self.root = root
        self.events = pd.read_csv(root / "graph" / "events.csv", dtype={"disasterno": str})
        self.pairs = pd.read_csv(root / "graph" / "cascade_pairs.csv", dtype={"src": str, "dst": str})
        self.ev = self.events.set_index("disasterno")
        self.tgnn = TGNNBundle.load(root / "tgnn")
        self.iim = IIMBundle.load(root / "iim")
        fp = root / "fire" / "model.joblib"
        self.fire = FireModel.load(fp) if fp.exists() else None
        mf = root / "manifest.json"
        self.manifest = json.loads(mf.read_text()) if mf.exists() else {}

    def event(self, dno: str) -> dict:
        if dno not in self.ev.index:
            raise HTTPException(404, f"unknown disasterno {dno!r}")
        r = self.ev.loc[dno]
        return {
            "disasterno": dno,
            "type": r["disastertype"],
            "country": r["country"],
            "iso3": r["iso3"],
            "admin1": r["admin1"] if isinstance(r["admin1"], str) else "",
            "year": int(r["year"]),
            "latitude": round(float(r["latitude"]), 4),
            "longitude": round(float(r["longitude"]), 4),
        }


@lru_cache(maxsize=1)
def models() -> Models:
    return Models(ART)


app = FastAPI(title="Aether cascade + fire-alert models", version="1.0.0")


# ─────────────────────────────── schemas ───────────────────────────────


class ScoreRequest(BaseModel):
    src: str = Field(..., examples=["2008-0077"])
    dst: str = Field(..., examples=["2009-0023"])
    relation: Optional[str] = Field(None, description="defaults to the type-pair rule relation")


class PredictRequest(BaseModel):
    src: str
    top_k: int = 10
    max_distance_km: float = 500.0
    max_year_delta: int = 3
    same_country: bool = False


class IIMRequest(BaseModel):
    source: str
    steps: int = 30
    alpha: float = 0.85
    top_k: int = 10


class SensorReading(BaseModel):
    GAS_MQ7: float
    temp: float
    humidity: float
    mq2_reading: float
    mq11_reading: float


class FireRequest(BaseModel):
    readings: list[SensorReading]


# ─────────────────────────────── routes ───────────────────────────────


@app.get("/health")
def health():
    m = models()
    return {
        "status": "ok",
        "events": len(m.events),
        "cascade_pairs": len(m.pairs),
        "tgnn": {"nodes": len(m.tgnn.node_ids), "threshold": m.tgnn.threshold, "metrics": m.tgnn.metrics},
        "iim": {"nodes": m.iim.A.shape[0], "nnz": int(m.iim.A.nnz), **m.iim.params},
        "fire": m.fire.stats if m.fire else None,
        "data_source": m.manifest.get("source"),
    }


@app.get("/events")
def list_events(
    country: Optional[str] = None,
    year: Optional[int] = None,
    type: Optional[str] = Query(None, description="flood | earthquake | landslide | ..."),
    limit: int = 100,
):
    df = models().events
    if country:
        c = country.upper()
        df = df[(df["iso3"].str.upper() == c) | (df["country"].str.upper() == c)]
    if year is not None:
        df = df[df["year"] == year]
    if type:
        df = df[df["disastertype"] == type.lower()]
    return {"count": int(len(df)), "events": df.head(limit).to_dict("records")}


@app.post("/cascade/score")
def cascade_score(req: ScoreRequest):
    m = models()
    a, b = m.event(req.src), m.event(req.dst)
    if req.src not in m.tgnn.node2idx or req.dst not in m.tgnn.node2idx:
        raise HTTPException(422, "event not in the TGNN node set")
    rel = req.relation or query_relation(a["type"], b["type"])
    if rel not in m.tgnn.rel2idx:
        raise HTTPException(422, f"unknown relation {rel!r}; choose from {m.tgnn.relations}")
    p = float(m.tgnn.score([req.src], [req.dst], [rel])[0])
    observed = bool(((m.pairs["src"] == req.src) & (m.pairs["dst"] == req.dst)).any())
    return {
        "src": a,
        "dst": b,
        "relation": rel,
        "distance_km": round(float(haversine_np(a["latitude"], a["longitude"], b["latitude"], b["longitude"])), 1),
        "year_delta": b["year"] - a["year"],
        "direction": bearing_direction(a["latitude"], a["longitude"], b["latitude"], b["longitude"]),
        "probability": round(p, 4),
        "is_cascade": p > m.tgnn.threshold,
        "threshold": m.tgnn.threshold,
        "observed_in_gdis_rules": observed,
        **m.tgnn.conformal(p),
    }


def predict_candidates(m: Models, req: PredictRequest) -> pd.DataFrame:
    a = m.event(req.src)
    ev = m.events
    dy = ev["year"] - a["year"]
    dist = haversine_np(a["latitude"], a["longitude"], ev["latitude"].to_numpy(), ev["longitude"].to_numpy())
    mask = (dy >= 0) & (dy <= req.max_year_delta) & (dist <= req.max_distance_km) & (ev["disasterno"] != req.src)
    if req.same_country:
        mask &= ev["iso3"] == a["iso3"]
    cand = ev[mask].copy()
    cand["distance_km"] = dist[mask.to_numpy()]
    if cand.empty:
        return cand
    rels = [query_relation(a["type"], t) for t in cand["disastertype"]]
    cand["relation"] = rels
    cand["probability"] = m.tgnn.score([req.src] * len(cand), cand["disasterno"].tolist(), rels)
    return cand.sort_values("probability", ascending=False).head(req.top_k)


@app.post("/cascade/predict")
def cascade_predict(req: PredictRequest):
    m = models()
    cand = predict_candidates(m, req)
    out = [
        {
            **m.event(r.disasterno),
            "relation": r.relation,
            "distance_km": round(float(r.distance_km), 1),
            "probability": round(float(r.probability), 4),
            "is_cascade": bool(r.probability > m.tgnn.threshold),
        }
        for r in cand.itertuples()
    ]
    return {"source": m.event(req.src), "threshold": m.tgnn.threshold, "candidates": out}


@app.post("/iim/simulate")
def iim_simulate(req: IIMRequest):
    m = models()
    src = m.event(req.source)
    if req.source not in m.iim.node2idx:
        raise HTTPException(422, "event not in the IIM node set")
    hist, order = m.iim.simulate(req.source, steps=req.steps, alpha=req.alpha, top_k=req.top_k)
    s = m.iim.node2idx[req.source]
    q = hist[-1]
    return {
        "source": src,
        "steps_run": int(hist.shape[0] - 1),
        "source_trajectory": [round(float(v), 5) for v in hist[:, s]],
        "mean_trajectory": [round(float(v), 6) for v in hist.mean(axis=1)],
        "n_affected_q_gt_0.01": int((q > 0.01).sum()),
        "top_affected": [
            {
                **m.event(m.iim.node_ids[i]),
                "final_q": round(float(q[i]), 5),
                "trajectory": [round(float(v), 6) for v in hist[:, i]],
            }
            for i in order
        ],
    }


@app.post("/fire/alert")
def fire_alert(req: FireRequest):
    m = models()
    if m.fire is None:
        raise HTTPException(503, "fire model not trained (train with --sensors)")
    return {"results": m.fire.alert([r.model_dump() for r in req.readings])}


@app.get("/viz/cascade.rrd")
def viz_rrd(
    iim_source: Optional[str] = Query(None, description="event to run the IIM propagation from"),
    predict_source: Optional[str] = Query(None, description="event to draw TGNN predicted links from"),
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
):
    from .viz_rerun import build_recording

    tmp = Path(tempfile.mkdtemp()) / "aether_cascade.rrd"
    build_recording(
        ART,
        rrd_path=tmp,
        iim_source=iim_source,
        predict_source=predict_source,
        year_range=(year_from, year_to),
    )
    return FileResponse(tmp, media_type="application/octet-stream", filename="aether_cascade.rrd")
