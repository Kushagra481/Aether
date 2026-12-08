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
  GET  /viewer                     Rerun web viewer showing that recording (needs AETHER_WEB_VIEWER_DIR)
  GET  /                           landing page
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import threading
from urllib.parse import urlencode
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .fire import FireModel
from .gdis import bearing_direction, haversine_np, query_relation
from .iim import IIMBundle
from .tgnn import TGNNBundle

ART = Path(os.environ.get("AETHER_ARTIFACTS", "artifacts"))
WEB_VIEWER_DIR = os.environ.get("AETHER_WEB_VIEWER_DIR")  # unpacked @rerun-io/web-viewer npm package
RRD_CACHE = Path(os.environ.get("AETHER_RRD_CACHE", "/tmp/aether_rrd_cache"))
_rrd_lock = threading.Lock()  # the Rerun SDK logs to a global recording stream
mimetypes.add_type("application/wasm", ".wasm")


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
if WEB_VIEWER_DIR and Path(WEB_VIEWER_DIR).is_dir():
    app.mount("/rerun-web-viewer", StaticFiles(directory=WEB_VIEWER_DIR), name="rerun-web-viewer")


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
        raise HTTPException(503, "fire alert model is not deployed: no sensor data (sensor_data.xlsx) was provided for training. Retrain with --sensors to enable it.")
    return {"results": m.fire.alert([r.model_dump() for r in req.readings])}


def rrd_file(iim_source=None, predict_source=None, year_from=None, year_to=None) -> Path:
    """Build (or reuse) the Rerun recording for these parameters."""
    from .viz_rerun import build_recording

    params = {"iim": iim_source, "pred": predict_source, "y0": year_from, "y1": year_to}
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    out = RRD_CACHE / f"cascade_{key}.rrd"
    with _rrd_lock:
        if not out.exists():
            m = models()
            for name, dno in (("iim_source", iim_source), ("predict_source", predict_source)):
                if dno is not None and dno not in m.ev.index:
                    raise HTTPException(404, f"unknown {name} {dno!r}")
            RRD_CACHE.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            build_recording(ART, rrd_path=tmp, iim_source=iim_source, predict_source=predict_source, year_range=(year_from, year_to))
            tmp.replace(out)
    return out


@app.get("/viz/cascade.rrd")
def viz_rrd(
    iim_source: Optional[str] = Query(None, description="event to run the IIM propagation from"),
    predict_source: Optional[str] = Query(None, description="event to draw TGNN predicted links from"),
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
):
    path = rrd_file(iim_source, predict_source, year_from, year_to)
    return FileResponse(path, media_type="application/octet-stream", filename="aether_cascade.rrd")


_VIEWER_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Aether · 3D cascade viewer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>html,body{margin:0;height:100%;background:#080c12;overflow:hidden}#app{position:absolute;inset:0}</style>
</head><body><div id="app"></div>
<script type="module">
import { WebViewer } from "./rerun-web-viewer/index.js";
const viewer = new WebViewer();
await viewer.start(new URL("RRD_URL", location.href).href, document.getElementById("app"),
                   { width: "100vw", height: "100vh", hideWelcomeScreen: true });
</script></body></html>"""


@app.get("/viewer", response_class=HTMLResponse)
def viewer(
    iim_source: Optional[str] = None,
    predict_source: Optional[str] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
):
    if not (WEB_VIEWER_DIR and Path(WEB_VIEWER_DIR).is_dir()):
        raise HTTPException(503, "web viewer assets not installed; download /viz/cascade.rrd and open it with `rerun`")
    q = {k: v for k, v in dict(iim_source=iim_source, predict_source=predict_source, year_from=year_from, year_to=year_to).items() if v is not None}
    return _VIEWER_HTML.replace("RRD_URL", "./viz/cascade.rrd" + ("?" + urlencode(q) if q else ""))


@app.get("/", response_class=HTMLResponse)
def index():
    m = models()
    t = m.tgnn.metrics.get("test", {})
    src = m.manifest.get("source")
    warn = "<p class=w>⚠️ Demo bundle trained on <b>synthetic</b> data — predictions are meaningless.</p>" if src == "synthetic" else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Aether</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#1b2228}}
a{{color:#1565c0}}code{{background:#eef2f5;padding:1px 5px;border-radius:4px}}.w{{background:#fff4e5;padding:8px 12px;border-radius:6px}}</style></head><body>
<h1>Aether — disaster cascade models</h1>{warn}
<p>{len(m.events):,} GDIS events · {len(m.pairs):,} cascade links · TGNN test ROC-AUC {t.get("roc_auc", "n/a")}</p>
<ul>
<li><a href="./viewer"><b>3D cascade viewer</b></a> (Rerun): globe + space-time cube; switch the timeline to <code>iim_step</code> for the IIM spread</li>
<li><a href="./docs">API docs</a>: <code>/cascade/score</code>, <code>/cascade/predict</code>, <code>/iim/simulate</code>, <code>/fire/alert</code></li>
<li><a href="./viz/cascade.rrd">Download the recording</a> (<code>rerun aether_cascade.rrd</code>)</li>
<li><a href="./health">Health &amp; model metrics</a></li>
{"" if m.fire else "<li><code>/fire/alert</code> is disabled: the Isolation Forest needs sensor data that wasn't provided.</li>"}
</ul></body></html>"""
