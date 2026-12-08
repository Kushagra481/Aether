"""End-to-end smoke tests on synthetic GDIS-schema data."""
from __future__ import annotations

import importlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from aether_deploy import gdis
from aether_deploy.synthetic import make_gdis


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("art")
    from aether_deploy.train import main

    main(["--synthetic", "--out", str(out), "--epochs", "60"])
    return out


def _notebook_cascades(events: pd.DataFrame) -> set:
    """Literal port of notebook cell 6's double loop, for parity checking."""
    out = set()
    rows = events.sort_values("disasterno").to_dict("records")
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            if a["iso3"] != b["iso3"]:
                continue
            dy = int(b["year"]) - int(a["year"])
            if dy < 0:
                continue
            if dy == 0 and a["disastertype"] == b["disastertype"] and a["disastertype"] != "earthquake":
                continue
            if dy > gdis.TYPE_YEAR_WINDOW.get((a["disastertype"], b["disastertype"]), gdis.DEFAULT_YEAR_WINDOW):
                continue
            d = gdis.haversine(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
            if d > gdis.SPATIAL_RADIUS_KM or d < gdis.MIN_DISTANCE_KM:
                continue
            out.add((a["disasterno"], b["disasterno"]))
    return out


def test_vectorised_cascades_match_notebook_loop():
    df = make_gdis(n_events=400, seed=3)
    df.columns = [c.lower() for c in df.columns]
    events = gdis.build_events(df)
    pairs = gdis.detect_cascades(events)
    assert len(pairs) > 0
    assert set(zip(pairs["src"], pairs["dst"])) == _notebook_cascades(events)


def test_numpy_forward_matches_torch_features(artifacts):
    torch = pytest.importorskip("torch")
    from aether_deploy.tgnn import TGNNBundle, build_feature_model

    b = TGNNBundle.load(artifacts / "tgnn")
    assert b.arch == "features"
    m = build_feature_model(b.nodes, len(b.relations))
    m.load_state_dict(torch.load(artifacts / "tgnn" / "model.pt"))
    m.eval()
    rng = np.random.default_rng(0)
    s, d = rng.integers(0, len(b.node_ids), 50), rng.integers(0, len(b.node_ids), 50)
    r = rng.integers(0, len(b.relations), 50)
    t = rng.normal(size=50).astype(np.float32)
    e = b.nodes.edge(s, d)
    with torch.no_grad():
        ref = torch.sigmoid(m(torch.tensor(s), torch.tensor(d), torch.tensor(t), torch.tensor(r), torch.tensor(e))).numpy()
    assert np.allclose(b.net.proba(s, d, t, r, e), ref, atol=1e-5)
    # bundle.score goes through the same path
    ids = [b.node_ids[i] for i in s[:5]], [b.node_ids[i] for i in d[:5]]
    assert b.score(*ids, ["CausalRelation"] * 5).shape == (5,)


def test_numpy_forward_matches_torch_id_arch(tmp_path):
    torch = pytest.importorskip("torch")
    from aether_deploy.tgnn import NumpyTGNN, build_torch_model

    m = build_torch_model(40, 12).eval()
    net = NumpyTGNN({k: v.numpy() for k, v in m.state_dict().items()}, 16)
    assert net.arch == "id"
    rng = np.random.default_rng(1)
    s, d, r = rng.integers(0, 40, 20), rng.integers(0, 40, 20), rng.integers(0, 12, 20)
    t = rng.normal(size=20).astype(np.float32)
    with torch.no_grad():
        ref = torch.sigmoid(m(torch.tensor(s), torch.tensor(d), torch.tensor(t), torch.tensor(r))).numpy()
    assert np.allclose(net.proba(s, d, t, r), ref, atol=1e-5)


def test_hard_negatives_are_near_and_not_cascades():
    from aether_deploy.tgnn import hard_negative_pairs

    df = make_gdis(n_events=300, seed=7)
    df.columns = [c.lower() for c in df.columns]
    events = gdis.build_events(df)
    pairs = gdis.detect_cascades(events)
    real = set(zip(pairs["src"], pairs["dst"]))
    hard = hard_negative_pairs(events, real)
    ev = events.set_index("disasterno")
    assert hard and not (set(hard) & real)
    for a, b in hard[:200]:
        ra, rb = ev.loc[a], ev.loc[b]
        assert 0 <= rb.year - ra.year <= 3
        assert gdis.haversine(ra.latitude, ra.longitude, rb.latitude, rb.longitude) <= 500


def test_iim_matches_dense_notebook_formula(artifacts):
    from aether_deploy.iim import IIMBundle, run_iim

    iim = IIMBundle.load(artifacts / "iim")
    A = iim.A.toarray()
    assert np.allclose(A.sum(1), 1.2, atol=1e-4)  # row-normalised x 1.2 as in the notebook
    hist = run_iim(iim.A, 0)
    q, c = np.zeros(A.shape[0], np.float32), np.zeros(A.shape[0], np.float32)
    q[0] = c[0] = 1
    for _ in range(hist.shape[0] - 1):
        q = np.clip(0.85 * A @ q + 0.15 * c, 0, 1)
    assert np.allclose(hist[-1], q, atol=1e-5)


def test_api(artifacts, monkeypatch):
    monkeypatch.setenv("AETHER_ARTIFACTS", str(artifacts))
    import aether_deploy.service as svc

    importlib.reload(svc)
    from fastapi.testclient import TestClient

    c = TestClient(svc.app)
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["fire"] is not None

    pairs = pd.read_csv(artifacts / "graph" / "cascade_pairs.csv", dtype=str)
    src, dst = pairs.iloc[0]["src"], pairs.iloc[0]["dst"]
    r = c.post("/cascade/score", json={"src": src, "dst": dst}).json()
    assert 0 <= r["probability"] <= 1 and r["observed_in_gdis_rules"] is True
    assert {"p_value_cascade", "conformal_confidence", "verdict"} <= r.keys()

    r = c.post("/cascade/predict", json={"src": src, "top_k": 5}).json()
    probs = [x["probability"] for x in r["candidates"]]
    assert probs == sorted(probs, reverse=True) and len(probs) <= 5

    r = c.post("/iim/simulate", json={"source": src, "top_k": 3}).json()
    assert r["source_trajectory"][0] == 1.0 and len(r["top_affected"]) == 3

    calm = {"GAS_MQ7": 150, "temp": 24, "humidity": 60, "mq2_reading": 300, "mq11_reading": 200}
    hot = {"GAS_MQ7": 900, "temp": 55, "humidity": 20, "mq2_reading": 3000, "mq11_reading": 2500}
    res = c.post("/fire/alert", json={"readings": [calm, hot]}).json()["results"]
    assert res[1]["level"] == "DANGER" and res[1]["score"] > res[0]["score"]

    assert c.post("/cascade/score", json={"src": "nope", "dst": dst}).status_code == 404

    rrd = c.get("/viz/cascade.rrd")
    assert rrd.status_code == 200 and len(rrd.content) > 100_000


def test_rerun_recording(artifacts, tmp_path):
    from aether_deploy.viz_rerun import arc, build_recording

    p = np.array([1.0, 0, 0])
    q = np.array([0, 1.0, 0])
    a = arc(p, q, 0.1)
    assert np.allclose(a[0], p) and np.allclose(a[-1], q)
    assert math.isclose(np.linalg.norm(a[len(a) // 2]), 1.1, rel_tol=0.01)

    out = tmp_path / "c.rrd"
    info = build_recording(artifacts, rrd_path=out)
    assert out.stat().st_size > 100_000
    assert info["iim_source"] and info["predict_source"]
    json.dumps(info)


def test_export_from_notebook_objects(tmp_path):
    """Exporter accepts the notebook's in-memory objects (subset node set, 11 relations)."""
    torch = pytest.importorskip("torch")
    from aether_deploy.export_notebook import export_from_notebook
    from aether_deploy.service import Models
    from aether_deploy.tgnn import build_torch_model

    df = make_gdis(n_events=300, seed=5)
    df.columns = [c.lower() for c in df.columns]
    events = gdis.build_events(df)
    p = gdis.detect_cascades(events)
    cascade_pairs = [(a, b, d, 365, y) for a, b, d, y in p[["src", "dst", "distance_km", "year_delta"]].itertuples(index=False)]
    nodes = sorted(set(p["src"]) | set(p["dst"]))  # notebook: only cascade nodes
    node2idx = {n: i for i, n in enumerate(nodes)}
    rels = ["CausalRelation", "EnhancingRelation", "HomologyRelation", "Spatial_Adjacent", "Spatial_Direction",
            "Spatial_Distance", "SubordinateRelation", "Temporal_CoStarting", "Temporal_Connect", "Temporal_Disjoint", "no_cascade"]
    rel2idx = {r: i for i, r in enumerate(rels)}
    model = build_torch_model(len(nodes), len(rels))
    export_from_notebook(
        tmp_path, events=events, cascade_pairs=cascade_pairs, tgnn_model=model, node2idx=node2idx, rel2idx=rel2idx,
        mean_t=torch.tensor(0.4), std_t=torch.tensor(7.8), cal_pos_nonconf=np.random.rand(20), cal_neg_nonconf=np.random.rand(20),
    )
    m = Models(tmp_path)
    prob = m.tgnn.score([nodes[0]], [nodes[1]], ["CausalRelation"])
    assert prob.shape == (1,) and m.fire is None


def test_landing_and_viewer_routes(artifacts, monkeypatch, tmp_path):
    (tmp_path / "wv").mkdir()
    (tmp_path / "wv" / "index.js").write_text("export class WebViewer {}")
    monkeypatch.setenv("AETHER_ARTIFACTS", str(artifacts))
    monkeypatch.setenv("AETHER_WEB_VIEWER_DIR", str(tmp_path / "wv"))
    monkeypatch.setenv("AETHER_RRD_CACHE", str(tmp_path / "cache"))
    import aether_deploy.service as svc

    importlib.reload(svc)
    from fastapi.testclient import TestClient

    c = TestClient(svc.app)
    assert "synthetic" in c.get("/").text
    v = c.get("/viewer", params={"year_from": 1990})
    assert v.status_code == 200 and "./viz/cascade.rrd?year_from=1990" in v.text
    assert c.get("/rerun-web-viewer/index.js").status_code == 200
    a = c.get("/viz/cascade.rrd").content
    assert c.get("/viz/cascade.rrd").content == a  # served from cache
    assert len(list((tmp_path / "cache").glob("*.rrd"))) == 1
    assert c.get("/viz/cascade.rrd", params={"iim_source": "nope"}).status_code == 404
