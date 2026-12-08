"""3D cascade visualisation with Rerun (https://rerun.io).

Two 3D spaces, one recording:

  globe/   Earth (ocean sphere, Natural Earth coastlines, graticule) with
           * every GDIS focus event as a point, coloured by disaster type
           * detected cascade links as great-circle arcs lifted off the surface,
             coloured by the TGNN probability for that link
           * TGNN predicted follow-on disasters for one source event
           * IIM inoperability propagation as radial spikes (timeline iim_step)

  cube/    Space-time cube: x = longitude, y = latitude, z = year.
           Cascade chains become 3D paths climbing through time; the base
           plane carries the coastlines; a frame marks the current year.

Timelines
  year      1960..2018: events of the year light up, links landing that year
            are highlighted, the cube's year plane moves up.
  iim_step  0..T: IIM propagation from the chosen singular disaster.

Usage
  python -m aether_deploy.viz_rerun --artifacts artifacts --save cascade.rrd
  python -m aether_deploy.viz_rerun --artifacts artifacts --spawn      # native viewer
  python -m aether_deploy.viz_rerun --artifacts artifacts --serve      # web viewer
  rerun cascade.rrd                                                    # open a saved file
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb

from .gdis import TYPE_COLORS, query_relation
from .iim import IIMBundle
from .tgnn import TGNNBundle

ASSETS = Path(__file__).parent / "assets"
TYPES = ["flood", "earthquake", "landslide", "dry mass movement", "wildfire", "storm", "volcanic activity"]
TYPE_ID = {t: i + 1 for i, t in enumerate(TYPES)}

CUBE_XY = 0.1  # degrees -> cube units
CUBE_Z = 0.25  # years   -> cube units
YEAR0 = 1960


# ─────────────────────────────── helpers ───────────────────────────────


def hex_rgb(h: str) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def to_xyz(lat, lon, r=1.0) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)], -1)


def to_cube(lat, lon, year) -> np.ndarray:
    return np.stack(
        [np.asarray(lon, float) * CUBE_XY, np.asarray(lat, float) * CUBE_XY, (np.asarray(year, float) - YEAR0) * CUBE_Z],
        -1,
    )


def arc(p, q, lift, n=24) -> np.ndarray:
    """Great-circle arc between unit vectors p and q, lifted by `lift` at mid-span."""
    p, q = p / np.linalg.norm(p), q / np.linalg.norm(q)
    omega = np.arccos(np.clip(p @ q, -1.0, 1.0))
    s = np.linspace(0.0, 1.0, n)
    if omega < 1e-9:
        pts = np.repeat(p[None], n, 0)
    else:
        pts = (np.sin((1 - s) * omega)[:, None] * p + np.sin(s * omega)[:, None] * q) / np.sin(omega)
    return pts * (1.0 + lift * np.sin(np.pi * s))[:, None]


def heat(v: np.ndarray) -> np.ndarray:
    """0..1 -> dark purple .. orange .. pale yellow (inferno-like), uint8 RGB."""
    stops = np.array([[40, 11, 84], [120, 28, 109], [187, 55, 84], [237, 105, 37], [251, 180, 26], [252, 255, 164]], float)
    v = np.clip(np.asarray(v, float), 0, 1) * (len(stops) - 1)
    i = np.minimum(v.astype(int), len(stops) - 2)
    f = (v - i)[:, None]
    return ((1 - f) * stops[i] + f * stops[i + 1]).astype(np.uint8)


def sphere_mesh(r=0.995, n_lat=48, n_lon=96):
    lat = np.linspace(-90, 90, n_lat + 1)
    lon = np.linspace(-180, 180, n_lon + 1)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    verts = to_xyz(LA.ravel(), LO.ravel(), r)
    tris = []
    w = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
            tris += [[a, b, d], [a, d, c]]
    return verts, np.array(tris, np.uint32), verts / r


def coastlines() -> list[np.ndarray]:
    data = json.loads((ASSETS / "coastlines_110m.json").read_text())
    return [np.array(l, float) for l in data["lines"]]


def label_of(r) -> str:
    adm = r.admin1 if isinstance(r.admin1, str) and r.admin1 else ""
    place = ", ".join(x for x in (adm, r.country) if x)
    return f"{r.disastertype.title()} · {place} · {r.year} [{r.disasterno}]"


# ─────────────────────────────── scene ───────────────────────────────


def log_static_scene(events: pd.DataFrame):
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "/",
        rr.AnnotationContext(
            [rr.AnnotationInfo(id=TYPE_ID[t], label=t.title(), color=hex_rgb(TYPE_COLORS.get(t, "#888888"))) for t in TYPES]
        ),
        static=True,
    )

    # globe
    v, f, nrm = sphere_mesh()
    rr.log("globe/earth/ocean", rr.Mesh3D(vertex_positions=v, triangle_indices=f, vertex_normals=nrm, albedo_factor=[14, 34, 58, 255]), static=True)
    coast = coastlines()
    rr.log("globe/earth/coastlines", rr.LineStrips3D([to_xyz(l[:, 1], l[:, 0], 1.001) for l in coast], colors=[[150, 180, 170]], radii=rr.Radius.ui_points(1.0)), static=True)
    grat = [to_xyz(np.full(181, la), np.linspace(-180, 180, 181), 1.0005) for la in range(-60, 61, 30)]
    grat += [to_xyz(np.linspace(-90, 90, 91), np.full(91, lo), 1.0005) for lo in range(-180, 180, 30)]
    rr.log("globe/earth/graticule", rr.LineStrips3D(grat, colors=[[45, 70, 90]], radii=rr.Radius.ui_points(0.5)), static=True)

    # cube base: coastlines on the year-0 plane + bounding frame
    rr.log("cube/base/coastlines", rr.LineStrips3D([to_cube(l[:, 1], l[:, 0], np.full(len(l), YEAR0)) for l in coast], colors=[[110, 140, 130]], radii=rr.Radius.ui_points(0.8)), static=True)
    y_max = int(events["year"].max())
    rr.log("cube/base/frame", rr.Boxes3D(centers=[[0, 0, (y_max - YEAR0) * CUBE_Z / 2]], half_sizes=[[180 * CUBE_XY, 90 * CUBE_XY, (y_max - YEAR0) * CUBE_Z / 2]], colors=[[60, 75, 85]], radii=rr.Radius.ui_points(0.6)), static=True)
    ticks = list(range(YEAR0, y_max + 1, 10))
    rr.log("cube/base/year_axis", rr.Points3D([[-180 * CUBE_XY, -90 * CUBE_XY, (y - YEAR0) * CUBE_Z] for y in ticks], labels=[str(y) for y in ticks], colors=[[200, 200, 200]], radii=rr.Radius.ui_points(3.0)), static=True)

    # every event, dim, for context
    cls = events["disastertype"].map(TYPE_ID).fillna(0).astype(int).to_numpy()
    labels = [label_of(r) for r in events.itertuples()]
    rr.log("globe/events/all", rr.Points3D(to_xyz(events["latitude"], events["longitude"], 1.003), class_ids=cls, radii=rr.Radius.ui_points(2.0), labels=labels, show_labels=False), static=True)
    rr.log("cube/events", rr.Points3D(to_cube(events["latitude"], events["longitude"], events["year"]), class_ids=cls, radii=rr.Radius.ui_points(2.5), labels=labels, show_labels=False), static=True)


def log_cascades(events: pd.DataFrame, pairs: pd.DataFrame, chains: list, tgnn: TGNNBundle | None):
    if pairs.empty:
        return pairs
    ev = events.set_index("disasterno")
    a, b = ev.loc[pairs["src"]], ev.loc[pairs["dst"]]
    pa = to_xyz(a["latitude"], a["longitude"])
    pb = to_xyz(b["latitude"], b["longitude"])
    lift = 0.015 + 0.012 * pairs["year_delta"].to_numpy()
    strips = [arc(p, q, l) for p, q, l in zip(pa, pb, lift)]

    pairs = pairs.copy()
    if tgnn is not None:
        ok = pairs["src"].isin(tgnn.node2idx) & pairs["dst"].isin(tgnn.node2idx)
        pairs["tgnn_prob"] = np.nan
        pairs.loc[ok, "tgnn_prob"] = tgnn.score(pairs.loc[ok, "src"].tolist(), pairs.loc[ok, "dst"].tolist(), pairs.loc[ok, "relation"].tolist())
        colors = heat(pairs["tgnn_prob"].fillna(0).to_numpy())
        labels = [f"{s} → {d} · {r} · Δ{y}y · {km:.0f} km · TGNN p={p:.2f}" for s, d, r, y, km, p in pairs[["src", "dst", "relation", "year_delta", "distance_km", "tgnn_prob"]].itertuples(index=False)]
    else:
        colors = np.array([[230, 120, 60]] * len(pairs), np.uint8)
        labels = [f"{s} → {d} · {r}" for s, d, r in pairs[["src", "dst", "relation"]].itertuples(index=False)]

    rr.log("globe/cascades/all", rr.LineStrips3D(strips, colors=colors, radii=rr.Radius.ui_points(1.2), labels=labels, show_labels=False), static=True)

    # space-time cube: straight segments src(year) -> dst(year)
    ca = to_cube(a["latitude"], a["longitude"], a["year"])
    cb = to_cube(b["latitude"], b["longitude"], b["year"])
    rr.log("cube/cascades", rr.LineStrips3D(np.stack([ca, cb], 1), colors=colors, radii=rr.Radius.ui_points(1.5), labels=labels, show_labels=False), static=True)

    # largest chains, each its own entity so it can be toggled / selected
    for k, chain in enumerate(chains[:12]):
        sub = ev.loc[chain].sort_values("year")
        types = ", ".join(sorted(sub["disastertype"].unique()))
        name = f"chain {k + 1:02d}: {len(chain)} events · {sub['country'].iloc[0]} · {sub['year'].min()}–{sub['year'].max()} · {types}"
        cpts = to_cube(sub["latitude"], sub["longitude"], sub["year"])
        rr.log(f"cube/chains/chain_{k + 1:02d}", rr.Points3D(cpts, class_ids=sub["disastertype"].map(TYPE_ID).to_numpy(), radii=rr.Radius.ui_points(5.0), labels=[label_of(r) for r in sub.reset_index().itertuples()], show_labels=False), static=True)
        rr.log(f"cube/chains/chain_{k + 1:02d}/label", rr.Points3D([cpts[-1] + [0, 0, 0.3]], labels=[name], radii=0.0001, show_labels=(k == 0)), static=True)
        g = sub.reset_index()
        rr.log(f"globe/chains/chain_{k + 1:02d}", rr.Points3D(to_xyz(g["latitude"], g["longitude"], 1.006), class_ids=g["disastertype"].map(TYPE_ID).to_numpy(), radii=rr.Radius.ui_points(4.0), labels=[name] + [""] * (len(g) - 1), show_labels=False), static=True)
    return pairs.assign(_strip=strips)


def log_year_timeline(events: pd.DataFrame, pairs: pd.DataFrame, year_range):
    y0 = year_range[0] or int(events["year"].min())
    y1 = year_range[1] or int(events["year"].max())
    for year in range(y0, y1 + 1):
        rr.set_time("year", sequence=year)
        now = events[events["year"] == year]
        recent = events[(events["year"] < year) & (events["year"] >= year - 2)]
        rr.log("globe/events/this_year", rr.Points3D(to_xyz(now["latitude"], now["longitude"], 1.008), class_ids=now["disastertype"].map(TYPE_ID).to_numpy(), radii=rr.Radius.ui_points(6.0), labels=[label_of(r) for r in now.itertuples()], show_labels=False))
        rr.log("globe/events/last_2_years", rr.Points3D(to_xyz(recent["latitude"], recent["longitude"], 1.006), colors=[[170, 170, 170]], radii=rr.Radius.ui_points(3.0)))
        landing = pairs[pairs["dst"].map(dict(zip(events["disasterno"], events["year"]))) == year] if not pairs.empty else pairs
        if len(landing):
            rr.log("globe/cascades/landing_this_year", rr.LineStrips3D(list(landing["_strip"]), colors=[[255, 214, 90]], radii=rr.Radius.ui_points(3.0)))
        else:
            rr.log("globe/cascades/landing_this_year", rr.Clear(recursive=False))
        z = (year - YEAR0) * CUBE_Z
        rr.log("cube/now", rr.LineStrips3D([[[-18, -9, z], [18, -9, z], [18, 9, z], [-18, 9, z], [-18, -9, z]]], colors=[[255, 214, 90]], radii=rr.Radius.ui_points(1.5), labels=[str(year)], show_labels=True))
        rr.log("cube/events_this_year", rr.Points3D(to_cube(now["latitude"], now["longitude"], now["year"]), class_ids=now["disastertype"].map(TYPE_ID).to_numpy(), radii=rr.Radius.ui_points(6.0), labels=[label_of(r) for r in now.itertuples()], show_labels=False))
        for t in TYPES:
            c = int((now["disastertype"] == t).sum())
            if c or t in set(events["disastertype"]):
                rr.log(f"stats/per_year/events/{t.replace(' ', '_')}", rr.Scalars(c))
        rr.log("stats/per_year/cascade_links_landing", rr.Scalars(len(landing)))


def log_predictions(events: pd.DataFrame, tgnn: TGNNBundle, source: str, top_k=15, max_km=500.0, max_dy=3):
    ev = events.set_index("disasterno")
    if source not in ev.index or source not in tgnn.node2idx:
        print(f"[viz] predict source {source!r} unknown, skipping")
        return
    s = ev.loc[source]
    from .gdis import haversine_np

    dist = haversine_np(s["latitude"], s["longitude"], events["latitude"].to_numpy(), events["longitude"].to_numpy())
    dy = events["year"].to_numpy() - s["year"]
    cand = events[(dy >= 0) & (dy <= max_dy) & (dist <= max_km) & (events["disasterno"] != source) & events["disasterno"].isin(tgnn.node2idx)].copy()
    if cand.empty:
        print(f"[viz] no candidates within {max_km} km / {max_dy} y of {source}")
        return
    rels = [query_relation(s["disastertype"], t) for t in cand["disastertype"]]
    cand["p"] = tgnn.score([source] * len(cand), cand["disasterno"].tolist(), rels)
    cand = cand.sort_values("p", ascending=False).head(top_k)
    p0 = to_xyz(s["latitude"], s["longitude"])
    strips = [arc(p0, to_xyz(r.latitude, r.longitude), 0.03 + 0.08 * r.p) for r in cand.itertuples()]
    labels = [f"TGNN p={r.p:.2f} → {label_of(r)}" for r in cand.itertuples()]
    rr.log("globe/tgnn_prediction/links", rr.LineStrips3D(strips, colors=heat(cand["p"].to_numpy()), radii=[rr.Radius.ui_points(1.0 + 4 * p) for p in cand["p"]], labels=labels, show_labels=False), static=True)
    rr.log("globe/tgnn_prediction/source", rr.Points3D([to_xyz(s["latitude"], s["longitude"], 1.01)], labels=[f"SOURCE {source}: {s['disastertype']} · {s['country']} · {s['year']}"], colors=[[255, 255, 255]], radii=rr.Radius.ui_points(9.0), show_labels=True), static=True)
    rr.log("globe/tgnn_prediction/targets", rr.Points3D(to_xyz(cand["latitude"], cand["longitude"], 1.01), class_ids=cand["disastertype"].map(TYPE_ID).to_numpy(), radii=rr.Radius.ui_points(6.0), labels=labels, show_labels=False), static=True)
    cs = to_cube([s["latitude"]], [s["longitude"]], [s["year"]])[0]
    ct = to_cube(cand["latitude"], cand["longitude"], cand["year"])
    rr.log("cube/tgnn_prediction", rr.LineStrips3D([np.stack([cs, t]) for t in ct], colors=heat(cand["p"].to_numpy()), radii=rr.Radius.ui_points(2.5), labels=labels, show_labels=False), static=True)
    return cand


def default_iim_source(events: pd.DataFrame, pairs: pd.DataFrame) -> str:
    """Latest singular (non-cascading) event in the country with most events."""
    in_cascade = set(pairs["src"]) | set(pairs["dst"]) if len(pairs) else set()
    singular = events[~events["disasterno"].isin(in_cascade)]
    if singular.empty:
        singular = events
    top_country = events["iso3"].value_counts().index[0]
    pool = singular[singular["iso3"] == top_country]
    pool = pool if len(pool) else singular
    return str(pool.sort_values(["year", "disasterno"]).iloc[-1]["disasterno"])


def log_iim(events: pd.DataFrame, iim: IIMBundle, source: str, steps=30, top_n=250):
    ev = events.set_index("disasterno")
    hist, _ = iim.simulate(source, steps=steps)
    s = iim.node2idx[source]
    final = hist[-1].copy()
    final[s] = 0
    nodes = np.argsort(-final)[:top_n]
    nodes = nodes[final[nodes] > 1e-6]
    ids = [iim.node_ids[i] for i in nodes]
    sub = ev.loc[ids]
    base = to_xyz(sub["latitude"], sub["longitude"], 1.0)
    src_row = ev.loc[source]
    q_ref = max(float(hist[:, nodes].max()) if len(nodes) else 1.0, 1e-9)
    labels = [label_of(r) for r in sub.reset_index().itertuples()]
    rr.reset_time()  # IIM steps live only on their own timeline, not on `year`
    for t in range(hist.shape[0]):
        rr.set_time("iim_step", sequence=t)
        if t == 0:
            rr.log("globe/iim/source", rr.Points3D([to_xyz(src_row["latitude"], src_row["longitude"], 1.01)], labels=[f"IIM source {source}: {src_row['disastertype']} · {src_row['country']} · {src_row['year']}"], colors=[[255, 80, 80]], radii=rr.Radius.ui_points(8.0), show_labels=True))
        q = hist[t, nodes]
        rel = q / q_ref
        tips = base * (1.0 + 0.25 * rel)[:, None]
        rr.log("globe/iim/spikes", rr.LineStrips3D(np.stack([base, tips], 1), colors=heat(rel), radii=rr.Radius.ui_points(2.0), labels=[f"q={v:.5f} · {l}" for v, l in zip(q, labels)], show_labels=False))
        rr.log("stats/iim/source_q", rr.Scalars(float(hist[t, s])))
        rr.log("stats/iim/mean_q_all_nodes", rr.Scalars(float(hist[t].mean())))
        rr.log("stats/iim/n_nodes_q_gt_0.01", rr.Scalars(int((hist[t] > 0.01).sum())))
    return hist


def _globe_view(spin=0.0):
    return rrb.Spatial3DView(
        name="Globe — cascades, TGNN links, IIM spikes",
        origin="/globe",
        background=[8, 12, 18],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(kind="Orbital", position=[0.9, -2.4, 1.3], look_target=[0, 0, 0], eye_up=[0, 0, 1], spin_speed=spin),
    )


def _cube_view(spin=0.0):
    return rrb.Spatial3DView(
        name="Space-time cube (lon × lat × year)",
        origin="/cube",
        background=[8, 12, 18],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(kind="Orbital", position=[-22, -30, 22], look_target=[0, 0, 6], eye_up=[0, 0, 1], spin_speed=spin),
    )


def blueprint(layout: str = "explore") -> rrb.Blueprint:
    """`explore`: tabs + charts + about (default). `showcase`: globe and cube side by
    side with slow camera spin, side panels collapsed — used for demo recordings."""
    if layout == "showcase":
        return rrb.Blueprint(
            rrb.Vertical(
                rrb.Horizontal(_globe_view(spin=0.12), _cube_view(spin=0.08)),
                rrb.Horizontal(
                    rrb.TimeSeriesView(name="Events & cascade links per year", origin="/stats/per_year"),
                    rrb.TimeSeriesView(name="IIM inoperability", origin="/stats/iim"),
                ),
                row_shares=[3, 1],
            ),
            rrb.TimePanel(state="collapsed", fps=4),
            collapse_panels=True,
        )
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Tabs(_globe_view(), _cube_view()),
            rrb.Vertical(
                rrb.TimeSeriesView(name="Events & cascade links per year", origin="/stats/per_year"),
                rrb.TimeSeriesView(name="IIM inoperability", origin="/stats/iim"),
                rrb.TextDocumentView(name="About", origin="/about"),
                row_shares=[3, 3, 2],
            ),
            column_shares=[3, 1],
        ),
        rrb.TimePanel(state="expanded", fps=4),
        collapse_panels=False,
    )


def build_recording(
    artifacts: Path,
    rrd_path: Path | None = None,
    iim_source: str | None = None,
    predict_source: str | None = None,
    year_range=(None, None),
    spawn=False,
    serve=False,
    layout="explore",
):
    artifacts = Path(artifacts)
    events = pd.read_csv(artifacts / "graph" / "events.csv", dtype={"disasterno": str})
    pairs = pd.read_csv(artifacts / "graph" / "cascade_pairs.csv", dtype={"src": str, "dst": str})
    chains = json.loads((artifacts / "graph" / "chains.json").read_text())
    tgnn = TGNNBundle.load(artifacts / "tgnn") if (artifacts / "tgnn" / "meta.json").exists() else None
    iim = IIMBundle.load(artifacts / "iim") if (artifacts / "iim" / "meta.json").exists() else None

    rr.init("aether_cascades", spawn=False)
    if spawn:
        rr.spawn(connect=True)
    if serve:
        uri = rr.serve_grpc()
        rr.serve_web_viewer(connect_to=uri, open_browser=False)
    rr.send_blueprint(blueprint(layout))

    log_static_scene(events)
    pairs = log_cascades(events, pairs, chains, tgnn)

    if tgnn is not None:
        if predict_source is None and len(chains):
            predict_source = chains[0][0]  # first event of the largest chain
        if predict_source:
            log_predictions(events, tgnn, predict_source)

    log_year_timeline(events, pairs, year_range)
    rr.reset_time()

    if iim is not None:
        iim_source = iim_source or default_iim_source(events, pairs)
        log_iim(events, iim, iim_source)

    m = tgnn.metrics.get("test", {}) if tgnn else {}
    rr.log(
        "about",
        rr.TextDocument(
            f"""## Aether — disaster cascade explorer

**Data**: {len(events):,} GDIS events, {len(pairs):,} cascade links, {len(chains):,} chains.

**Colours** — points by disaster type (hover for details); links by TGNN
probability (dark purple = low → pale yellow = high).

**year timeline** — events of the year glow, yellow arcs are cascades
landing that year, the cube's yellow frame is the current year.

**iim_step timeline** — inoperability spreading from singular event
`{iim_source}`; spike height ∝ q(t).

**TGNN prediction** — top follow-on candidates for `{predict_source}`.

TGNN held-out test (future years): ROC-AUC {m.get('roc_auc', 'n/a')}, F1 {m.get('f1', 'n/a')}.
""",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )

    if rrd_path:
        rr.save(str(rrd_path), default_blueprint=blueprint(layout))
    return {"iim_source": iim_source, "predict_source": predict_source}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--save", help="write a .rrd file")
    ap.add_argument("--spawn", action="store_true", help="open the native Rerun viewer")
    ap.add_argument("--serve", action="store_true", help="serve the Rerun web viewer (port 9090)")
    ap.add_argument("--iim-source", help="disasterno for the IIM run (default: auto)")
    ap.add_argument("--predict-source", help="disasterno for TGNN predicted links (default: start of largest chain)")
    ap.add_argument("--year-from", type=int)
    ap.add_argument("--year-to", type=int)
    ap.add_argument("--layout", choices=["explore", "showcase"], default="explore", help="showcase = side-by-side spinning views for demos")
    a = ap.parse_args(argv)
    if not (a.save or a.spawn or a.serve):
        a.save = "aether_cascade.rrd"
    info = build_recording(Path(a.artifacts), a.save and Path(a.save), a.iim_source, a.predict_source, (a.year_from, a.year_to), a.spawn, a.serve, a.layout)
    print(json.dumps(info))
    if a.save:
        print(f"saved {a.save}  — open with:  rerun {a.save}")
    if a.serve:
        print("web viewer on http://localhost:9090 — Ctrl+C to stop")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
