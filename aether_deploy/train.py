"""Train both models and write a deployable artifact bundle.

    python -m aether_deploy.train \
        --gdis  pend-gdis-1960-2018-disasterlocations.csv \
        --sensors sensor_data.xlsx \
        --out artifacts

On Kaggle the inputs are at
  /kaggle/input/datasets/kushagra678/gdis-dataset-csv-files/pend-gdis-1960-2018-disasterlocations.csv
  /kaggle/input/datasets/yakshitjuneja/sensor-data/sensor_data.xlsx

``--synthetic`` swaps in generated data for a smoke test (not for deployment).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import gdis
from .fire import load_sensor_table, train_fire
from .iim import build_iim
from .tgnn import train_tgnn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gdis", help="GDIS disasterlocations CSV")
    ap.add_argument("--sensors", help="sensor_data.xlsx / .csv for the fire model")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--country", default=None, help="optional ISO3 filter, e.g. CHN")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--arch", choices=["features", "id"], default="features", help="TGNN: inductive node features (default) or the notebook's per-event embeddings")
    ap.add_argument("--synthetic", action="store_true", help="smoke test on generated data")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.synthetic:
        from .synthetic import make_gdis, make_sensors

        df_loc = make_gdis()
        df_loc.columns = [c.lower() for c in df_loc.columns]
        sensors = make_sensors()
        source = "synthetic"
    else:
        if not args.gdis:
            ap.error("--gdis is required (or use --synthetic)")
        df_loc = gdis.load_gdis(args.gdis)
        sensors = load_sensor_table(args.sensors) if args.sensors else None
        source = {"gdis": str(args.gdis), "sensors": str(args.sensors) if args.sensors else None}

    print("[1/4] Building events + cascade graph")
    events = gdis.build_events(df_loc, country_filter=args.country)
    pairs = gdis.detect_cascades(events)
    chains = gdis.build_chains(pairs)
    graph = gdis.CascadeGraph(events, pairs, chains)
    summary = graph.summary()
    print("      ", json.dumps({k: summary[k] for k in ("events", "cascade_pairs", "chains")}))
    gdir = out / "graph"
    gdir.mkdir(exist_ok=True)
    events.to_csv(gdir / "events.csv", index=False)
    pairs.to_csv(gdir / "cascade_pairs.csv", index=False)
    (gdir / "chains.json").write_text(json.dumps(chains))

    print("[2/4] Training TGNN cascade link predictor")
    bundle, extra = train_tgnn(events, pairs, arch=args.arch, epochs=args.epochs)
    bundle.save(out / "tgnn", torch_state=extra["torch_state"])
    print("       test metrics:", json.dumps(bundle.metrics["test"]))
    if "test_hard_negatives_only" in bundle.metrics:
        print("       test (hard negatives only):", json.dumps(bundle.metrics["test_hard_negatives_only"]))

    print("[3/4] Building IIM adjacency")
    iim = build_iim(events)
    iim.save(out / "iim")
    print(f"       A: {iim.A.shape[0]} nodes, {iim.A.nnz:,} non-zeros")

    fire_stats = None
    if sensors is not None:
        print("[4/4] Training Isolation Forest fire alert model")
        fire = train_fire(sensors)
        fire.save(out / "fire" / "model.joblib")
        fire_stats = fire.stats
        print("      ", json.dumps(fire.stats))
    else:
        print("[4/4] No --sensors given, skipping fire model")

    manifest = {
        "created_unix": int(time.time()),
        "source": source,
        "graph": summary,
        "tgnn_metrics": bundle.metrics,
        "iim": iim.params,
        "fire": fire_stats,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"Done in {manifest['seconds']}s -> {out.resolve()}")


if __name__ == "__main__":
    main()
