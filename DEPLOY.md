# Deploying the Final_stuff.ipynb models

**Live:** https://aether-cascades.onrender.com (Render free tier; it sleeps when idle, so the first request after a while takes about a minute). The 3D viewer is at [/viewer](https://aether-cascades.onrender.com/viewer) and the API docs at [/docs](https://aether-cascades.onrender.com/docs). Render redeploys on every push to the deployed branch.

The committed `artifacts/` bundle was trained on GDIS 1960–2018. It has **no fire model**, because no sensor data was available; `/fire/alert` returns 503 until you retrain with `--sensors`.

`aether_deploy/` turns the notebook into a deployable service:

| Model | Notebook cells | What's served |
|---|---|---|
| **TGNN cascade link predictor** | 29–33 | `POST /cascade/score`, `POST /cascade/predict` (probability + conformal p-values) |
| **Isolation Forest fire/gas alert** | 41–48 | `POST /fire/alert` (score → NORMAL / WARNING / DANGER) |
| IIM inoperability propagation | 35–40 | `POST /iim/simulate` |
| **Rerun 3D cascade visualisation** | new | `GET /viz/cascade.rrd`, or the `viewer` container on :9090 |

Inference runs in NumPy. The server image doesn't include PyTorch; it's only needed for training.

## 1. Train → `artifacts/`

The inputs are the two Kaggle datasets the notebook reads:

```bash
pip install -r requirements-train.txt
```

```bash
python -m aether_deploy.train \
  --gdis /kaggle/input/datasets/kushagra678/gdis-dataset-csv-files/pend-gdis-1960-2018-disasterlocations.csv \
  --sensors /kaggle/input/datasets/yakshitjuneja/sensor-data/sensor_data.xlsx \
  --out artifacts
```

This writes `artifacts/{graph,tgnn,iim,fire}/` and `artifacts/manifest.json`, which holds the TGNN train/val/test metrics.

`python -m aether_deploy.train --synthetic` runs the same pipeline on generated data as a smoke test. **Don't deploy that bundle.**

**Alternative: ship the exact weights from your notebook run.** Add `tgnn_model = model` right after cell 33 (cell 44 later rebinds `model` to the Isolation Forest). Then call `aether_deploy.export_notebook.export_from_notebook(...)`; its docstring has the full call.

## 2. Serve

```bash
docker compose up --build
```

- Landing page: http://localhost:8000/
- 3D viewer (Rerun web viewer, bundled in the image): http://localhost:8000/viewer
- API and Swagger UI: http://localhost:8000/docs

The container listens on `$PORT` (default 8000). `scripts/deploy_hf_space.py` pushes the image to a Hugging Face Docker Space; note that Docker Spaces need a Hugging Face PRO subscription.

Without Docker:

```bash
pip install -r requirements.txt
```

```bash
AETHER_ARTIFACTS=artifacts uvicorn aether_deploy.service:app --host 0.0.0.0 --port 8000
```

### Example calls

```bash
curl -X POST localhost:8000/cascade/score -H 'content-type: application/json' \
  -d '{"src": "2008-0077", "dst": "2009-0023"}'
```

```bash
curl -X POST localhost:8000/cascade/predict -H 'content-type: application/json' \
  -d '{"src": "2008-0077", "top_k": 10, "max_distance_km": 500, "max_year_delta": 3}'
```

```bash
curl -X POST localhost:8000/fire/alert -H 'content-type: application/json' \
  -d '{"readings": [{"GAS_MQ7": 520, "temp": 41.2, "humidity": 58, "mq2_reading": 2300, "mq11_reading": 1900}]}'
```

```bash
curl -o cascade.rrd 'localhost:8000/viz/cascade.rrd?iim_source=2015-0255'
```

## 3. The 3D cascade view (Rerun)

![Rerun 3D cascade viewer](docs/media/aether_cascade_demo.gif)

*Recording on the GDIS 1960–2018 bundle in `artifacts/` ([MP4](docs/media/aether_cascade_demo.mp4)). The `year` timeline plays 1960–2018, then the `iim_step` timeline plays the IIM spread. Record your own with `--layout showcase`.*

```bash
python -m aether_deploy.viz_rerun --artifacts artifacts --spawn
```

That opens the native viewer. Use `--save x.rrd` to write a file instead, or `--serve` to host the web viewer on :9090.

`--layout showcase` puts the globe and cube side by side with a slow camera spin, which suits recordings.

`--predict-source <disasterno>` picks which event's TGNN follow-on links to draw. `--iim-source <disasterno>` picks the IIM run. Both default to sensible choices.

There are two 3D tabs:

- **Globe.** An ocean sphere with Natural Earth coastlines and a graticule.
  - Every event is a point, coloured by disaster type.
  - Cascade links are great-circle arcs lifted off the surface and coloured by TGNN probability.
  - The TGNN's top predicted follow-ons for one source event are drawn as thick arcs.
  - IIM inoperability shows up as radial spikes.
- **Space-time cube.** x = longitude, y = latitude, z = year. Cascade chains become 3D paths climbing through time over the coastline base. The 12 largest chains are separate entities you can toggle.

There are two timelines:

- `year` (1960–2018): each year's events glow and the cascades landing that year turn yellow. A frame moves up the cube to mark the year.
- `iim_step`: inoperability spreading from a singular disaster. Switch to it in the time panel.

## Differences from the notebook (deliberate)

- **Relation-label leak fixed.** In cell 31, every negative pair got the relation `no_cascade` and every positive got Causal/Enhancing. The relation embedding alone gave away the label, so the reported test AUC is optimistic. Training now gives each pair, positive or negative, the relation its two event types imply (`gdis.query_relation`). That relation is available at inference time.
- **No model selection on the test set.** Cell 31 kept the epoch with the best *test* AUC. Now the epoch is picked on a validation slice of the training years, and the future-years test split is scored once.
- **Every focus event is a TGNN node** (5,629 instead of 1,970), so the API can score any event pair.
- **Cascade detection is vectorised per country.** Results are identical to the cell-6 loop, and `tests/test_deploy.py` checks that.
- **IIM `A` is built sparse.** It's the same formula, including `×1.2` row scaling and top-200 pruning, without the dense 5,629² matrix.
- **The fire model's per-sensor thresholds are computed properly.** Cell 46 compared labels against `'DANGER '` without the emoji, so every threshold was NaN.

## Tests

```bash
pytest tests -q
```
