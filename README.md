# Aether

Aether predicts **disaster cascades**: when one disaster (an earthquake, flood or landslide) is likely to trigger another nearby. It also models how the impact spreads, and raises **fire alerts** from low-cost gas sensors connected over an ESP32 mesh network.

**Live:** https://aether-cascades.onrender.com
- [3D viewer](https://aether-cascades.onrender.com/viewer)
- [API docs](https://aether-cascades.onrender.com/docs)
- [Model metrics](https://aether-cascades.onrender.com/health)

It runs on Render's free tier, which sleeps when idle, so the first request after a while takes about a minute.

![Rerun 3D cascade viewer](docs/media/aether_cascade_demo.gif)

*GDIS 1960–2018 in the Rerun viewer ([MP4](docs/media/aether_cascade_demo.mp4)). Left: the globe, with cascade links coloured by TGNN probability. Right: the space-time cube (longitude × latitude × year). The clip plays the `year` timeline, then the `iim_step` timeline.*

## Repository layout

| Path | What it is |
|---|---|
| `aether_deploy/` | The deployed model service: GDIS cascade detection, TGNN, IIM, fire alerts, FastAPI app, Rerun visualization |
| `artifacts/` | The trained model bundle served in production (trained on GDIS 1960–2018) |
| `tests/` | End-to-end tests (`pytest tests -q`) |
| `ml/` | Research notebooks. `Final_stuff.ipynb` is the pipeline `aether_deploy` is ported from |
| `firmware/` | ESP32 code: AODV routing, UDP mesh, mesh node sketch, MQ2 gas sensor logger |
| `simulation/` | ns-3 network simulation (`tgn_v7.cc`) and the dataset it generated |
| `frontend/` | React dashboard prototype (`home_page.jsx`) |
| `docs/media/` | Demo recording |
| `Dockerfile`, `render.yaml` | Container image and Render service definition |

## Models

### 1. Cascade graph (rules)
- **Data:** GDIS (Rosvold & Buhaug 2021) focus events: floods, earthquakes, landslides.
- **Rule:** event *a* → event *b* is a cascade link when all of these hold:
  - both are in the same country;
  - *b* is no earlier than *a* and falls within a type-specific year window (1 year by default, 2 for earthquake → earthquake);
  - their centroids are 1–150 km apart;
  - they aren't a same-type, same-year pair (earthquakes are the exception).
- **Result:** 5,629 events, 1,822 cascade links, 583 chains. These match the notebook exactly.

### 2. TGNN cascade link predictor
A temporal GNN that gives the probability that event *a* cascades into event *b*, with conformal p-values. Each prediction passes a message from the source event (Δt time encoding, relation embedding and edge features) to update the destination, then a link MLP scores the pair.

The deployed model is **inductive**:
- **Event features:** disaster type, position on the sphere, year, and a learned country embedding.
- **Link features:** log distance, distance decay, and whether both events are in the same country.

It therefore works for events from years it never saw. The notebook's version learned one embedding per event, and those never get trained for future events.

Results are on **future years** (links landing after 2007; the model was trained on earlier years). Half of the negatives are *hard*: event pairs within 500 km and 3 years of each other that are **not** cascades.

| Architecture | Test ROC-AUC | Hard negatives only |
|---|---|---|
| Notebook (per-event embedding, `--arch id`) | 0.557 | 0.502 |
| **Node features (`--arch features`, deployed)** | **0.962** | **0.925** |

The labels come from the rules above, so the TGNN learns to reproduce and generalise those spatiotemporal rules. It does not learn causality.

### 3. IIM (Inoperability Input-Output Model)
- Models how inoperability spreads from a singular disaster (one with no cascade links) over a weighted event graph.
- The graph has top-200 neighbours per event, weighted by same country, same type and temporal decay.
- Update rule: `q(t+1) = clip(0.85·A·q(t) + 0.15·c, 0, 1)`.
- It reproduces the notebook (max q 0.1599 for 2015-0255).

### 4. Fire alert (Isolation Forest)
- **Input:** `GAS_MQ7`, `temp`, `humidity`, `mq2_reading`, `mq11_reading`.
- **Output:** a NORMAL / WARNING / DANGER level, with DANGER at the 80th percentile of the training anomaly scores.
- **Not in the live deployment:** no sensor data was available, so `/fire/alert` returns 503 until you retrain with `--sensors`.

## API

| Endpoint | |
|---|---|
| `GET /` | Landing page |
| `GET /viewer` | Rerun 3D web viewer. Query params `iim_source`, `predict_source`, `year_from`, `year_to` |
| `GET /viz/cascade.rrd` | The same recording as a `.rrd` file (`rerun aether_cascade.rrd`) |
| `GET /health` | Model status and metrics |
| `GET /events` | Browse events (`country`, `year`, `type`, `limit`) |
| `POST /cascade/score` | TGNN probability and conformal p-values for `src → dst` |
| `POST /cascade/predict` | Rank likely follow-on disasters for a source event |
| `POST /iim/simulate` | IIM trajectories from a source event |
| `POST /fire/alert` | Isolation Forest alert levels for sensor readings |

```bash
curl -X POST https://aether-cascades.onrender.com/cascade/score -H 'content-type: application/json' \
  -d '{"src": "2008-0077", "dst": "2009-0023"}'
```

```bash
curl -X POST https://aether-cascades.onrender.com/cascade/predict -H 'content-type: application/json' \
  -d '{"src": "2008-0077", "top_k": 10, "max_distance_km": 500, "max_year_delta": 3}'
```

```bash
curl -X POST https://aether-cascades.onrender.com/iim/simulate -H 'content-type: application/json' \
  -d '{"source": "2015-0255", "top_k": 5}'
```

## 3D visualization (Rerun)

The recording contains two 3D views:
- **Globe:** Natural Earth coastlines and every event coloured by type.
  - Cascade links are drawn as arcs coloured by TGNN probability.
  - The TGNN's top predicted follow-ons for one source event are drawn as thicker arcs.
  - IIM inoperability shows up as radial spikes.
- **Space-time cube** (longitude × latitude × year): each cascade chain climbs through time. The 12 largest chains are separate entities you can toggle.

And two timelines:
- `year` (1960–2018): each year's events light up and the cascades landing that year turn yellow.
- `iim_step`: inoperability spreading from a singular disaster.

```bash
python -m aether_deploy.viz_rerun --artifacts artifacts --spawn
```

Other output modes:
- `--save x.rrd` writes a file.
- `--serve` hosts the web viewer on :9090.
- `--layout showcase` shows both views side by side with a slow camera spin, for recordings.

`--predict-source` and `--iim-source` pick which events to highlight.

## Run it yourself

```bash
pip install -r requirements-train.txt
```

Train both models. The sensor file is optional; without it there's no fire model.

```bash
python -m aether_deploy.train \
  --gdis pend-gdis-1960-2018-disasterlocations.csv \
  --sensors sensor_data.xlsx \
  --out artifacts
```

Serve:

```bash
docker compose up --build
```

Without Docker:

```bash
AETHER_ARTIFACTS=artifacts uvicorn aether_deploy.service:app --port 8000
```

`/viewer` needs the Rerun web viewer assets. The Docker image bundles them; locally, use `viz_rerun --serve` instead.

Other options:
- `python -m aether_deploy.train --synthetic` runs the whole pipeline on generated data as a smoke test. Don't deploy that bundle.
- `aether_deploy/export_notebook.py` exports weights trained inside `ml/Final_stuff.ipynb`; see its docstring.

## Deployment
- **Hosting:** Render, free plan. Settings are in `render.yaml`.
- **Updates:** Render rebuilds on every push to the deployed branch. Retrain, commit `artifacts/`, push.
- **Image:** the Docker build fetches `@rerun-io/web-viewer` (same version as `rerun-sdk`), installs the Python dependencies without PyTorch (TGNN inference runs in NumPy), pre-renders the default recording, and runs as a non-root user on `$PORT`.
- **Memory:** about 250 MB peak, within the free tier's 512 MB.

## Changes from the notebook
- **TGNN relation leak fixed.** Cell 31 gave every negative pair the relation `no_cascade`, so the relation input alone revealed the label; that's where its 0.73 AUC came from. Now every pair gets the relation its two disaster types imply.
- **No model selection on the test set.** The epoch is picked on a validation slice of the training years.
- **Inductive TGNN with node features and hard negatives** (see above).
- **Faster cascade detection.** It's vectorised per country, and a test checks it against the notebook's loop. The IIM matrix is built sparse instead of dense 5,629 × 5,629.
- **Fire per-sensor thresholds fixed.** Cell 46 compared labels without the emoji, so every threshold came out NaN.

## Tests

```bash
pytest tests -q
```

The tests check:
- cascade detection against the notebook's loop;
- NumPy and PyTorch forward passes agree, for both architectures;
- hard negatives are nearby and are not cascades;
- the sparse IIM against the dense formula;
- every API route, the viewer and the Rerun recording;
- the notebook exporter.
