"""Deploy the Aether model server to a Hugging Face Docker Space.

    HF_TOKEN=hf_... python scripts/deploy_hf_space.py --space <user>/aether-cascades --artifacts artifacts

Uploads Dockerfile, requirements.txt, aether_deploy/ and the trained artifacts/
bundle; the Space builds the image (including the Rerun web viewer) and serves
the landing page, /viewer, and the API on port 8000. The Space is created
private unless --public is given.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Aether Disaster Cascades
emoji: 🌋
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 8000
pinned: false
short_description: TGNN disaster-cascade predictor, IIM, fire alerts, 3D viewer
---

# Aether — disaster cascade models

* **3D cascade viewer** (Rerun): `/viewer`. Use the globe and space-time cube views; switch the timeline to `iim_step` for the IIM spread.
* **API docs**: `/docs`. Endpoints: `/cascade/score`, `/cascade/predict`, `/iim/simulate`, `/fire/alert`.
* **Model metrics**: `/health`.

Source: https://github.com/Kushagra481/Aether (`aether_deploy/`, `DEPLOY.md`).

Data: {source}
"""


def stage(artifacts: Path, dest: Path):
    for name in ("Dockerfile", "requirements.txt", ".dockerignore"):
        shutil.copy(ROOT / name, dest / name)
    shutil.copytree(ROOT / "aether_deploy", dest / "aether_deploy", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(artifacts, dest / "artifacts")
    manifest = json.loads((artifacts / "manifest.json").read_text()) if (artifacts / "manifest.json").exists() else {}
    src = manifest.get("source", "unknown")
    if src == "synthetic":
        src = "**synthetic demo data**: predictions are meaningless"
    elif isinstance(src, dict):
        src = "GDIS 1960–2018 (Rosvold & Buhaug 2021) + sensor_data.xlsx"
    (dest / "README.md").write_text(SPACE_README.format(source=src))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="<user or org>/<space name>")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--public", action="store_true", help="create the Space public (default: private)")
    ap.add_argument("--message", default="Deploy Aether model server")
    a = ap.parse_args(argv)

    from huggingface_hub import HfApi

    artifacts = Path(a.artifacts)
    if not (artifacts / "tgnn" / "meta.json").exists():
        ap.error(f"{artifacts} is not a trained bundle (run python -m aether_deploy.train first)")

    api = HfApi()
    api.create_repo(a.space, repo_type="space", space_sdk="docker", private=not a.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(artifacts, Path(tmp))
        api.upload_folder(
            repo_id=a.space,
            repo_type="space",
            folder_path=tmp,
            commit_message=a.message,
            delete_patterns=["aether_deploy/**", "artifacts/**"],
        )
    print(f"https://huggingface.co/spaces/{a.space}")
    print(f"app: https://{a.space.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    main()
