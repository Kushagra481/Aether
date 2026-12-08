"""Isolation Forest fire/gas alert model (ml/Final_stuff.ipynb cells 41-48).

Same settings as the notebook: StandardScaler -> IsolationForest(200 trees),
anomaly score = -score_samples, DANGER at the 80th percentile of training
scores, WARNING at 0.8 x that threshold.

Fixes the notebook's per-sensor threshold table, which compared against
'DANGER ' without the emoji and so always came out NaN.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURES = ["GAS_MQ7", "temp", "humidity", "mq2_reading", "mq11_reading"]
ALERT_PERCENTILE = 80
WARNING_FRACTION = 0.80


def classify(score: float, threshold: float) -> str:
    if score >= threshold:
        return "DANGER"
    if score >= threshold * WARNING_FRACTION:
        return "WARNING"
    return "NORMAL"


@dataclass
class FireModel:
    scaler: object
    forest: object
    threshold: float
    features: list = field(default_factory=lambda: list(FEATURES))
    sensor_thresholds: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        X = self.scaler.transform(rows[self.features].astype(float).to_numpy())
        return -self.forest.score_samples(X)

    def alert(self, readings: list[dict]) -> list[dict]:
        df = pd.DataFrame(readings)
        missing = [f for f in self.features if f not in df]
        if missing:
            raise ValueError(f"missing sensor fields: {missing}")
        scores = self.score(df)
        return [
            {
                "score": round(float(s), 4),
                "level": classify(s, self.threshold),
                "danger_threshold": round(self.threshold, 4),
                "warning_threshold": round(self.threshold * WARNING_FRACTION, 4),
            }
            for s in scores
        ]

    def save(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "FireModel":
        return joblib.load(path)


def load_sensor_table(path: str) -> pd.DataFrame:
    return pd.read_excel(path) if str(path).endswith((".xlsx", ".xls")) else pd.read_csv(path)


def train_fire(df: pd.DataFrame, n_estimators=200, contamination=0.5, seed=42) -> FireModel:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    X = df[FEATURES].astype(float).to_numpy()
    scaler = StandardScaler().fit(X)
    forest = IsolationForest(
        n_estimators=n_estimators, contamination=contamination, random_state=seed, n_jobs=-1
    ).fit(scaler.transform(X))
    scores = -forest.score_samples(scaler.transform(X))
    threshold = float(np.percentile(scores, ALERT_PERCENTILE))
    levels = np.array([classify(s, threshold) for s in scores])
    danger = df[levels == "DANGER"]
    normal = df[levels == "NORMAL"]
    sensor_thresholds = {
        f: {
            "danger_min": round(float(danger[f].min()), 2) if len(danger) else None,
            "normal_max": round(float(normal[f].max()), 2) if len(normal) else None,
        }
        for f in FEATURES
    }
    stats = {
        "n_readings": int(len(df)),
        "levels": pd.Series(levels).value_counts().to_dict(),
        "threshold": round(threshold, 4),
    }
    return FireModel(scaler, forest, threshold, list(FEATURES), sensor_thresholds, stats)
