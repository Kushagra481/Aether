"""GDIS loading + cascade detection, ported from ml/Final_stuff.ipynb (cells 1-14).

The rules are identical to the notebook (v3, year resolution):
  * same ISO3 country
  * b not before a (pairs are taken in disasterno order, i < j)
  * same-type same-year pairs dropped, except earthquake -> earthquake
  * type-specific year window (TYPE_YEAR_WINDOW, default 1)
  * MIN_DISTANCE_KM <= haversine distance <= SPATIAL_RADIUS_KM

The pairwise loop is vectorised per country, so it runs in seconds instead of
iterating over ~16M Python pairs.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FOCUS_TYPES = {"flood", "earthquake", "landslide", "dry mass movement", "wildfire"}
SPATIAL_RADIUS_KM = 150.0
MIN_DISTANCE_KM = 1.0

TYPE_YEAR_WINDOW = {
    ("earthquake", "landslide"): 1,
    ("earthquake", "dry mass movement"): 1,
    ("earthquake", "flood"): 1,
    ("earthquake", "earthquake"): 2,
    ("landslide", "flood"): 1,
    ("dry mass movement", "flood"): 1,
    ("flood", "landslide"): 1,
    ("flood", "dry mass movement"): 1,
    ("flood", "flood"): 1,
    ("wildfire", "landslide"): 1,
    ("wildfire", "dry mass movement"): 1,
    ("wildfire", "flood"): 1,
    ("storm", "flood"): 1,
    ("storm", "landslide"): 1,
    ("volcanic activity", "landslide"): 1,
    ("volcanic activity", "flood"): 1,
}
DEFAULT_YEAR_WINDOW = 1

# Shang et al. 2025 semantic rules (notebook cell 12)
CAUSAL_RULES = {
    ("earthquake", "landslide"): "CausalRelation",
    ("earthquake", "dry mass movement"): "CausalRelation",
    ("earthquake", "flood"): "CausalRelation",
    ("landslide", "flood"): "CausalRelation",
    ("dry mass movement", "flood"): "CausalRelation",
    ("flood", "landslide"): "CausalRelation",
    ("flood", "dry mass movement"): "CausalRelation",
    ("storm", "flood"): "CausalRelation",
    ("storm", "landslide"): "CausalRelation",
    ("volcanic activity", "landslide"): "CausalRelation",
    ("volcanic activity", "flood"): "CausalRelation",
    ("wildfire", "landslide"): "CausalRelation",
    ("wildfire", "dry mass movement"): "CausalRelation",
    ("wildfire", "flood"): "CausalRelation",
    ("earthquake", "earthquake"): "EnhancingRelation",
    ("flood", "flood"): "EnhancingRelation",
    ("landslide", "landslide"): "HomologyRelation",
    ("dry mass movement", "dry mass movement"): "HomologyRelation",
    ("drought", "wildfire"): "CausalRelation",
    ("extreme temperature", "wildfire"): "UrgeRelation",
}

GDIS_TO_DCER = {
    "flood": "Flood",
    "earthquake": "Earthquake",
    "landslide": "Landslide",
    "dry mass movement": "Landslide",
    "wildfire": "ForestFire",
    "storm": "Storm",
    "volcanic activity": "VolcanicActivity",
    "extreme temperature": "ExtremeTemperature",
    "drought": "Drought",
}

TYPE_COLORS = {
    "flood": "#1565C0",
    "earthquake": "#C62828",
    "landslide": "#F57F17",
    "dry mass movement": "#6A1B9A",
    "wildfire": "#E65100",
    "storm": "#00838F",
    "volcanic activity": "#558B2F",
}


def query_relation(type_a: str, type_b: str) -> str:
    """Relation the KG would assign to a (type_a -> type_b) link.

    Every detected cascade pair receives a CausalRelation triple (causing
    factor -> event) in the notebook, so CausalRelation is the fallback.
    Being a pure function of the two event types, it is known at inference
    time and does not leak the label.
    """
    return CAUSAL_RULES.get((type_a, type_b), "CausalRelation")


def haversine_np(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dphi = lat2 - lat1
    dlam = lon2 - lon1
    a = np.sin(dphi / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlam / 2) ** 2
    return 6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def haversine(lat1, lon1, lat2, lon2) -> float:
    return float(haversine_np(lat1, lon1, lat2, lon2))


def bearing_direction(lat1, lon1, lat2, lon2) -> str:
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(math.radians(lat2))
    y = math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) - math.sin(
        math.radians(lat1)
    ) * math.cos(math.radians(lat2)) * math.cos(dlon)
    bearing = (math.degrees(math.atan2(x, y)) + 360) % 360
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((bearing + 22.5) / 45) % 8]


def load_gdis(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower().strip() for c in df.columns]
    df["disastertype"] = df["disastertype"].astype(str).str.lower().str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["adm1"] = df.get("adm1", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["iso3"] = df["iso3"].fillna("").astype(str).str.upper().str.strip()
    return df


def build_events(df_loc: pd.DataFrame, focus_types=FOCUS_TYPES, country_filter=None) -> pd.DataFrame:
    mask = df_loc["disastertype"].isin(focus_types)
    if country_filter:
        mask &= df_loc["iso3"] == country_filter.upper()
    df = df_loc[mask].dropna(subset=["latitude", "longitude", "year"]).copy()
    events = (
        df.groupby("disasterno")
        .agg(
            year=("year", "first"),
            disastertype=("disastertype", "first"),
            iso3=("iso3", "first"),
            country=("country", "first"),
            admin1=("adm1", lambda x: x.mode()[0] if len(x.mode()) else ""),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
        .reset_index()
        .sort_values("disasterno")
        .reset_index(drop=True)
    )
    events["year"] = events["year"].astype(int)
    events["admin1"] = events["admin1"].fillna("").astype(str).str.strip()
    events["country"] = events["country"].fillna("").astype(str)
    return events


def detect_cascades(
    events: pd.DataFrame,
    radius_km: float = SPATIAL_RADIUS_KM,
    min_km: float = MIN_DISTANCE_KM,
) -> pd.DataFrame:
    """Return cascade pairs as a DataFrame (src, dst, distance_km, year_delta, relation)."""
    rows = []
    max_window = max(max(TYPE_YEAR_WINDOW.values()), DEFAULT_YEAR_WINDOW)
    for _, grp in events.groupby("iso3", sort=False):
        if len(grp) < 2:
            continue
        g = grp.sort_values("disasterno")
        idx = g.index.to_numpy()
        yr = g["year"].to_numpy()
        lat = g["latitude"].to_numpy()
        lon = g["longitude"].to_numpy()
        typ = g["disastertype"].to_numpy()
        n = len(g)
        iu, ju = np.triu_indices(n, k=1)
        dy = yr[ju] - yr[iu]
        keep = (dy >= 0) & (dy <= max_window)
        iu, ju, dy = iu[keep], ju[keep], dy[keep]
        if len(iu) == 0:
            continue
        same_type = typ[iu] == typ[ju]
        drop_same = (dy == 0) & same_type & (typ[iu] != "earthquake")
        win = np.array(
            [TYPE_YEAR_WINDOW.get((a, b), DEFAULT_YEAR_WINDOW) for a, b in zip(typ[iu], typ[ju])]
        )
        keep = ~drop_same & (dy <= win)
        iu, ju, dy = iu[keep], ju[keep], dy[keep]
        dist = haversine_np(lat[iu], lon[iu], lat[ju], lon[ju])
        keep = (dist <= radius_km) & (dist >= min_km)
        for a, b, d, y in zip(idx[iu[keep]], idx[ju[keep]], dist[keep], dy[keep]):
            rows.append((a, b, float(d), int(y)))

    pairs = pd.DataFrame(rows, columns=["a", "b", "distance_km", "year_delta"])
    if pairs.empty:
        return pd.DataFrame(
            columns=["src", "dst", "distance_km", "year_delta", "src_type", "dst_type", "relation"]
        )
    pairs["src"] = events.loc[pairs["a"], "disasterno"].to_numpy()
    pairs["dst"] = events.loc[pairs["b"], "disasterno"].to_numpy()
    pairs["src_type"] = events.loc[pairs["a"], "disastertype"].to_numpy()
    pairs["dst_type"] = events.loc[pairs["b"], "disastertype"].to_numpy()
    pairs["relation"] = [query_relation(a, b) for a, b in zip(pairs["src_type"], pairs["dst_type"])]
    pairs["temporal"] = np.select(
        [pairs["year_delta"] == 0, pairs["year_delta"] == 1],
        ["Temporal_CoStarting", "Temporal_Connect"],
        "Temporal_Disjoint",
    )
    cols = ["src", "dst", "src_type", "dst_type", "relation", "distance_km", "year_delta", "temporal"]
    return pairs[cols].sort_values(["src", "dst"]).reset_index(drop=True)


def build_chains(pairs: pd.DataFrame) -> list[list[str]]:
    """Connected components of the (undirected) cascade graph, size >= 2."""
    adj = defaultdict(set)
    for a, b in zip(pairs["src"], pairs["dst"]):
        adj[a].add(b)
        adj[b].add(a)
    seen, chains = set(), []
    for start in adj:
        if start in seen:
            continue
        comp, stack = [], [start]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            comp.append(node)
            stack.extend(adj[node] - seen)
        if len(comp) >= 2:
            chains.append(sorted(comp))
    chains.sort(key=lambda c: (-len(c), c[0]))
    return chains


@dataclass
class CascadeGraph:
    events: pd.DataFrame
    pairs: pd.DataFrame
    chains: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "events": int(len(self.events)),
            "cascade_pairs": int(len(self.pairs)),
            "chains": int(len(self.chains)),
            "events_in_chains": int(sum(len(c) for c in self.chains)),
            "chain_sizes": dict(sorted(Counter(len(c) for c in self.chains).items())),
            "relations": self.pairs["relation"].value_counts().to_dict() if len(self.pairs) else {},
        }


def build_graph(gdis_csv: str, country_filter=None) -> CascadeGraph:
    events = build_events(load_gdis(gdis_csv), country_filter=country_filter)
    pairs = detect_cascades(events)
    return CascadeGraph(events=events, pairs=pairs, chains=build_chains(pairs))
