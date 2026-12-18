"""Frozen Final LAE scenario generator.

This file contains the accepted baseline, stochastic and scenario logic.
It never imports any previous-version project module at runtime.
Only parameter.json and standard scientific Python packages are required.
"""
from __future__ import annotations
from pathlib import Path
from types import ModuleType

# Frozen baseline source: executable only in this private namespace.
_BASE_SOURCE = r'''
#!/usr/bin/env python3
"""Revised 365-day six-class LAE demand generator.

Model layers:
1) an 8 x 8 contiguous 15-km2-cell synthetic city grid with
   archetype-conditioned urban features;
2) six service-specific demand scores with signature drivers;
3) RMS/power-mean LAE activity potential;
4) mean-one exponential area activity with target max/min contrast;
5) softmax service composition calibrated by target normalized entropy;
6) exactly normalized hourly x weekday x monthly temporal factors;
7) driver-conditioned area-time service-composition interaction;
8) Gamma-Poisson daily random effect, sampled exactly via NB + multinomial.

All scenario assumptions are explicit and reproducible. No parameter is presented
as an empirical estimate of a specific city.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
B_MATRIX_PATH = Path(__file__).resolve().with_name(
    "LAE_B_matrix_8_features_v1_raw.json"
)
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Reproducible baseline configuration
# -----------------------------------------------------------------------------
SEED = 20260815
MC_SEED = 20260816
START_DATE = "2026-01-01"
N_DAYS = 365
GRID_ROWS = 8
GRID_COLS = 8
CELL_AREA_KM2 = 15.0
CELL_SIDE_KM = math.sqrt(CELL_AREA_KM2)
N_AREAS = GRID_ROWS * GRID_COLS
TOTAL_CITY_AREA_KM2 = N_AREAS * CELL_AREA_KM2
TARGET_DAILY_MEAN = 2000.0
TARGET_ANNUAL_MEAN = N_DAYS * TARGET_DAILY_MEAN

POWER_P = 2.0
ACTIVITY_CONTRAST_TARGET = 5.0
TARGET_MEAN_ENTROPY = 0.80
DAILY_CV = 0.20
K_DAILY = 1.0 / DAILY_CV**2

# Driver-conditioned spatiotemporal composition controls from the extension paper.
# M_ST,g=1 is the exact no-interaction mode. Scenario strengths may range up to 6.
M_ST_MIN = 1.0
M_ST_MAX = 6.0
M_ST_GRID = (3.0, 4.0, 5.0, 6.0)
# Equation (50): divide for every strictly positive score; only zero is neutral.
DRIVER_SHARE_EPS = 0.0

ENV_WEIGHTS = np.array([0.40, 0.35, 0.25], dtype=float)  # C, F, W

SERVICES: List[str] = [
    "Emergency",
    "Public Safety",
    "Inspection",
    "Monitoring",
    "Logistics",
    "Tourism",
]
SERVICE_KEYS = ["eme", "safe", "ins", "mon", "log", "tour"]
M_ST_BY_SERVICE = {
    "Emergency": 3.00,
    "Public Safety": 3.00,
    "Inspection": 3.00,
    "Monitoring": 3.00,
    "Logistics": 3.00,
    "Tourism": 4.00,
}
SCORE_COLS = {
    "Emergency": "emergency_demand_score",
    "Public Safety": "public_safety_demand_score",
    "Inspection": "inspection_demand_score",
    "Monitoring": "monitoring_demand_score",
    "Logistics": "logistics_demand_score",
    "Tourism": "tourism_demand_score",
}

# Order must match both each score equation and the rows of B_g in the JSON file.
SERVICE_DRIVER_SPECS = {
    "Emergency": (("R", 0.55), ("1-H", 0.35), ("P", 0.10)),
    "Public Safety": (("T", 0.50), ("P", 0.30), ("R", 0.20)),
    "Inspection": (("I", 0.70), ("B", 0.20), ("T", 0.10)),
    "Monitoring": (("E", 0.70), ("R", 0.20), ("I", 0.10)),
    "Logistics": (("B", 0.50), ("P", 0.30), ("T", 0.20)),
    "Tourism": (("V", 0.75), ("B", 0.15), ("T", 0.10)),
}
FEATURE_ORDER = ("P", "B", "V", "T", "1-H", "R", "I", "E")
FEATURE_INDEX = {feature: index for index, feature in enumerate(FEATURE_ORDER)}
SERVICE_FEATURE_ROW_INDICES = {
    service: tuple(FEATURE_INDEX[driver] for driver, _ in specs)
    for service, specs in SERVICE_DRIVER_SPECS.items()
}

# Optional request marks retained only as scenario-configured metadata.
PRIORITY = {
    "Emergency": 1,
    "Public Safety": 2,
    "Inspection": 3,
    "Monitoring": 3,
    "Logistics": 4,
    "Tourism": 5,
}
SERVICE_MEAN_MIN = {
    "Emergency": 9.0,
    "Public Safety": 10.0,
    "Inspection": 14.0,
    "Monitoring": 15.0,
    "Logistics": 7.5,
    "Tourism": 20.0,
}
SERVICE_CV = {
    "Emergency": 0.45,
    "Public Safety": 0.50,
    "Inspection": 0.55,
    "Monitoring": 0.60,
    "Logistics": 0.45,
    "Tourism": 0.55,
}
DEADLINE_RANGE = {
    "Emergency": (12, 30),
    "Public Safety": (20, 45),
    "Inspection": (45, 120),
    "Monitoring": (30, 90),
    "Logistics": (40, 120),
    "Tourism": (60, 180),
}
SERVICE_SUCCESS_RANGE = {
    "Emergency": (0.980, 0.999),
    "Public Safety": (0.960, 0.995),
    "Inspection": (0.930, 0.980),
    "Monitoring": (0.920, 0.970),
    "Logistics": (0.900, 0.960),
    "Tourism": (0.850, 0.950),
}

# -----------------------------------------------------------------------------
# Urban archetypes: scenario means for normalized non-compositional features.
# The fixed 8 x 8 layout below distributes the six archetypes across the whole
# synthetic city. It is a scenario map rather than a claim about Hanoi.
# -----------------------------------------------------------------------------
ARCHETYPES = [
    "Residential",
    "Commercial",
    "Industrial",
    "Tourism",
    "Environmental",
    "High Risk",
]

# Rows run north to south and columns west to east.  Archetypes are interleaved
# rather than placed in contiguous blocks, so no archetype is structurally tied
# to one corner or edge of the map. Counts are 11 each for Residential,
# Commercial, Industrial and Tourism, and 10 each for Environmental/High Risk.
GRID_ARCHETYPE_LAYOUT = (
    ("Residential", "Commercial", "Industrial", "Tourism", "Environmental", "High Risk", "Residential", "Commercial"),
    ("Industrial", "Tourism", "Environmental", "High Risk", "Residential", "Commercial", "Industrial", "Tourism"),
    ("Environmental", "High Risk", "Residential", "Commercial", "Industrial", "Tourism", "Environmental", "High Risk"),
    ("Residential", "Commercial", "Industrial", "Tourism", "Environmental", "High Risk", "Residential", "Commercial"),
    ("Industrial", "Tourism", "Environmental", "High Risk", "Residential", "Commercial", "Industrial", "Tourism"),
    ("Environmental", "High Risk", "Residential", "Commercial", "Industrial", "Tourism", "Environmental", "High Risk"),
    ("Residential", "Commercial", "Industrial", "Tourism", "Environmental", "High Risk", "Residential", "Commercial"),
    ("Industrial", "Tourism", "Environmental", "High Risk", "Residential", "Commercial", "Industrial", "Tourism"),
)

# Features: P, B, V, T, H, R, I
ARCHETYPE_MEANS: Dict[str, Dict[str, float]] = {
    "Residential": {
        "P": 0.76, "B": 0.28, "V": 0.15, "T": 0.60,
        "H": 0.70, "R": 0.22, "I": 0.42,
    },
    "Commercial": {
        "P": 0.55, "B": 0.85, "V": 0.35, "T": 0.48,
        "H": 0.75, "R": 0.25, "I": 0.55,
    },
    "Industrial": {
        "P": 0.30, "B": 0.42, "V": 0.08, "T": 0.55,
        "H": 0.45, "R": 0.48, "I": 0.88,
    },
    "Tourism": {
        "P": 0.40, "B": 0.50, "V": 0.90, "T": 0.35,
        "H": 0.60, "R": 0.22, "I": 0.32,
    },
    "Environmental": {
        "P": 0.42, "B": 0.18, "V": 0.28, "T": 0.40,
        "H": 0.48, "R": 0.35, "I": 0.18,
    },
    "High Risk": {
        "P": 0.50, "B": 0.38, "V": 0.15, "T": 0.42,
        "H": 0.34, "R": 0.86, "I": 0.36,
    },
}

# Dirichlet mean compositions for C, F, W, Other. Sum to one.
LAND_MEANS: Dict[str, np.ndarray] = {
    "Residential":   np.array([0.06, 0.05, 0.04, 0.85]),
    "Commercial":    np.array([0.03, 0.08, 0.04, 0.85]),
    "Industrial":    np.array([0.02, 0.02, 0.03, 0.93]),
    "Tourism":       np.array([0.05, 0.30, 0.25, 0.40]),
    "Environmental": np.array([0.28, 0.32, 0.18, 0.22]),
    "High Risk":     np.array([0.08, 0.06, 0.18, 0.68]),
}
BETA_CONCENTRATION = 18.0
LAND_CONCENTRATION = 35.0
CITY_LAT = 21.0278
CITY_LON = 105.8342
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = KM_PER_DEG_LAT * math.cos(math.radians(CITY_LAT))
SPATIAL_ADJACENCY_MODE = "rook"

# -----------------------------------------------------------------------------
# Scenario-configured temporal profiles. The raw values specify shape only;
# each service is exactly normalized over the 365-day calendar below.
# -----------------------------------------------------------------------------
HOURLY_RAW: Dict[str, np.ndarray] = {
    "Emergency": np.array([
        0.78,0.72,0.68,0.64,0.62,0.68,0.80,0.95,1.02,1.08,1.04,1.03,
        1.05,1.08,1.10,1.13,1.18,1.24,1.28,1.22,1.12,1.02,0.92,0.84]),
    "Public Safety": np.array([
        0.58,0.50,0.44,0.40,0.42,0.55,0.78,1.10,1.24,1.08,0.96,0.94,
        0.95,0.98,1.02,1.10,1.28,1.42,1.48,1.40,1.26,1.12,0.90,0.70]),
    "Inspection": np.array([
        0.08,0.06,0.05,0.05,0.06,0.10,0.35,0.85,1.35,1.55,1.55,1.45,
        1.20,1.35,1.50,1.50,1.35,1.05,0.55,0.25,0.15,0.10,0.08,0.07]),
    "Monitoring": np.array([
        0.28,0.24,0.22,0.22,0.28,0.45,0.78,1.12,1.25,1.28,1.22,1.18,
        1.12,1.16,1.24,1.30,1.34,1.28,1.10,0.86,0.66,0.50,0.40,0.32]),
    "Logistics": np.array([
        0.12,0.10,0.08,0.08,0.10,0.22,0.68,1.25,1.52,1.55,1.42,1.20,
        1.02,1.08,1.28,1.48,1.58,1.50,1.28,0.92,0.62,0.38,0.24,0.16]),
    "Tourism": np.array([
        0.05,0.04,0.03,0.03,0.04,0.08,0.22,0.55,0.95,1.25,1.48,1.58,
        1.62,1.64,1.60,1.54,1.42,1.25,1.00,0.68,0.40,0.22,0.12,0.07]),
}

WEEKDAY_RAW: Dict[str, np.ndarray] = {
    "Emergency": np.array([1.00,1.00,1.00,1.00,1.00,1.00,1.00]),
    "Public Safety": np.array([0.94,0.94,0.95,0.97,1.05,1.12,1.03]),
    "Inspection": np.array([1.13,1.14,1.14,1.14,1.10,0.75,0.60]),
    "Monitoring": np.array([1.05,1.06,1.06,1.06,1.04,0.89,0.84]),
    "Logistics": np.array([1.08,1.09,1.09,1.08,1.06,0.91,0.69]),
    "Tourism": np.array([0.82,0.82,0.84,0.88,1.00,1.38,1.26]),
}

MONTHLY_RAW: Dict[str, np.ndarray] = {
    "Emergency": np.array([0.96,0.95,0.96,0.99,1.04,1.08,1.10,1.09,1.05,1.00,0.91,0.90]),
    "Public Safety": np.array([1.04,1.00,0.96,0.95,0.96,0.98,1.00,1.01,1.00,1.00,1.04,1.08]),
    "Inspection": np.array([0.88,0.90,0.99,1.06,1.10,1.10,1.06,1.01,1.05,1.05,0.95,0.84]),
    "Monitoring": np.array([0.86,0.86,0.91,1.00,1.10,1.15,1.16,1.15,1.10,1.00,0.90,0.85]),
    "Logistics": np.array([0.96,0.91,0.95,1.00,1.00,0.96,0.95,0.96,1.00,1.06,1.14,1.24]),
    "Tourism": np.array([0.76,0.75,0.84,0.96,1.10,1.25,1.30,1.21,1.06,0.96,0.90,0.94]),
}


def beta_sample(mean: float, concentration: float, rng: np.random.Generator) -> float:
    if not (0.0 < mean < 1.0):
        raise ValueError("Beta mean must lie strictly inside (0,1).")
    a = mean * concentration
    b = (1.0 - mean) * concentration
    return float(rng.beta(a, b))


def normalized_entropy(prob: np.ndarray) -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    safe = np.clip(prob, 1e-300, 1.0)
    return -np.sum(safe * np.log(safe), axis=-1) / math.log(prob.shape[-1])


def softmax_scores(scores: np.ndarray, theta: float) -> np.ndarray:
    x = theta * np.asarray(scores, dtype=float)
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=1, keepdims=True)


def bisection_root(
    f,
    lo: float,
    hi: float,
    xtol: float = 1e-12,
    rtol: float = 1e-12,
    max_iter: int = 256,
) -> float:
    """Dependency-free scalar root solver for a bracketed continuous function."""
    f_lo = float(f(lo))
    f_hi = float(f(hi))
    if f_lo == 0.0:
        return float(lo)
    if f_hi == 0.0:
        return float(hi)
    if np.signbit(f_lo) == np.signbit(f_hi):
        raise ValueError("Root is not bracketed.")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = float(f(mid))
        if f_mid == 0.0 or (hi - lo) <= xtol + rtol * abs(mid):
            return float(mid)
        if np.signbit(f_mid) == np.signbit(f_lo):
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
    return float(0.5 * (lo + hi))


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of average ranks, matching Spearman's rho."""
    rx = pd.Series(np.asarray(x)).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(np.asarray(y)).rank(method="average").to_numpy(dtype=float)
    if np.isclose(rx.std(ddof=0), 0.0) or np.isclose(ry.std(ddof=0), 0.0):
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def theta_for_target_entropy(scores: np.ndarray, target_entropy: float) -> float:
    if not (0.0 < target_entropy <= 1.0):
        raise ValueError("Target entropy must lie in (0,1].")
    if np.isclose(target_entropy, 1.0):
        return 0.0

    def f(theta: float) -> float:
        return float(normalized_entropy(softmax_scores(scores, theta)).mean() - target_entropy)

    lo, hi = 0.0, 1.0
    while f(hi) > 0.0 and hi < 1e4:
        hi *= 2.0
    if f(hi) > 0.0:
        raise RuntimeError("Could not bracket theta for target entropy.")
    return bisection_root(f, lo, hi, xtol=1e-12, rtol=1e-12)


def power_mean(scores: np.ndarray, p: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if np.isinf(p):
        return scores.max(axis=1)
    if p <= 0:
        raise ValueError("p must be positive.")
    return np.mean(scores**p, axis=1)**(1.0 / p)


def activity_multiplier_from_scores(
    scores: np.ndarray,
    p: float = POWER_P,
    contrast: float = ACTIVITY_CONTRAST_TARGET,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    d = power_mean(scores, p)
    mu = d.mean()
    sigma = d.std(ddof=0)
    if sigma <= 0:
        raise RuntimeError("Area activity potential has zero variance.")
    z = (d - mu) / sigma
    dz = float(z.max() - z.min())
    if dz <= 0 or contrast <= 1:
        gamma = 0.0
    else:
        gamma = math.log(contrast) / dz
    raw = np.exp(gamma * z)
    a = raw / raw.mean()
    return d, z, a, float(gamma)


def grid_area_id(row: int, col: int) -> str:
    """Return the row-major identifier for a zero-based grid cell."""
    return f"A{row * GRID_COLS + col + 1:03d}"


def grid_neighbor_ids(row: int, col: int) -> list[str]:
    """Return edge-sharing (rook) neighbors in N, E, S, W order."""
    neighbors = []
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        rr, cc = row + dr, col + dc
        if 0 <= rr < GRID_ROWS and 0 <= cc < GRID_COLS:
            neighbors.append(grid_area_id(rr, cc))
    return neighbors


def grid_cell_geometry(row: int, col: int) -> dict:
    """Create exact local-km geometry and display lon/lat geometry for a cell."""
    half_width = GRID_COLS * CELL_SIDE_KM / 2.0
    half_height = GRID_ROWS * CELL_SIDE_KM / 2.0
    x_min = -half_width + col * CELL_SIDE_KM
    x_max = x_min + CELL_SIDE_KM
    # Grid rows are stored north-to-south, so row 0 has the largest y values.
    y_max = half_height - row * CELL_SIDE_KM
    y_min = y_max - CELL_SIDE_KM
    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)

    lon_min = CITY_LON + x_min / KM_PER_DEG_LON
    lon_max = CITY_LON + x_max / KM_PER_DEG_LON
    lat_min = CITY_LAT + y_min / KM_PER_DEG_LAT
    lat_max = CITY_LAT + y_max / KM_PER_DEG_LAT
    lon_center = CITY_LON + x_center / KM_PER_DEG_LON
    lat_center = CITY_LAT + y_center / KM_PER_DEG_LAT
    polygon = [
        [lon_min, lat_min],
        [lon_max, lat_min],
        [lon_max, lat_max],
        [lon_min, lat_max],
        [lon_min, lat_min],
    ]
    wkt_points = ", ".join(f"{lon:.10f} {lat:.10f}" for lon, lat in polygon)
    neighbors = grid_neighbor_ids(row, col)
    return {
        "grid_row": row + 1,
        "grid_col": col + 1,
        "cell_area_km2": CELL_AREA_KM2,
        "cell_side_km": CELL_SIDE_KM,
        "centroid_x_km": x_center,
        "centroid_y_km": y_center,
        "x_min_km": x_min,
        "x_max_km": x_max,
        "y_min_km": y_min,
        "y_max_km": y_max,
        "latitude": lat_center,
        "longitude": lon_center,
        "latitude_min": lat_min,
        "latitude_max": lat_max,
        "longitude_min": lon_min,
        "longitude_max": lon_max,
        "polygon_wkt": f"POLYGON(({wkt_points}))",
        "rook_neighbor_count": len(neighbors),
        "rook_neighbor_ids": ";".join(neighbors),
    }


def build_grid_adjacency(areas: pd.DataFrame) -> pd.DataFrame:
    """Return each undirected edge-sharing pair exactly once."""
    lookup = {
        (int(row.grid_row) - 1, int(row.grid_col) - 1): str(row.area_id)
        for row in areas.itertuples()
    }
    records = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            source = lookup[(row, col)]
            for dr, dc, direction in ((0, 1, "east"), (1, 0, "south")):
                rr, cc = row + dr, col + dc
                if rr < GRID_ROWS and cc < GRID_COLS:
                    records.append({
                        "source_area_id": source,
                        "target_area_id": lookup[(rr, cc)],
                        "direction_from_source": direction,
                        "shared_edge_length_km": CELL_SIDE_KM,
                    })
    return pd.DataFrame(records)


def spatial_grid_geojson(areas: pd.DataFrame) -> dict:
    """Serialize grid polygons and selected model attributes as GeoJSON."""
    optional_properties = [
        "population", "population_norm", "business_density", "tourism_score",
        "traffic_score", "hospital_access", "risk_score",
        "infrastructure_density", "environment_score",
        "lae_activity_potential", "activity_multiplier", "service_entropy",
    ]
    features = []
    for row in areas.to_dict(orient="records"):
        ring = [
            [float(row["longitude_min"]), float(row["latitude_min"])],
            [float(row["longitude_max"]), float(row["latitude_min"])],
            [float(row["longitude_max"]), float(row["latitude_max"])],
            [float(row["longitude_min"]), float(row["latitude_max"])],
            [float(row["longitude_min"]), float(row["latitude_min"])],
        ]
        properties = {
            "area_id": row["area_id"],
            "area_type": row["area_type"],
            "grid_row": int(row["grid_row"]),
            "grid_col": int(row["grid_col"]),
            "cell_area_km2": float(row["cell_area_km2"]),
            "rook_neighbor_ids": row["rook_neighbor_ids"],
        }
        for key in optional_properties:
            if key in row:
                properties[key] = float(row[key]) if key != "population" else int(row[key])
        features.append({
            "type": "Feature",
            "id": row["area_id"],
            "properties": properties,
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    return {
        "type": "FeatureCollection",
        "name": "LAE synthetic 8x8 grid",
        "crs_note": (
            "Cell areas are exact in the local kilometre grid; WGS84 lon/lat "
            "coordinates are an affine display transform centred on CITY_LAT/CITY_LON."
        ),
        "features": features,
    }


def validate_spatial_grid(areas: pd.DataFrame) -> dict:
    """Fail fast if area, coverage or rook-topology invariants are violated."""
    if len(areas) != N_AREAS:
        raise RuntimeError(f"Expected {N_AREAS} grid cells, found {len(areas)}.")
    if areas["area_id"].nunique() != N_AREAS:
        raise RuntimeError("Grid area identifiers must be unique.")
    if areas[["grid_row", "grid_col"]].drop_duplicates().shape[0] != N_AREAS:
        raise RuntimeError("Every grid row/column location must occur exactly once.")
    if not np.allclose(areas["cell_area_km2"], CELL_AREA_KM2, atol=1e-12):
        raise RuntimeError("Every grid cell must have the configured 15 km2 area.")
    total_area = float(areas["cell_area_km2"].sum())
    if not math.isclose(total_area, TOTAL_CITY_AREA_KM2, abs_tol=1e-10):
        raise RuntimeError("Grid cells do not sum to the configured city area.")

    adjacency = build_grid_adjacency(areas)
    expected_edges = GRID_ROWS * (GRID_COLS - 1) + GRID_COLS * (GRID_ROWS - 1)
    if len(adjacency) != expected_edges:
        raise RuntimeError("Unexpected number of rook-adjacency edges.")
    degree = pd.concat(
        [adjacency["source_area_id"], adjacency["target_area_id"]],
        ignore_index=True,
    ).value_counts().reindex(areas["area_id"], fill_value=0)
    if int(degree.min()) != 2 or int(degree.max()) != 4:
        raise RuntimeError("An 8 x 8 rook grid must have degrees between two and four.")
    return {
        "grid_shape": [GRID_ROWS, GRID_COLS],
        "n_cells": N_AREAS,
        "cell_area_km2": CELL_AREA_KM2,
        "total_city_area_km2": total_area,
        "adjacency_mode": SPATIAL_ADJACENCY_MODE,
        "undirected_adjacency_edges": int(len(adjacency)),
        "minimum_neighbor_count": int(degree.min()),
        "maximum_neighbor_count": int(degree.max()),
        "archetype_cell_counts": {
            str(key): int(value)
            for key, value in areas["area_type"].value_counts().reindex(ARCHETYPES).items()
        },
    }


def save_spatial_grid_outputs(areas: pd.DataFrame, directory: Path = DATA_DIR) -> dict:
    """Write polygon, adjacency and topology outputs used by spatial modules."""
    audit = validate_spatial_grid(areas)
    build_grid_adjacency(areas).to_csv(directory / "area_grid_adjacency.csv", index=False)
    (directory / "synthetic_urban_areas_lae_revised.geojson").write_text(
        json.dumps(spatial_grid_geojson(areas), indent=2),
        encoding="utf-8",
    )
    (directory / "area_grid_topology_summary.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )
    return audit


def generate_areas(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    if len(GRID_ARCHETYPE_LAYOUT) != GRID_ROWS or any(
        len(row) != GRID_COLS for row in GRID_ARCHETYPE_LAYOUT
    ):
        raise RuntimeError("GRID_ARCHETYPE_LAYOUT must match GRID_ROWS x GRID_COLS.")

    for grid_row in range(GRID_ROWS):
        for grid_col in range(GRID_COLS):
            archetype = GRID_ARCHETYPE_LAYOUT[grid_row][grid_col]
            if archetype not in ARCHETYPES:
                raise RuntimeError(f"Unknown grid archetype: {archetype}")
            means = ARCHETYPE_MEANS[archetype]
            land_alpha = LAND_MEANS[archetype] * LAND_CONCENTRATION
            feats = {k: beta_sample(v, BETA_CONCENTRATION, rng) for k, v in means.items()}
            land = rng.dirichlet(land_alpha)
            c, f, w, other = map(float, land)

            # Raw population is an interpretable display field; P is the actual normalized model feature.
            population = int(round(5000 + 95000 * feats["P"]))
            geometry = grid_cell_geometry(grid_row, grid_col)

            rows.append({
                "area_id": grid_area_id(grid_row, grid_col),
                "area_type": archetype,
                "population": population,
                "population_norm": feats["P"],
                "business_density": feats["B"],
                "tourism_score": feats["V"],
                "traffic_score": feats["T"],
                "hospital_access": feats["H"],
                "risk_score": feats["R"],
                "infrastructure_density": feats["I"],
                "cropland_share": c,
                "forest_share": f,
                "water_share": w,
                "other_land_share": other,
                **geometry,
            })

    df = pd.DataFrame(rows)
    if not np.allclose(
        df[["cropland_share", "forest_share", "water_share", "other_land_share"]].sum(axis=1),
        1.0,
    ):
        raise RuntimeError("Land shares must sum to one.")
    validate_spatial_grid(df)
    return df


def compute_scores(areas: pd.DataFrame, env_weights: np.ndarray = ENV_WEIGHTS) -> pd.DataFrame:
    df = areas.copy()
    P = df["population_norm"].to_numpy()
    B = df["business_density"].to_numpy()
    V = df["tourism_score"].to_numpy()
    T = df["traffic_score"].to_numpy()
    H = df["hospital_access"].to_numpy()
    R = df["risk_score"].to_numpy()
    I = df["infrastructure_density"].to_numpy()
    C = df["cropland_share"].to_numpy()
    F = df["forest_share"].to_numpy()
    W = df["water_share"].to_numpy()

    env_weights = np.asarray(env_weights, dtype=float)
    env_weights = env_weights / env_weights.sum()
    # Because C, F, and W are mutually exclusive land shares with C+F+W<=1,
    # the unscaled weighted sum is bounded above by max(env_weights), not by 1.
    # Divide by that attainable maximum so the composite again lies in [0,1].
    E_raw = env_weights[0] * C + env_weights[1] * F + env_weights[2] * W
    E = E_raw / env_weights.max()

    # Signature-driver score design agreed for the revised paper.
    df["environment_score_raw"] = E_raw
    df["environment_score"] = E
    df["logistics_demand_score"] = 0.50 * B + 0.30 * P + 0.20 * T
    df["emergency_demand_score"] = 0.55 * R + 0.35 * (1.0 - H) + 0.10 * P
    df["public_safety_demand_score"] = 0.50 * T + 0.30 * P + 0.20 * R
    df["inspection_demand_score"] = 0.70 * I + 0.20 * B + 0.10 * T
    df["monitoring_demand_score"] = 0.70 * E + 0.20 * R + 0.10 * I
    df["tourism_demand_score"] = 0.75 * V + 0.15 * B + 0.10 * T

    score_cols = list(SCORE_COLS.values())
    if not df[score_cols].apply(lambda s: s.between(0, 1).all()).all():
        raise RuntimeError("All six demand scores must lie in [0,1].")
    return df


def score_matrix(areas: pd.DataFrame) -> np.ndarray:
    return np.column_stack([areas[SCORE_COLS[s]].to_numpy() for s in SERVICES])


def add_activity_and_service_mix(areas: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    df = areas.copy()
    scores = score_matrix(df)
    d, z, activity, gamma = activity_multiplier_from_scores(scores)
    theta = theta_for_target_entropy(scores, TARGET_MEAN_ENTROPY)
    pi = softmax_scores(scores, theta)
    entropy = normalized_entropy(pi)

    df["lae_activity_potential"] = d
    df["activity_zscore"] = z
    df["activity_multiplier"] = activity
    df["service_entropy"] = entropy
    for gi, service in enumerate(SERVICES):
        df[f"pi_{SERVICE_KEYS[gi]}"] = pi[:, gi]

    meta = {
        "power_p": POWER_P,
        "activity_contrast_target": ACTIVITY_CONTRAST_TARGET,
        "activity_gamma": gamma,
        "activity_contrast_achieved": float(activity.max() / activity.min()),
        "target_mean_entropy": TARGET_MEAN_ENTROPY,
        "theta": theta,
        "mean_entropy_achieved": float(entropy.mean()),
        "activity_mean": float(activity.mean()),
    }
    return df, pi, meta


def normalize_mean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        raise ValueError("Temporal factors must be strictly positive.")
    return x / x.mean()


def build_temporal_profiles(dates: pd.DatetimeIndex) -> Tuple[np.ndarray, dict]:
    tau = np.empty((len(SERVICES), len(dates), 24), dtype=float)
    saved = {"hourly": {}, "weekday": {}, "monthly": {}}
    dow = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy() - 1
    for gi, service in enumerate(SERVICES):
        h = normalize_mean(HOURLY_RAW[service])
        w = normalize_mean(WEEKDAY_RAW[service])
        m_raw = MONTHLY_RAW[service].astype(float)
        # Calendar-weighted monthly normalization.
        m = m_raw / np.mean(m_raw[month])
        r = w[dow, None] * m[month, None] * h[None, :]
        z_time = r.mean()
        tau[gi] = r / z_time
        if not np.isclose(tau[gi].mean(), 1.0):
            raise RuntimeError("Temporal profile mean must equal one.")
        saved["hourly"][service] = h.tolist()
        saved["weekday"][service] = w.tolist()
        saved["monthly"][service] = m.tolist()
    return tau, saved


def driver_feature_arrays(areas: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Return the existing score drivers, without introducing new spatial features."""
    return {
        "P": areas["population_norm"].to_numpy(dtype=float),
        "B": areas["business_density"].to_numpy(dtype=float),
        "V": areas["tourism_score"].to_numpy(dtype=float),
        "T": areas["traffic_score"].to_numpy(dtype=float),
        "1-H": 1.0 - areas["hospital_access"].to_numpy(dtype=float),
        "R": areas["risk_score"].to_numpy(dtype=float),
        "I": areas["infrastructure_density"].to_numpy(dtype=float),
        "E": areas["environment_score"].to_numpy(dtype=float),
    }


def driver_contribution_shares(areas: pd.DataFrame) -> np.ndarray:
    """Compute u_i,g,k = a_g,k v_i,g,k / S_i^g (paper Eqs. 3-5)."""
    features = driver_feature_arrays(areas)
    scores = score_matrix(areas)
    shares = np.zeros((len(areas), len(SERVICES), 3), dtype=float)

    for gi, service in enumerate(SERVICES):
        specs = SERVICE_DRIVER_SPECS[service]
        terms = np.column_stack([weight * features[driver] for driver, weight in specs])
        if not np.allclose(terms.sum(axis=1), scores[:, gi], rtol=0.0, atol=1e-12):
            raise RuntimeError(f"Driver terms do not reconstruct the {service} score.")
        positive = scores[:, gi] > DRIVER_SHARE_EPS
        shares[positive, gi, :] = terms[positive] / scores[positive, gi, None]

    positive_scores = scores > DRIVER_SHARE_EPS
    if not np.allclose(shares.sum(axis=2)[positive_scores], 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("Positive-score driver-contribution shares must sum to one.")
    if np.any(shares < -1e-15):
        raise RuntimeError("Driver-contribution shares must be non-negative.")
    return shares


def load_feature_dynamic_matrix(dates: pd.DatetimeIndex) -> Tuple[np.ndarray, dict]:
    """Load, center, and normalize the eight global feature rows exactly once."""
    payload = json.loads(B_MATRIX_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1.0":
        raise ValueError("Unsupported global feature-dynamic B schema version.")
    if len(dates) == 0 or np.any(dates.year.to_numpy() != dates[0].year):
        raise ValueError("B calendar validation requires one non-empty benchmark year.")
    benchmark_year = int(payload["basis"]["benchmark_year"])
    matrix_version = payload["basis"].get("matrix_version")
    if matrix_version != "feature_dynamic_v1_raw":
        raise ValueError(f"Unsupported global B matrix version: {matrix_version}.")
    if int(dates[0].year) != benchmark_year:
        raise ValueError(
            f"B is calendar-centered for {benchmark_year}, not {dates[0].year}."
        )

    if tuple(payload.get("feature_order", ())) != FEATURE_ORDER:
        raise ValueError(
            f"Global B feature order mismatch: {payload.get('feature_order')} != {FEATURE_ORDER}."
        )
    raw_matrix = np.asarray(payload["B_matrix_8x43_raw"], dtype=float)
    if raw_matrix.shape != (len(FEATURE_ORDER), 43) or payload.get("B_shape") != [8, 43]:
        raise ValueError("Global feature-dynamic B must have shape 8x43.")
    for feature_index, feature in enumerate(FEATURE_ORDER):
        entry = payload["features"][feature]
        if entry.get("feature_id") != feature:
            raise ValueError(f"Feature entry mismatch for {feature}.")
        assembled = np.asarray(
            entry["B_H_24_raw"] + entry["B_W_7_raw"] + entry["B_M_12_raw"],
            dtype=float,
        )
        if not np.array_equal(raw_matrix[feature_index], assembled):
            raise ValueError(f"Stored B row and component blocks disagree for feature {feature}.")
        if not (float(assembled.min()) < 0.0 < float(assembled.max())):
            raise ValueError(f"Raw B row {feature} must contain both negative and positive values.")

    precision = int(payload["basis"].get("coefficient_precision_decimals", 2))
    scale = 10.0**precision
    if not np.allclose(raw_matrix * scale, np.round(raw_matrix * scale), atol=1e-9):
        raise ValueError(f"Raw global B exceeds {precision}-decimal precision.")

    dow = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy() - 1
    raw_hour = raw_matrix[:, :24].copy()
    raw_weekday = raw_matrix[:, 24:31].copy()
    raw_monthly = raw_matrix[:, 31:43].copy()
    raw_hour -= raw_hour.mean(axis=1, keepdims=True)
    raw_weekday -= raw_weekday[:, dow].mean(axis=1)[:, None]
    raw_monthly -= raw_monthly[:, month].mean(axis=1)[:, None]

    raw_combined = (
        raw_hour[:, None, :]
        + raw_weekday[:, dow][:, :, None]
        + raw_monthly[:, month][:, :, None]
    )
    normalization = np.max(np.abs(raw_combined), axis=(1, 2))
    if np.any(normalization <= 0.0):
        raise ValueError("A global B feature row has no temporal variation.")
    centered_matrix = np.concatenate([raw_hour, raw_weekday, raw_monthly], axis=1)
    matrix = centered_matrix / normalization[:, None]

    hour = matrix[:, :24]
    weekday = matrix[:, 24:31]
    monthly = matrix[:, 31:43]
    center_errors = np.concatenate([
        hour.mean(axis=1),
        weekday[:, dow].mean(axis=1),
        monthly[:, month].mean(axis=1),
    ])
    max_centering_error = float(np.max(np.abs(center_errors)))
    combined = (
        hour[:, None, :]
        + weekday[:, dow][:, :, None]
        + monthly[:, month][:, :, None]
    )
    max_abs_psi = float(np.max(np.abs(combined)))

    if max_centering_error > 1e-8:
        raise RuntimeError("Global B blocks are not calendar-centered to numerical tolerance.")
    if max_abs_psi > 1.0 + 1e-8:
        raise RuntimeError("A normalized global feature response falls outside [-1,1].")

    metadata = {
        "source_file": B_MATRIX_PATH.name,
        "schema_version": payload["schema_version"],
        "matrix_version": matrix_version,
        "benchmark_year": benchmark_year,
        "design_status": payload["basis"]["design_status"],
        "feature_order": list(FEATURE_ORDER),
        "global_matrix_shape": list(matrix.shape),
        "raw_coefficients": True,
        "calendar_centering_applied_in_code": True,
        "row_normalization_applied_in_code": True,
        "normalization_pass_count": 1,
        "max_abs_centering_error": max_centering_error,
        "max_abs_psi": max_abs_psi,
    }
    return matrix, metadata


def select_service_bg_matrices(feature_matrix: np.ndarray) -> np.ndarray:
    """Return each 3x43 B_g as an exact row-selected view of global B."""
    feature_matrix = np.asarray(feature_matrix, dtype=float)
    if feature_matrix.shape != (len(FEATURE_ORDER), 43):
        raise ValueError("feature_matrix must have shape 8x43.")
    row_indices = np.asarray(
        [SERVICE_FEATURE_ROW_INDICES[service] for service in SERVICES], dtype=int
    )
    matrices = feature_matrix[row_indices]
    if matrices.shape != (len(SERVICES), 3, 43):
        raise RuntimeError("Row-selected service matrices must have shape 6x3x43.")
    return matrices


def load_bg_matrices(dates: pd.DatetimeIndex) -> Tuple[np.ndarray, dict]:
    """Load global B once, then derive every B_g by exact row selection."""
    feature_matrix, metadata = load_feature_dynamic_matrix(dates)
    matrices = select_service_bg_matrices(feature_matrix)
    max_shared_difference = 0.0
    for feature in FEATURE_ORDER:
        selected_rows = []
        for gi, service in enumerate(SERVICES):
            for ki, (driver, _weight) in enumerate(SERVICE_DRIVER_SPECS[service]):
                if driver == feature:
                    selected_rows.append(matrices[gi, ki])
        if len(selected_rows) > 1:
            stacked = np.asarray(selected_rows)
            max_shared_difference = max(
                max_shared_difference,
                float(np.max(np.abs(stacked - stacked[0]))),
            )
    if max_shared_difference > 1e-12:
        raise RuntimeError("Services do not share identical rows for a common feature.")
    metadata = {
        **metadata,
        "service_feature_row_indices": {
            service: list(SERVICE_FEATURE_ROW_INDICES[service]) for service in SERVICES
        },
        "service_bg_construction": "exact row selection from global feature matrix",
        "max_abs_shared_feature_row_difference": max_shared_difference,
    }
    return matrices, metadata


def build_driver_temporal_response(bg: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Compute psi_g,k,d,h by adding hourly, weekday and monthly B_g blocks."""
    dow = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy() - 1
    hour = bg[:, :, :24][None, :, :, :]
    weekday = np.transpose(bg[:, :, 24:31][:, :, dow], (2, 0, 1))[:, :, :, None]
    monthly = np.transpose(bg[:, :, 31:43][:, :, month], (2, 0, 1))[:, :, :, None]
    psi = hour + weekday + monthly  # [day, service, driver, hour]
    if np.max(np.abs(psi)) > 1.0 + 1e-8:
        raise RuntimeError("Normalized driver response psi falls outside [-1,1].")
    return psi


def normalize_m_st_by_service(
    m_st_by_service: Mapping[str, float] | Sequence[float] | float,
) -> np.ndarray:
    """Return M_ST,g in canonical service order and enforce the configured bounds."""
    if isinstance(m_st_by_service, Mapping):
        missing = set(SERVICES) - set(m_st_by_service)
        extra = set(m_st_by_service) - set(SERVICES)
        if missing or extra:
            raise ValueError(f"M_ST_BY_SERVICE keys mismatch; missing={missing}, extra={extra}.")
        values = np.asarray([m_st_by_service[s] for s in SERVICES], dtype=float)
    elif np.isscalar(m_st_by_service):
        values = np.full(len(SERVICES), float(m_st_by_service), dtype=float)
    else:
        values = np.asarray(m_st_by_service, dtype=float)
        if values.shape != (len(SERVICES),):
            raise ValueError(f"M_ST values must have shape ({len(SERVICES)},).")
    if not np.all(np.isfinite(values)):
        raise ValueError("M_ST values must be finite.")
    if np.any(values < M_ST_MIN) or np.any(values > M_ST_MAX):
        raise ValueError(f"Every M_ST,g must lie in [{M_ST_MIN},{M_ST_MAX}].")
    return values


def apply_dynamic_service_composition(
    baseline_lam: np.ndarray,
    contribution_shares: np.ndarray,
    psi: np.ndarray,
    m_st_by_service: Mapping[str, float] | Sequence[float] | float,
) -> Tuple[np.ndarray, dict]:
    """Apply paper Eqs. 18 and 21-31 before the Gamma-Poisson/U_d layer."""
    m_st = normalize_m_st_by_service(m_st_by_service)
    delta_st = np.log(m_st)
    shape = np.einsum("agk,dgkh->dagh", contribution_shares, psi, optimize=True)
    eta = shape * delta_st[None, None, :, None]
    if np.max(np.abs(shape)) > 1.0 + 1e-8:
        raise RuntimeError("Area-specific interaction shape s falls outside [-1,1].")
    if np.any(np.abs(eta) > delta_st[None, None, :, None] + 1e-8):
        raise RuntimeError("Log tilt eta exceeds its configured bound.")

    baseline_total = baseline_lam.sum(axis=2, keepdims=True)
    tilted = baseline_lam * np.exp(eta)
    dynamic_chi = tilted / tilted.sum(axis=2, keepdims=True)
    composition_sum_error = dynamic_chi.sum(axis=2) - 1.0
    if np.any(dynamic_chi <= 0.0):
        raise RuntimeError("Dynamic service composition must be strictly positive.")
    if np.max(np.abs(composition_sum_error)) > 1e-12:
        raise RuntimeError("Dynamic service composition must sum to one.")
    dynamic_lam = baseline_total * dynamic_chi

    conservation = dynamic_lam.sum(axis=2, keepdims=True) - baseline_total
    baseline_chi = baseline_lam / baseline_total
    midpoint = 0.5 * (baseline_chi + dynamic_chi)
    jsd = 0.5 * np.sum(
        baseline_chi * np.log(baseline_chi / midpoint)
        + dynamic_chi * np.log(dynamic_chi / midpoint),
        axis=2,
    )
    baseline_entropy = normalized_entropy(np.moveaxis(baseline_chi, 2, -1))
    dynamic_entropy = normalized_entropy(np.moveaxis(dynamic_chi, 2, -1))
    baseline_class = baseline_lam.sum(axis=(0, 1, 3))
    dynamic_class = dynamic_lam.sum(axis=(0, 1, 3))
    baseline_class /= baseline_class.sum()
    dynamic_class /= dynamic_class.sum()

    diagnostics = {
        "m_st_by_service": {
            service: float(m_st[gi]) for gi, service in enumerate(SERVICES)
        },
        "delta_st_by_service": {
            service: float(delta_st[gi]) for gi, service in enumerate(SERVICES)
        },
        "m_st_min": float(m_st.min()),
        "m_st_max": float(m_st.max()),
        "min_s": float(shape.min()),
        "max_s": float(shape.max()),
        "min_eta": float(eta.min()),
        "max_eta": float(eta.max()),
        "max_abs_eta": float(np.max(np.abs(eta))),
        "max_abs_eta_by_service": {
            service: float(np.max(np.abs(eta[:, :, gi, :])))
            for gi, service in enumerate(SERVICES)
        },
        "min_pre_normalization_tilt": float(np.exp(eta).min()),
        "max_pre_normalization_tilt": float(np.exp(eta).max()),
        "max_calendar_mean_abs_eta": float(np.max(np.abs(eta.mean(axis=(0, 3))))),
        "min_dynamic_composition": float(dynamic_chi.min()),
        "max_abs_dynamic_composition_sum_error": float(
            np.max(np.abs(composition_sum_error))
        ),
        "mean_jsd_baseline_vs_dynamic": float(jsd.mean()),
        "max_jsd_baseline_vs_dynamic": float(jsd.max()),
        "mean_normalized_entropy_change": float((dynamic_entropy - baseline_entropy).mean()),
        "dominant_service_change_fraction": float(
            np.mean(np.argmax(baseline_chi, axis=2) != np.argmax(dynamic_chi, axis=2))
        ),
        "max_abs_annual_class_share_shift": float(np.max(np.abs(dynamic_class - baseline_class))),
        "max_abs_area_time_conservation_error": float(np.max(np.abs(conservation))),
        # Sum the already paired cell-wise conservation residuals. Subtracting
        # two independently accumulated ~730k totals adds avoidable roundoff.
        "annual_total_conservation_error": float(conservation.sum()),
        "max_abs_area_annual_conservation_error": float(
            np.max(np.abs(dynamic_lam.sum(axis=(0, 2, 3)) - baseline_lam.sum(axis=(0, 2, 3))))
        ),
        "baseline_class_shares": {
            service: float(baseline_class[gi]) for gi, service in enumerate(SERVICES)
        },
        "dynamic_class_shares": {
            service: float(dynamic_class[gi]) for gi, service in enumerate(SERVICES)
        },
    }
    return dynamic_lam, diagnostics


def build_baseline_intensity(
    areas: pd.DataFrame,
    pi: np.ndarray,
    dates: pd.DatetimeIndex,
) -> Tuple[np.ndarray, np.ndarray, dict, float]:
    """Build the calibrated deterministic intensity before interaction and U_d."""
    tau, temporal = build_temporal_profiles(dates)
    activity = areas["activity_multiplier"].to_numpy()

    # With mean(A)=1, sum_g pi_i,g=1, and calendar mean(tau_g)=1,
    # the denominator simplifies exactly to N_A * N_DAYS * 24.
    kappa = TARGET_ANNUAL_MEAN / (len(areas) * len(dates) * 24.0)

    base = (
        activity[None, :, None, None]
        * pi[None, :, :, None]
        * np.transpose(tau, (1, 0, 2))[:, None, :, :]
    )
    baseline_lam = kappa * base
    if not np.isclose(baseline_lam.sum(), TARGET_ANNUAL_MEAN, rtol=1e-12, atol=1e-8):
        raise RuntimeError("Baseline annual expected count was not preserved.")
    return baseline_lam, tau, temporal, float(kappa)


def build_intensity(
    areas: pd.DataFrame,
    pi: np.ndarray,
    dates: pd.DatetimeIndex,
    m_st_by_service: Mapping[str, float] | Sequence[float] | float | None = None,
):
    baseline_lam, tau, temporal, kappa = build_baseline_intensity(areas, pi, dates)
    configured_strength = M_ST_BY_SERVICE if m_st_by_service is None else m_st_by_service

    # Deterministic driver-conditioned interaction. This is intentionally applied
    # after baseline calibration and before the stochastic Gamma-Poisson/U_d step.
    bg, bg_metadata = load_bg_matrices(dates)
    contribution_shares = driver_contribution_shares(areas)
    psi = build_driver_temporal_response(bg, dates)
    lam, configured_diagnostics = apply_dynamic_service_composition(
        baseline_lam, contribution_shares, psi, configured_strength
    )
    daily_lambda = lam.sum(axis=(1, 2, 3))

    strength_sensitivity = []
    for m_st in [1.0, *M_ST_GRID]:
        candidate_lam, row = apply_dynamic_service_composition(
            baseline_lam, contribution_shares, psi, m_st
        )
        row["regime_label"] = f"global_{m_st:.2f}"
        if m_st == 1.0:
            null_error = float(np.max(np.abs(candidate_lam - baseline_lam)))
            row["max_abs_no_interaction_error"] = null_error
            if null_error > 1e-12:
                raise RuntimeError("M_ST=1 did not recover the baseline intensity.")
        strength_sensitivity.append(row)
    positive_scores = score_matrix(areas) > DRIVER_SHARE_EPS
    share_sums = contribution_shares.sum(axis=2)
    simplex_error = (
        float(np.max(np.abs(share_sums[positive_scores] - 1.0)))
        if np.any(positive_scores)
        else 0.0
    )
    zero_score_neutrality_error = (
        float(np.max(np.abs(contribution_shares[~positive_scores])))
        if np.any(~positive_scores)
        else 0.0
    )
    interaction = {
        "bg": bg_metadata,
        "driver_share_epsilon": DRIVER_SHARE_EPS,
        "driver_shares": {
            "min": float(contribution_shares.min()),
            "max": float(contribution_shares.max()),
            "max_abs_simplex_error": simplex_error,
            "max_abs_zero_score_neutrality_error": zero_score_neutrality_error,
        },
        "configured": configured_diagnostics,
        "strength_sensitivity": strength_sensitivity,
    }

    if not np.isclose(lam.sum(), TARGET_ANNUAL_MEAN, rtol=1e-12, atol=1e-8):
        raise RuntimeError("Annual expected count was not preserved.")
    if not np.allclose(daily_lambda, baseline_lam.sum(axis=(1, 2, 3)), rtol=0.0, atol=1e-10):
        raise RuntimeError("Interaction changed a daily expected total.")
    return (
        lam,
        daily_lambda,
        tau,
        temporal,
        kappa,
        interaction,
        contribution_shares,
    )


DAILY_EFFECT_MODES = ("none", "common_gamma")


def sample_daily_totals(
    daily_lambda: np.ndarray,
    rng: np.random.Generator,
    daily_effect_mode: str = "common_gamma",
) -> np.ndarray:
    """Sample daily totals with U_d=1 (Poisson) or the common Gamma effect (NB)."""
    daily_lambda = np.asarray(daily_lambda, dtype=float)
    if daily_lambda.ndim != 1 or np.any(daily_lambda <= 0.0):
        raise ValueError("daily_lambda must be a positive one-dimensional array.")
    if daily_effect_mode == "none":
        return rng.poisson(daily_lambda).astype(np.int64)
    if daily_effect_mode == "common_gamma":
        p_nb = K_DAILY / (K_DAILY + daily_lambda)
        return rng.negative_binomial(K_DAILY, p_nb).astype(np.int64)
    raise ValueError(f"daily_effect_mode must be one of {DAILY_EFFECT_MODES}.")


def daily_total_theoretical_variance(
    daily_lambda: np.ndarray,
    daily_effect_mode: str,
) -> np.ndarray:
    """Return the theoretical daily-total variance for a sampler mode."""
    daily_lambda = np.asarray(daily_lambda, dtype=float)
    if daily_effect_mode == "none":
        return daily_lambda.copy()
    if daily_effect_mode == "common_gamma":
        return daily_lambda + daily_lambda**2 / K_DAILY
    raise ValueError(f"daily_effect_mode must be one of {DAILY_EFFECT_MODES}.")


def sample_daily_cell_counts(
    lam: np.ndarray,
    daily_lambda: np.ndarray,
    daily_totals: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Allocate pre-sampled daily totals over area x service x hour cells."""
    lam = np.asarray(lam, dtype=float)
    daily_lambda = np.asarray(daily_lambda, dtype=float)
    daily_totals = np.asarray(daily_totals, dtype=np.int64)
    if lam.ndim != 4 or lam.shape[0] != len(daily_lambda):
        raise ValueError("lam must have shape [day, area, service, hour].")
    if daily_totals.shape != daily_lambda.shape or np.any(daily_totals < 0):
        raise ValueError("daily_totals must be non-negative and match daily_lambda.")
    counts = np.empty(lam.shape, dtype=np.int32)
    for d, n_d in enumerate(daily_totals):
        probs = lam[d].reshape(-1) / daily_lambda[d]
        counts[d] = rng.multinomial(int(n_d), probs).reshape(lam.shape[1:])
    return counts


def generate_requests(
    areas: pd.DataFrame,
    dates: pd.DatetimeIndex,
    lam: np.ndarray,
    daily_lambda: np.ndarray,
    rng: np.random.Generator,
    daily_effect_mode: str = "common_gamma",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n_areas = len(areas)
    n_services = len(SERVICES)
    n_cells = n_areas * n_services * 24
    records = []
    daily_rows = []
    request_counter = 1

    area_ids = areas["area_id"].to_numpy()
    area_types = areas["area_type"].to_numpy()
    latitudes = areas["latitude"].to_numpy()
    longitudes = areas["longitude"].to_numpy()
    latitude_min = areas["latitude_min"].to_numpy()
    latitude_max = areas["latitude_max"].to_numpy()
    longitude_min = areas["longitude_min"].to_numpy()
    longitude_max = areas["longitude_max"].to_numpy()
    grid_rows = areas["grid_row"].to_numpy(dtype=int)
    grid_cols = areas["grid_col"].to_numpy(dtype=int)

    # Separate random streams keep daily totals, cell allocation and request marks
    # independently reproducible for factorial ablations. Spatial locations have
    # their own stream so enabling point-within-polygon sampling cannot alter
    # daily counts, allocation or request marks.
    child_seeds = rng.integers(0, np.iinfo(np.uint64).max, size=4, dtype=np.uint64)
    daily_rng = np.random.default_rng(child_seeds[0])
    allocation_rng = np.random.default_rng(child_seeds[1])
    marks_rng = np.random.default_rng(child_seeds[2])
    spatial_rng = np.random.default_rng(child_seeds[3])
    daily_totals = sample_daily_totals(daily_lambda, daily_rng, daily_effect_mode)

    for d, date in enumerate(dates):
        n_d = int(daily_totals[d])
        daily_rows.append({
            "date": date.date().isoformat(),
            "day_index": d + 1,
            "expected_count": float(daily_lambda[d]),
            "realized_count": n_d,
            "daily_effect_mode": daily_effect_mode,
        })
        if n_d == 0:
            continue

        probs = lam[d].reshape(n_cells) / daily_lambda[d]
        cell_counts = allocation_rng.multinomial(n_d, probs)
        nonzero = np.flatnonzero(cell_counts)
        for cell in nonzero:
            count = int(cell_counts[cell])
            ai = cell // (n_services * 24)
            rem = cell % (n_services * 24)
            gi = rem // 24
            hh = rem % 24
            service = SERVICES[gi]

            within = marks_rng.uniform(0.0, 60.0, size=count)
            mean = SERVICE_MEAN_MIN[service]
            cv = SERVICE_CV[service]
            shape = 1.0 / (cv * cv)
            scale = mean / shape
            service_time = marks_rng.gamma(shape=shape, scale=scale, size=count)
            dlo, dhi = DEADLINE_RANGE[service]
            deadline = marks_rng.integers(dlo, dhi + 1, size=count)
            slo, shi = SERVICE_SUCCESS_RANGE[service]
            success_req = marks_rng.uniform(slo, shi, size=count)
            # Draw a request point uniformly inside the selected rectangular
            # grid polygon rather than collapsing all requests to its centroid.
            request_latitudes = spatial_rng.uniform(latitude_min[ai], latitude_max[ai], size=count)
            request_longitudes = spatial_rng.uniform(longitude_min[ai], longitude_max[ai], size=count)

            for j in range(count):
                arrival_day = hh * 60.0 + within[j]
                records.append({
                    "request_id": f"R{request_counter:07d}",
                    "date": date.date().isoformat(),
                    "day_index": d + 1,
                    "month": int(date.month),
                    "day_of_week": date.day_name(),
                    "is_weekend": bool(date.dayofweek >= 5),
                    "area_id": area_ids[ai],
                    "area_type": area_types[ai],
                    "grid_row": int(grid_rows[ai]),
                    "grid_col": int(grid_cols[ai]),
                    "cell_area_km2": CELL_AREA_KM2,
                    "area_centroid_latitude": float(latitudes[ai]),
                    "area_centroid_longitude": float(longitudes[ai]),
                    "latitude": float(request_latitudes[j]),
                    "longitude": float(request_longitudes[j]),
                    "hour": int(hh),
                    "arrival_time_min_day": float(arrival_day),
                    "arrival_time_min_year": float(d * 1440.0 + arrival_day),
                    "service_class": service,
                    "priority_class": PRIORITY[service],
                    "service_duration_min": float(service_time[j]),
                    "deadline_min": int(deadline[j]),
                    "required_success_probability": float(success_req[j]),
                })
                request_counter += 1

    req = pd.DataFrame(records)
    daily = pd.DataFrame(daily_rows)
    return req, daily


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum(); q = q / q.sum()
    m = 0.5 * (p + q)
    out = 0.0
    mask = p > 0
    out += 0.5 * np.sum(p[mask] * np.log(p[mask] / m[mask]))
    mask = q > 0
    out += 0.5 * np.sum(q[mask] * np.log(q[mask] / m[mask]))
    return float(out)


def validation_metrics(
    req: pd.DataFrame,
    daily: pd.DataFrame,
    areas: pd.DataFrame,
    lam: np.ndarray,
    pi: np.ndarray,
    dates: pd.DatetimeIndex,
) -> dict:
    total = len(req)
    # Target marginal shares from integrated expected intensity.
    target_class = lam.sum(axis=(0, 1, 3)); target_class /= target_class.sum()
    target_area = lam.sum(axis=(0, 2, 3)); target_area /= target_area.sum()
    target_hour = lam.sum(axis=(0, 1, 2)); target_hour /= target_hour.sum()

    class_counts = req["service_class"].value_counts().reindex(SERVICES, fill_value=0).to_numpy()
    realized_class = class_counts / class_counts.sum()

    area_ids = areas["area_id"].tolist()
    area_counts = req["area_id"].value_counts().reindex(area_ids, fill_value=0).to_numpy()
    realized_area = area_counts / area_counts.sum()

    hour_counts = req["hour"].value_counts().reindex(range(24), fill_value=0).to_numpy()
    realized_hour = hour_counts / hour_counts.sum()

    # Monthly target obtained by integrating lam over dates belonging to each month.
    target_month = np.zeros(12)
    realized_month = req["month"].value_counts().reindex(range(1,13), fill_value=0).to_numpy(dtype=float)
    for month in range(1, 13):
        mask = dates.month.to_numpy() == month
        target_month[month-1] = lam[mask].sum()
    target_month /= target_month.sum(); realized_month /= realized_month.sum()

    # Interaction intentionally changes annual area-class shares, so the target
    # must be integrated from final deterministic intensity rather than static pi.
    cross = pd.crosstab(req["area_id"], req["service_class"])
    cross = cross.reindex(index=area_ids, columns=SERVICES, fill_value=0)
    realized_area_class = cross.to_numpy(dtype=float)
    row_sums = realized_area_class.sum(axis=1, keepdims=True)
    realized_area_class = np.divide(
        realized_area_class, row_sums,
        out=np.zeros_like(realized_area_class),
        where=row_sums > 0,
    )
    target_area_class = lam.sum(axis=(0, 3))
    target_area_class /= target_area_class.sum(axis=1, keepdims=True)
    area_class_mae = float(np.mean(np.abs(realized_area_class - target_area_class)))

    score_cols = list(SCORE_COLS.values())
    corr = areas[score_cols].corr().to_numpy()
    offdiag = corr[~np.eye(corr.shape[0], dtype=bool)]

    # Archetype face-validity checks for signature services.
    intended = {
        "Commercial": "Logistics",
        "Industrial": "Inspection",
        "Tourism": "Tourism",
        "Environmental": "Monitoring",
        "High Risk": "Emergency",
    }
    mean_scores = areas.groupby("area_type")[score_cols].mean()
    col_to_service = {v: k for k, v in SCORE_COLS.items()}
    archetype_results = {}
    for a, target_service in intended.items():
        row = mean_scores.loc[a]
        top_col = row.idxmax()
        archetype_results[a] = {
            "target_service": target_service,
            "top_service": col_to_service[top_col],
            "target_score": float(row[SCORE_COLS[target_service]]),
            "passed": bool(col_to_service[top_col] == target_service),
        }

    dcounts = daily["realized_count"].to_numpy()
    out = {
        "target_annual_mean": TARGET_ANNUAL_MEAN,
        "realized_annual_total": int(total),
        "annual_relative_error": float(abs(total - TARGET_ANNUAL_MEAN) / TARGET_ANNUAL_MEAN),
        "daily_mean": float(dcounts.mean()),
        "daily_std": float(dcounts.std(ddof=1)),
        "daily_min": int(dcounts.min()),
        "daily_median": float(np.median(dcounts)),
        "daily_p95": float(np.quantile(dcounts, 0.95)),
        "daily_max": int(dcounts.max()),
        "class_share_mae": float(np.mean(np.abs(realized_class - target_class))),
        "area_share_mae": float(np.mean(np.abs(realized_area - target_area))),
        "area_class_share_mae": area_class_mae,
        "area_rank_spearman": spearman_correlation(area_counts, target_area),
        "hourly_js_divergence": js_divergence(realized_hour, target_hour),
        "monthly_js_divergence": js_divergence(realized_month, target_month),
        "max_abs_pairwise_score_correlation": float(np.max(np.abs(offdiag))),
        "mean_abs_pairwise_score_correlation": float(np.mean(np.abs(offdiag))),
        "archetype_checks": archetype_results,
        "target_class_shares": {s: float(target_class[i]) for i, s in enumerate(SERVICES)},
        "realized_class_shares": {s: float(realized_class[i]) for i, s in enumerate(SERVICES)},
    }
    return out


def monte_carlo_validation(
    lam: np.ndarray,
    daily_lambda: np.ndarray,
    areas: pd.DataFrame,
    rng: np.random.Generator,
    rep_daily: int = 1000,
    rep_annual: int = 200,
) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
    p_nb = K_DAILY / (K_DAILY + daily_lambda)
    draws = rng.negative_binomial(K_DAILY, p_nb, size=(rep_daily, len(daily_lambda)))
    emp_mean = draws.mean(axis=0)
    emp_var = draws.var(axis=0, ddof=1)
    theo_mean = daily_lambda
    theo_var = daily_lambda + daily_lambda**2 / K_DAILY
    mean_rel = np.abs(emp_mean - theo_mean) / theo_mean
    var_rel = np.abs(emp_var - theo_var) / theo_var
    daily_detail = pd.DataFrame({
        "day_index": np.arange(1, len(daily_lambda)+1),
        "theoretical_mean": theo_mean,
        "empirical_mean": emp_mean,
        "theoretical_variance": theo_var,
        "empirical_variance": emp_var,
        "mean_relative_error": mean_rel,
        "variance_relative_error": var_rel,
    })

    target_class = lam.sum(axis=(0, 1, 3)); target_class /= target_class.sum()
    target_area = lam.sum(axis=(0, 2, 3)); target_area /= target_area.sum()
    target_hour = lam.sum(axis=(0, 1, 2)); target_hour /= target_hour.sum()

    metrics = []
    for r in range(rep_annual):
        n_days = rng.negative_binomial(K_DAILY, p_nb)
        ctot = np.zeros(len(SERVICES), dtype=int)
        atot = np.zeros(len(areas), dtype=int)
        htot = np.zeros(24, dtype=int)
        for d, n_d in enumerate(n_days):
            n_d = int(n_d)
            if n_d <= 0:
                continue
            cell_prob = lam[d].reshape(-1) / daily_lambda[d]
            counts = rng.multinomial(n_d, cell_prob).reshape(len(areas), len(SERVICES), 24)
            ctot += counts.sum(axis=(0,2))
            atot += counts.sum(axis=(1,2))
            htot += counts.sum(axis=(0,1))
        cshare = ctot / ctot.sum()
        ashare = atot / atot.sum()
        hshare = htot / htot.sum()
        metrics.append({
            "replication": r + 1,
            "annual_total": int(n_days.sum()),
            "annual_relative_error": float(abs(n_days.sum() - TARGET_ANNUAL_MEAN) / TARGET_ANNUAL_MEAN),
            "class_share_mae": float(np.mean(np.abs(cshare - target_class))),
            "area_share_mae": float(np.mean(np.abs(ashare - target_area))),
            "hour_share_mae": float(np.mean(np.abs(hshare - target_hour))),
            "area_rank_spearman": spearman_correlation(atot, target_area),
        })
    annual_df = pd.DataFrame(metrics)

    summary = {
        "rep_daily": rep_daily,
        "rep_annual": rep_annual,
        "median_daily_mean_relative_error": float(np.median(mean_rel)),
        "median_daily_variance_relative_error": float(np.median(var_rel)),
        "p95_daily_mean_relative_error": float(np.quantile(mean_rel, 0.95)),
        "p95_daily_variance_relative_error": float(np.quantile(var_rel, 0.95)),
        "median_annual_relative_error": float(annual_df["annual_relative_error"].median()),
        "median_class_share_mae": float(annual_df["class_share_mae"].median()),
        "median_area_share_mae": float(annual_df["area_share_mae"].median()),
        "median_hour_share_mae": float(annual_df["hour_share_mae"].median()),
        "median_area_rank_spearman": float(annual_df["area_rank_spearman"].median()),
    }
    return summary, daily_detail, annual_df


def sensitivity_analysis(areas: pd.DataFrame) -> dict:
    scores = score_matrix(areas)
    out: dict = {}

    # Power-mean sensitivity: ranking and dispersion of D.
    p_rows = []
    baseline_d = power_mean(scores, POWER_P)
    baseline_rank = pd.Series(baseline_d).rank(method="average").to_numpy()
    for p in [1.0, 1.5, 2.0, 4.0, np.inf]:
        d = power_mean(scores, p)
        rho = spearman_correlation(d, baseline_d)
        p_rows.append({
            "p": "inf" if np.isinf(p) else p,
            "mean_D": float(d.mean()),
            "std_D": float(d.std(ddof=0)),
            "min_D": float(d.min()),
            "max_D": float(d.max()),
            "spearman_vs_p2": float(rho),
        })
    out["power_mean"] = p_rows

    # Activity contrast sensitivity: exact achieved ratios by construction.
    contrast_rows = []
    for h in [2, 3, 5, 8, 10]:
        _, _, a, gamma = activity_multiplier_from_scores(scores, POWER_P, float(h))
        contrast_rows.append({
            "target_HA": h,
            "gamma": float(gamma),
            "achieved_HA": float(a.max()/a.min()),
            "activity_cv": float(a.std(ddof=0)/a.mean()),
        })
    out["activity_contrast"] = contrast_rows

    # Service entropy sensitivity; theta is derived, not guessed.
    entropy_rows = []
    for target in [1.00, 0.95, 0.80, 0.65, 0.50]:
        theta = theta_for_target_entropy(scores, target)
        pi = softmax_scores(scores, theta)
        ent = normalized_entropy(pi)
        margin = np.sort(pi, axis=1)[:, -1] - np.sort(pi, axis=1)[:, -2]
        entropy_rows.append({
            "target_mean_entropy": target,
            "theta": float(theta),
            "achieved_mean_entropy": float(ent.mean()),
            "mean_top1_margin": float(margin.mean()),
            "mean_max_class_probability": float(pi.max(axis=1).mean()),
        })
    out["service_entropy"] = entropy_rows

    # Daily random-effect sensitivity. Report k derived from CV and theoretical
    # variance inflation at the nominal daily mean.
    cv_rows = []
    for cv in [0.10, 0.15, 0.20, 0.30, 0.40]:
        k = 1.0 / cv**2
        var = TARGET_DAILY_MEAN + TARGET_DAILY_MEAN**2 / k
        cv_rows.append({
            "daily_cv": cv,
            "k": float(k),
            "nominal_daily_variance": float(var),
            "nominal_daily_sd": float(math.sqrt(var)),
        })
    out["daily_cv"] = cv_rows

    # Environmental scenario sensitivity.
    env_scenarios = {
        "agricultural": np.array([0.60,0.25,0.15]),
        "balanced": np.array([0.40,0.35,0.25]),
        "ecological_water": np.array([0.25,0.40,0.35]),
    }
    env_rows = []
    for name, weights in env_scenarios.items():
        alt = compute_scores(areas.drop(columns=[c for c in list(SCORE_COLS.values())+["environment_score"] if c in areas.columns]), weights)
        mon = alt["monitoring_demand_score"].to_numpy()
        env_rows.append({
            "scenario": name,
            "w_crop": float(weights[0]),
            "w_forest": float(weights[1]),
            "w_water": float(weights[2]),
            "monitoring_mean": float(mon.mean()),
            "monitoring_std": float(mon.std(ddof=0)),
            "spearman_vs_balanced": spearman_correlation(
                mon, areas["monitoring_demand_score"].to_numpy()
            ),
        })
    out["environment"] = env_rows

    # Demand-weight robustness: random multiplicative perturbations of each
    # service weight vector, renormalized. Report ranking and top-service stability.
    rng = np.random.default_rng(20260817)
    baseline_top = np.argmax(scores, axis=1)
    base_weight_vectors = {
        "Logistics": (np.array([0.50,0.30,0.20]), ["B","P","T"]),
        "Emergency": (np.array([0.55,0.35,0.10]), ["R","poorH","P"]),
        "Public Safety": (np.array([0.50,0.30,0.20]), ["T","P","R"]),
        "Inspection": (np.array([0.70,0.20,0.10]), ["I","B","T"]),
        "Monitoring": (np.array([0.70,0.20,0.10]), ["E","R","I"]),
        "Tourism": (np.array([0.75,0.15,0.10]), ["V","B","T"]),
    }
    arrays = {
        "P": areas["population_norm"].to_numpy(),
        "B": areas["business_density"].to_numpy(),
        "V": areas["tourism_score"].to_numpy(),
        "T": areas["traffic_score"].to_numpy(),
        "R": areas["risk_score"].to_numpy(),
        "I": areas["infrastructure_density"].to_numpy(),
        "E": areas["environment_score"].to_numpy(),
        "poorH": 1.0 - areas["hospital_access"].to_numpy(),
    }
    weight_rows = []
    for delta in [0.10, 0.20]:
        rhos = []
        top_stabilities = []
        for _ in range(300):
            alt_scores = []
            for service in SERVICES:
                w0, names = base_weight_vectors[service]
                mult = rng.uniform(1-delta, 1+delta, size=len(w0))
                w = w0 * mult
                w /= w.sum()
                alt_scores.append(sum(w[j]*arrays[names[j]] for j in range(len(w))))
            alt_scores = np.column_stack(alt_scores)
            d_alt = power_mean(alt_scores, POWER_P)
            rhos.append(spearman_correlation(d_alt, baseline_d))
            top_stabilities.append(float(np.mean(np.argmax(alt_scores, axis=1) == baseline_top)))
        weight_rows.append({
            "perturbation": delta,
            "replications": 300,
            "median_activity_rank_spearman": float(np.median(rhos)),
            "p05_activity_rank_spearman": float(np.quantile(rhos, 0.05)),
            "median_top_service_stability": float(np.median(top_stabilities)),
            "p05_top_service_stability": float(np.quantile(top_stabilities, 0.05)),
        })
    out["demand_weights"] = weight_rows
    return out


def save_aggregate_tables(req: pd.DataFrame, daily: pd.DataFrame, areas: pd.DataFrame, pi: np.ndarray, lam: np.ndarray, dates: pd.DatetimeIndex):
    daily.to_csv(DATA_DIR / "daily_counts.csv", index=False)
    req.groupby("service_class").size().rename("request_count").reindex(SERVICES, fill_value=0).to_csv(DATA_DIR / "class_counts.csv")
    req.groupby("area_id").size().rename("request_count").reindex(areas["area_id"], fill_value=0).to_csv(DATA_DIR / "area_counts.csv")
    req.groupby("hour").size().rename("request_count").reindex(range(24), fill_value=0).to_csv(DATA_DIR / "hourly_counts.csv")
    req.groupby("month").size().rename("request_count").reindex(range(1,13), fill_value=0).to_csv(DATA_DIR / "monthly_counts.csv")

    target_class = lam.sum(axis=(0,1,3)); target_class /= target_class.sum()
    realized = req["service_class"].value_counts().reindex(SERVICES, fill_value=0).to_numpy(dtype=float)
    realized /= realized.sum()
    pd.DataFrame({
        "service": SERVICES,
        "target_share": target_class,
        "realized_share": realized,
        "absolute_error": np.abs(realized-target_class),
    }).to_csv(DATA_DIR / "class_share_comparison.csv", index=False)

    # Area-class expected vs realized share table.
    cross = pd.crosstab(req["area_id"], req["service_class"]).reindex(index=areas["area_id"], columns=SERVICES, fill_value=0)
    target_area_class = lam.sum(axis=(0, 3))
    target_area_class /= target_area_class.sum(axis=1, keepdims=True)
    rows = []
    for ai, area_id in enumerate(areas["area_id"]):
        total = cross.loc[area_id].sum()
        for gi, service in enumerate(SERVICES):
            realized_share = float(cross.loc[area_id, service]/total) if total > 0 else 0.0
            rows.append({
                "area_id": area_id,
                "service": service,
                "baseline_static_pi": float(pi[ai,gi]),
                "target_share": float(target_area_class[ai,gi]),
                "realized_share": realized_share,
                "absolute_error": abs(realized_share-float(target_area_class[ai,gi])),
            })
    pd.DataFrame(rows).to_csv(DATA_DIR / "area_class_share_comparison.csv", index=False)


def make_spatial_grid_figures(areas: pd.DataFrame, directory: Path = FIG_DIR) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch, Rectangle

    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7})

    # 1. Polygon grid map of spatial activity potential.
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    norm = Normalize(
        vmin=float(areas["lae_activity_potential"].min()),
        vmax=float(areas["lae_activity_potential"].max()),
    )
    cmap = plt.get_cmap("viridis")
    top_ids = set(areas.nlargest(5, "activity_multiplier")["area_id"])
    for row in areas.itertuples():
        ax.add_patch(Rectangle(
            (row.x_min_km, row.y_min_km),
            row.cell_side_km,
            row.cell_side_km,
            facecolor=cmap(norm(row.lae_activity_potential)),
            edgecolor="white",
            linewidth=0.7,
        ))
        ax.text(
            row.centroid_x_km,
            row.centroid_y_km,
            row.area_id,
            ha="center",
            va="center",
            fontsize=5.0,
            fontweight="bold" if row.area_id in top_ids else "normal",
            color="white" if norm(row.lae_activity_potential) < 0.55 else "black",
        )
    half_width = GRID_COLS * CELL_SIDE_KM / 2.0
    half_height = GRID_ROWS * CELL_SIDE_KM / 2.0
    ax.set_xlim(-half_width, half_width)
    ax.set_ylim(-half_height, half_height)
    ax.set_aspect("equal")
    ax.set_xlabel("Local east-west distance (km)")
    ax.set_ylabel("Local north-south distance (km)")
    ax.set_title("Spatial LAE Activity on the Contiguous 8 x 8 City Grid")
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.82)
    colorbar.set_label("LAE activity potential $D_i$")
    fig.tight_layout()
    fig.savefig(directory / "fig_spatial_activity.pdf")
    fig.savefig(directory / "fig_spatial_activity.png", dpi=220)
    plt.close(fig)

    # 1b. Categorical archetype allocation over the same spatial polygons.
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    archetype_cmap = plt.get_cmap("tab10")
    archetype_colors = {
        archetype: archetype_cmap(index) for index, archetype in enumerate(ARCHETYPES)
    }
    for row in areas.itertuples():
        ax.add_patch(Rectangle(
            (row.x_min_km, row.y_min_km),
            row.cell_side_km,
            row.cell_side_km,
            facecolor=archetype_colors[row.area_type],
            edgecolor="white",
            linewidth=0.8,
        ))
        ax.text(
            row.centroid_x_km,
            row.centroid_y_km,
            row.area_id,
            ha="center",
            va="center",
            fontsize=5.0,
            color="white",
        )
    ax.set_xlim(-half_width, half_width)
    ax.set_ylim(-half_height, half_height)
    ax.set_aspect("equal")
    ax.set_xlabel("Local east-west distance (km)")
    ax.set_ylabel("Local north-south distance (km)")
    ax.set_title("Evenly Interleaved Urban Archetypes on 64 Grid Cells")
    ax.legend(
        handles=[Patch(facecolor=archetype_colors[name], label=name) for name in ARCHETYPES],
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
    )
    fig.tight_layout()
    fig.savefig(directory / "fig_spatial_grid_archetypes.pdf")
    fig.savefig(directory / "fig_spatial_grid_archetypes.png", dpi=220)
    plt.close(fig)


def make_figures(areas: pd.DataFrame, req: pd.DataFrame, daily: pd.DataFrame, temporal: dict, pi: np.ndarray, lam: np.ndarray, sensitivity: dict, mc_daily: pd.DataFrame):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7})
    make_spatial_grid_figures(areas)

    # 2. Mean six scores by archetype.
    score_cols = list(SCORE_COLS.values())
    hm = areas.groupby("area_type")[score_cols].mean().reindex(ARCHETYPES)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    im = ax.imshow(hm.to_numpy(), aspect="auto")
    ax.set_xticks(range(len(SERVICES)), SERVICES, rotation=25, ha="right")
    ax.set_yticks(range(len(hm.index)), hm.index)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            ax.text(j, i, f"{hm.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Mean Class-Specific Demand Score by Urban Archetype")
    fig.colorbar(im, ax=ax, label="Mean demand score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_score_archetype_heatmap.pdf")
    fig.savefig(FIG_DIR / "fig_score_archetype_heatmap.png", dpi=220)
    plt.close(fig)

    # 3. Pairwise score correlation heatmap.
    corr = areas[score_cols].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(5.8, 4.7))
    im = ax.imshow(corr, vmin=-1, vmax=1)
    ax.set_xticks(range(len(SERVICES)), SERVICES, rotation=30, ha="right")
    ax.set_yticks(range(len(SERVICES)), SERVICES)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Pairwise Correlation of Six Demand Scores")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_score_correlation.pdf")
    fig.savefig(FIG_DIR / "fig_score_correlation.png", dpi=220)
    plt.close(fig)

    # 4. Area activity vs entropy.
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.scatter(areas["activity_multiplier"], areas["service_entropy"], s=30)
    ax.axhline(TARGET_MEAN_ENTROPY, linestyle="--", linewidth=1.0, label="Target mean entropy")
    ax.set_xlabel("Activity multiplier $A_i$")
    ax.set_ylabel("Normalized service entropy")
    ax.set_title("Separation of Total Area Activity and Service Specialization")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_activity_entropy.pdf")
    fig.savefig(FIG_DIR / "fig_activity_entropy.png", dpi=220)
    plt.close(fig)

    # 5. Hourly profiles.
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for service in SERVICES:
        ax.plot(range(24), temporal["hourly"][service], marker="o", markersize=2.0, linewidth=1.0, label=service)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Normalized hourly factor")
    ax.set_xticks(range(0,24,2))
    ax.set_xlim(0,23)
    ax.set_title("Class-Specific Intraday Demand Profiles")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_hourly_profiles.pdf")
    fig.savefig(FIG_DIR / "fig_hourly_profiles.png", dpi=220)
    plt.close(fig)

    # 6. Daily realized vs expected counts.
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.plot(pd.to_datetime(daily["date"]), daily["realized_count"], linewidth=0.8, label="Realized")
    ax.plot(pd.to_datetime(daily["date"]), daily["expected_count"], linewidth=1.1, label="Expected baseline")
    ax.set_ylabel("Requests/day")
    ax.set_title("365-Day LAE Demand: Expected Baseline and Realized Counts")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_daily_counts.pdf")
    fig.savefig(FIG_DIR / "fig_daily_counts.png", dpi=220)
    plt.close(fig)

    # 7. Target vs realized class shares.
    target = np.zeros(6)
    realized = np.zeros(6)
    for i, s in enumerate(SERVICES):
        # The paper requires the post-interaction deterministic class share.
        target[i] = lam[:, :, i, :].sum()
        realized[i] = (req["service_class"] == s).sum()
    target /= target.sum(); realized /= realized.sum()
    x = np.arange(6); width=0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(x-width/2, target, width, label="Target")
    ax.bar(x+width/2, realized, width, label="Realized")
    ax.set_xticks(x, SERVICES, rotation=25, ha="right")
    ax.set_ylabel("Annual share")
    ax.set_title("Target and Realized Annual Service Composition")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_class_shares.pdf")
    fig.savefig(FIG_DIR / "fig_class_shares.png", dpi=220)
    plt.close(fig)

    # 8. Monte Carlo mean and variance verification.
    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    ax.scatter(mc_daily["theoretical_mean"], mc_daily["empirical_mean"], s=10, alpha=0.7)
    lo = min(mc_daily["theoretical_mean"].min(), mc_daily["empirical_mean"].min())
    hi = max(mc_daily["theoretical_mean"].max(), mc_daily["empirical_mean"].max())
    ax.plot([lo,hi],[lo,hi], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Theoretical daily mean")
    ax.set_ylabel("Monte Carlo mean")
    ax.set_title("Monte Carlo Verification of Daily Mean")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mc_mean.pdf")
    fig.savefig(FIG_DIR / "fig_mc_mean.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    ax.scatter(mc_daily["theoretical_variance"], mc_daily["empirical_variance"], s=10, alpha=0.7)
    lo = min(mc_daily["theoretical_variance"].min(), mc_daily["empirical_variance"].min())
    hi = max(mc_daily["theoretical_variance"].max(), mc_daily["empirical_variance"].max())
    ax.plot([lo,hi],[lo,hi], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Theoretical daily variance")
    ax.set_ylabel("Monte Carlo variance")
    ax.set_title("Monte Carlo Verification of Daily Variance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mc_variance.pdf")
    fig.savefig(FIG_DIR / "fig_mc_variance.png", dpi=220)
    plt.close(fig)

    # 9. Sensitivity panels as separate figures.
    sens = pd.DataFrame(sensitivity["activity_contrast"])
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ax.plot(sens["target_HA"], sens["activity_cv"], marker="o")
    ax.set_xlabel("Target activity contrast $H_A$")
    ax.set_ylabel("CV of area activity multipliers")
    ax.set_title("Spatial Heterogeneity Controlled by Interpretable Contrast")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_sensitivity_activity.pdf")
    fig.savefig(FIG_DIR / "fig_sensitivity_activity.png", dpi=220)
    plt.close(fig)

    sens = pd.DataFrame(sensitivity["service_entropy"])
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ax.plot(sens["target_mean_entropy"], sens["mean_max_class_probability"], marker="o")
    ax.set_xlabel("Target mean normalized entropy")
    ax.set_ylabel("Mean largest service probability")
    ax.set_title("Service Specialization Controlled by Entropy")
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_sensitivity_entropy.pdf")
    fig.savefig(FIG_DIR / "fig_sensitivity_entropy.png", dpi=220)
    plt.close(fig)

    sens = pd.DataFrame(sensitivity["daily_cv"])
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ax.plot(100*sens["daily_cv"], sens["nominal_daily_sd"], marker="o")
    ax.set_xlabel("Latent daily CV (%)")
    ax.set_ylabel("Nominal daily count SD")
    ax.set_title("Daily Overdispersion Sensitivity")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_sensitivity_daily_cv.pdf")
    fig.savefig(FIG_DIR / "fig_sensitivity_daily_cv.png", dpi=220)
    plt.close(fig)


def main() -> None:
    from update_parameter_registry import assert_registry_current

    assert_registry_current()
    rng = np.random.default_rng(SEED)
    mc_rng = np.random.default_rng(MC_SEED)
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")

    areas = generate_areas(rng)
    areas = compute_scores(areas)
    areas, pi, model_meta = add_activity_and_service_mix(areas)
    (
        lam,
        daily_lambda,
        tau,
        temporal,
        kappa,
        interaction,
        contribution_shares,
    ) = build_intensity(areas, pi, dates)
    for gi, (service, key) in enumerate(zip(SERVICES, SERVICE_KEYS)):
        for ki, (driver, _) in enumerate(SERVICE_DRIVER_SPECS[service]):
            driver_key = "hospital_inaccessibility" if driver == "1-H" else driver.lower()
            areas[f"u_{key}_{driver_key}"] = contribution_shares[:, gi, ki]
    requests, daily = generate_requests(areas, dates, lam, daily_lambda, rng)

    validation = validation_metrics(requests, daily, areas, lam, pi, dates)
    validation["spatiotemporal_interaction"] = {
        "bg": interaction["bg"],
        "driver_shares": interaction["driver_shares"],
        **interaction["configured"],
        "no_interaction_max_abs_error": interaction["strength_sensitivity"][0][
            "max_abs_no_interaction_error"
        ],
    }
    mc_summary, mc_daily, mc_annual = monte_carlo_validation(lam, daily_lambda, areas, mc_rng)
    sensitivity = sensitivity_analysis(areas)
    sensitivity["spatiotemporal_interaction"] = interaction["strength_sensitivity"]

    # Save core files.
    areas.to_csv(DATA_DIR / "synthetic_urban_areas_lae_revised.csv", index=False)
    spatial_grid_audit = save_spatial_grid_outputs(areas)
    requests.to_csv(DATA_DIR / "lae_service_requests_365d_revised.csv", index=False)
    daily.to_csv(DATA_DIR / "daily_counts.csv", index=False)
    mc_daily.to_csv(DATA_DIR / "monte_carlo_daily_moments.csv", index=False)
    mc_annual.to_csv(DATA_DIR / "monte_carlo_annual_metrics.csv", index=False)
    save_aggregate_tables(requests, daily, areas, pi, lam, dates)

    parameters = {
        "seed": SEED,
        "mc_seed": MC_SEED,
        "n_areas": N_AREAS,
        "spatial_grid": {
            "rows": GRID_ROWS,
            "columns": GRID_COLS,
            "cell_area_km2": CELL_AREA_KM2,
            "cell_side_km": CELL_SIDE_KM,
            "total_city_area_km2": TOTAL_CITY_AREA_KM2,
            "adjacency_mode": SPATIAL_ADJACENCY_MODE,
            "coordinate_anchor": {"latitude": CITY_LAT, "longitude": CITY_LON},
            "archetype_layout": [list(row) for row in GRID_ARCHETYPE_LAYOUT],
            "topology_audit": spatial_grid_audit,
        },
        "archetypes": ARCHETYPES,
        "n_days": N_DAYS,
        "target_daily_mean": TARGET_DAILY_MEAN,
        "target_annual_mean": TARGET_ANNUAL_MEAN,
        "power_p": POWER_P,
        "activity_contrast_target": ACTIVITY_CONTRAST_TARGET,
        "target_mean_entropy": TARGET_MEAN_ENTROPY,
        "daily_cv": DAILY_CV,
        "k_daily": K_DAILY,
        "default_daily_effect_mode": "common_gamma",
        "m_st_by_service": {s: float(M_ST_BY_SERVICE[s]) for s in SERVICES},
        "delta_st_by_service": {
            s: float(math.log(M_ST_BY_SERVICE[s])) for s in SERVICES
        },
        "driver_share_epsilon": DRIVER_SHARE_EPS,
        "feature_dynamic_b_matrix_file": B_MATRIX_PATH.name,
        "environment_weights": ENV_WEIGHTS.tolist(),
        "kappa": kappa,
        **model_meta,
    }
    (DATA_DIR / "model_parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    (DATA_DIR / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (DATA_DIR / "monte_carlo_summary.json").write_text(json.dumps(mc_summary, indent=2), encoding="utf-8")
    (DATA_DIR / "sensitivity_summary.json").write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")
    (DATA_DIR / "interaction_summary.json").write_text(json.dumps(interaction, indent=2), encoding="utf-8")

    make_figures(areas, requests, daily, temporal, pi, lam, sensitivity, mc_daily)

    summary = {
        "parameters": parameters,
        "validation": validation,
        "monte_carlo": mc_summary,
        "interaction": interaction["configured"],
    }
    (ROOT / "RUN_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Revised LAE generator completed.")
    print(f"theta (from theta_for_target_entropy): {model_meta['theta']:.12f}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

'''
# Frozen stochastic utilities: executable only in this private namespace.
_STOCHASTIC_SOURCE = r'''
#!/usr/bin/env python3
"""LAE v5 modular experiment and ablation runner.

This file intentionally does not modify code.py. It imports the established
baseline, feature matrix, and service-driver semantics, then adds:

* sparse stochastic Activity perturbations on three of eight features;
* persistent Gamma-marginal citywide U with optional Markov volatility;
* area-specific Gamma-marginal V paths pooled by archetype;
* paired deterministic and realized ablations;
* tables, figures, manifest, and a Vietnamese analysis report.

All new values are scenario assumptions documented in V5_PARAMETER_REGISTRY.md.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import gamma as gamma_dist


ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_PATH = Path(__file__).resolve().with_name("code.py")
PARAMETER_REGISTRY_PATH = ROOT / "V5_PARAMETER_REGISTRY.md"
B_MATRIX_PATH = Path(__file__).resolve().with_name(
    "LAE_B_matrix_8_features_v1_raw.json"
)
OUTPUT_ROOT = ROOT / "output" / "v5_ablation_seed_20260818"
TABLE_DIR = OUTPUT_ROOT / "tables"
FIGURE_DIR = OUTPUT_ROOT / "figures"
REPRESENTATIVE_DIR = OUTPUT_ROOT / "representative"

V5_SCHEMA_VERSION = "5.0"
BASELINE_SEED = 20260815
ABLATION_ROOT_SEED = 20260818
ANNUAL_REPLICATIONS = 200
REPRESENTATIVE_REPLICATION = 1

ACTIVITY_P01 = 0.08
ACTIVITY_P10 = 0.40
ACTIVITY_FEATURE_COUNT = 3
ACTIVITY_AMPLITUDE_MEAN = 0.0
ACTIVITY_AMPLITUDE_SD = 0.35
ACTIVITY_FEATURE_DRAW_SCOPE = "active_run"
ACTIVITY_AMPLITUDE_DRAW_SCOPE = "day"
MAX_ABS_ETA_HARD = 4.0

U_VOL_P_LH = 0.08
U_VOL_P_HL = 0.32
CV_U_LOW = 0.04
CV_U_HIGH = 0.12
K_U_LOW = 1.0 / CV_U_LOW**2
K_U_HIGH = 1.0 / CV_U_HIGH**2
RHO_U = 0.65
PI_U_HIGH = U_VOL_P_LH / (U_VOL_P_LH + U_VOL_P_HL)
CV_U_FIXED = math.sqrt(
    (1.0 - PI_U_HIGH) * CV_U_LOW**2 + PI_U_HIGH * CV_U_HIGH**2
)
K_U_FIXED = 1.0 / CV_U_FIXED**2

RHO_V = 0.55
CV_V_BY_ARCHETYPE = OrderedDict(
    [
        ("Residential", 0.10),
        ("Commercial", 0.12),
        ("Industrial", 0.15),
        ("Tourism", 0.18),
        ("Environmental", 0.16),
        ("High Risk", 0.20),
    ]
)
K_V_BY_ARCHETYPE = {
    archetype: 1.0 / cv**2 for archetype, cv in CV_V_BY_ARCHETYPE.items()
}

COMPOSITION_TOL = 1e-12
CONSERVATION_TOL = 1e-10
V_NORMALIZATION_TOL = 1e-10
PROBABILITY_EPS = 1e-12

CONDITIONS: OrderedDict[str, dict[str, str]] = OrderedDict(
    [
        ("C0_baseline", {"systematic": "C0", "u": "none", "v": "none"}),
        ("C1_B_only", {"systematic": "C1", "u": "none", "v": "none"}),
        ("C2_activity_only", {"systematic": "C2", "u": "none", "v": "none"}),
        ("C3_B_activity", {"systematic": "C3", "u": "none", "v": "none"}),
        (
            "V0_persistent_no_U",
            {"systematic": "C3", "u": "none", "v": "persistent"},
        ),
        ("U1_iid_fixed", {"systematic": "C3", "u": "iid_fixed", "v": "none"}),
        (
            "U2_persistent_fixed",
            {"systematic": "C3", "u": "persistent_fixed", "v": "none"},
        ),
        (
            "U3_persistent_switching",
            {"systematic": "C3", "u": "persistent_switching", "v": "none"},
        ),
        (
            "V1_area_iid",
            {"systematic": "C3", "u": "persistent_switching", "v": "iid"},
        ),
        (
            "V2_full_persistent",
            {
                "systematic": "C3",
                "u": "persistent_switching",
                "v": "persistent",
            },
        ),
    ]
)

CONDITION_LABELS = {
    "C0_baseline": "C0 Baseline",
    "C1_B_only": "C1 B only",
    "C2_activity_only": "C2 Activity only",
    "C3_B_activity": "C3 B + Activity",
    "V0_persistent_no_U": "V0 Persistent V, no U",
    "U1_iid_fixed": "U1 IID U",
    "U2_persistent_fixed": "U2 Persistent U",
    "U3_persistent_switching": "U3 Markov-volatility U",
    "V1_area_iid": "V1 IID area V",
    "V2_full_persistent": "V2 Full persistent",
}

SERVICE_COLORS = ["#b2182b", "#2166ac", "#ef8a62", "#1b7837", "#762a83", "#008b8b"]


def load_base_model():
    spec = importlib.util.spec_from_file_location("lae_v5_base", BASE_MODEL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BASE_MODEL_PATH}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def ensure_pre_run_registry() -> None:
    if not PARAMETER_REGISTRY_PATH.exists():
        raise RuntimeError(
            "V5_PARAMETER_REGISTRY.md must exist before the first v5 experiment run."
        )
    text = PARAMETER_REGISTRY_PATH.read_text(encoding="utf-8")
    required = [
        "ABLATION_ROOT_SEED",
        "ACTIVITY_FEATURE_COUNT",
        "ACTIVITY_AMPLITUDE_SD",
        "K_U_FIXED",
        "RHO_U",
        "RHO_V",
        "ANNUAL_REPLICATIONS",
    ]
    missing = [name for name in required if name not in text]
    if missing:
        raise RuntimeError(f"Pre-run registry is incomplete: {missing}.")


def binary_markov_path(
    n_days: int,
    p01: float,
    p10: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not (0.0 < p01 < 1.0 and 0.0 < p10 < 1.0):
        raise ValueError("Markov transition probabilities must lie in (0,1).")
    stationary_one = p01 / (p01 + p10)
    state = np.zeros(n_days, dtype=np.int8)
    state[0] = int(rng.random() < stationary_one)
    uniforms = rng.random(n_days - 1)
    for d in range(1, n_days):
        if state[d - 1] == 0:
            state[d] = int(uniforms[d - 1] < p01)
        else:
            state[d] = int(not (uniforms[d - 1] < p10))
    return state


def run_lengths(state: np.ndarray, value: int = 1) -> list[int]:
    lengths: list[int] = []
    current = 0
    for item in np.asarray(state):
        if int(item) == value:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def ar1_from_innovations(innovations: np.ndarray, rho: float) -> np.ndarray:
    eps = np.asarray(innovations, dtype=float)
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must lie in [0,1).")
    z = np.empty_like(eps)
    z[..., 0] = eps[..., 0]
    scale = math.sqrt(1.0 - rho**2)
    for d in range(1, eps.shape[-1]):
        z[..., d] = rho * z[..., d - 1] + scale * eps[..., d]
    return z


def gamma_quantile_from_z(z: np.ndarray, shape: np.ndarray | float) -> np.ndarray:
    probabilities = np.clip(ndtr(np.asarray(z, dtype=float)), PROBABILITY_EPS, 1.0 - PROBABILITY_EPS)
    shape_array = np.asarray(shape, dtype=float)
    if np.any(shape_array <= 0.0):
        raise ValueError("Gamma shape must be positive.")
    return gamma_dist.ppf(probabilities, a=shape_array, scale=1.0 / shape_array)


def feature_temporal_response(
    normalized_feature_matrix: np.ndarray,
    dates: pd.DatetimeIndex,
) -> np.ndarray:
    matrix = np.asarray(normalized_feature_matrix, dtype=float)
    dow = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy() - 1
    hour = matrix[:, :24]
    weekday = matrix[:, 24:31][:, dow]
    monthly = matrix[:, 31:43][:, month]
    response = (
        hour[None, :, :]
        + np.transpose(weekday, (1, 0))[:, :, None]
        + np.transpose(monthly, (1, 0))[:, :, None]
    )
    if response.shape != (len(dates), matrix.shape[0], 24):
        raise RuntimeError("Unexpected global feature response shape.")
    if np.max(np.abs(response)) > 1.0 + 1e-8:
        raise RuntimeError("Regular normalized feature response escaped [-1,1].")
    return response


def generate_activity(
    n_days: int,
    n_features: int,
    state_rng: np.random.Generator,
    selection_rng: np.random.Generator,
    amplitude_rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    state = binary_markov_path(n_days, ACTIVITY_P01, ACTIVITY_P10, state_rng)
    selected = np.zeros((n_days, n_features), dtype=bool)
    amplitude = np.zeros((n_days, n_features), dtype=float)
    selected_ids = np.full((n_days, ACTIVITY_FEATURE_COUNT), -1, dtype=np.int16)
    episode_id = np.full(n_days, -1, dtype=np.int16)
    ids = np.full(ACTIVITY_FEATURE_COUNT, -1, dtype=np.int16)
    current_episode = -1
    for d in range(n_days):
        if state[d] == 0:
            continue
        if d == 0 or state[d - 1] == 0:
            current_episode += 1
            ids = np.sort(
                selection_rng.choice(
                    n_features, size=ACTIVITY_FEATURE_COUNT, replace=False
                )
            )
        episode_id[d] = current_episode
        selected[d, ids] = True
        selected_ids[d] = ids
        amplitude[d, ids] = amplitude_rng.normal(
            ACTIVITY_AMPLITUDE_MEAN,
            ACTIVITY_AMPLITUDE_SD,
            size=ACTIVITY_FEATURE_COUNT,
        )
    delta = selected * amplitude
    return {
        "state": state,
        "selected": selected,
        "selected_ids": selected_ids,
        "episode_id": episode_id,
        "amplitude": amplitude,
        "delta": delta,
    }


def generate_u_paths(
    n_days: int,
    state_rng: np.random.Generator,
    innovation_rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    volatility_state = binary_markov_path(
        n_days, U_VOL_P_LH, U_VOL_P_HL, state_rng
    )
    innovations = innovation_rng.normal(size=n_days)
    z_iid = innovations.copy()
    z_persistent = ar1_from_innovations(innovations, RHO_U)
    state_shape = np.where(volatility_state == 1, K_U_HIGH, K_U_LOW)
    return {
        "state": volatility_state,
        "innovations": innovations,
        "iid_fixed": gamma_quantile_from_z(z_iid, K_U_FIXED),
        "persistent_fixed": gamma_quantile_from_z(z_persistent, K_U_FIXED),
        "persistent_switching": gamma_quantile_from_z(
            z_persistent, state_shape
        ),
        "none": np.ones(n_days, dtype=float),
    }


def generate_v_paths(
    areas: pd.DataFrame,
    n_days: int,
    baseline_area_weights: np.ndarray,
    innovation_rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    n_areas = len(areas)
    innovations = innovation_rng.normal(size=(n_areas, n_days))
    z_iid = innovations
    z_persistent = ar1_from_innovations(innovations, RHO_V)
    shapes = np.asarray(
        [K_V_BY_ARCHETYPE[value] for value in areas["area_type"]], dtype=float
    )
    raw_iid = gamma_quantile_from_z(z_iid, shapes[:, None]).T
    raw_persistent = gamma_quantile_from_z(z_persistent, shapes[:, None]).T

    def normalize(raw: np.ndarray) -> np.ndarray:
        denominator = np.sum(baseline_area_weights * raw, axis=1)
        out = raw / denominator[:, None]
        error = np.max(
            np.abs(np.sum(baseline_area_weights * out, axis=1) - 1.0)
        )
        if error > V_NORMALIZATION_TOL:
            raise RuntimeError(f"V normalization failed: {error}.")
        return out

    return {
        "raw_iid": raw_iid,
        "raw_persistent": raw_persistent,
        "iid": normalize(raw_iid),
        "persistent": normalize(raw_persistent),
        "none": np.ones((n_days, n_areas), dtype=float),
    }


def build_systematic_intensity(
    baseline_lam: np.ndarray,
    baseline_total: np.ndarray,
    contribution_shares: np.ndarray,
    regular_feature_response: np.ndarray,
    activity_delta: np.ndarray,
    service_feature_indices: np.ndarray,
    delta_st: np.ndarray,
    regular_on: bool,
    activity_on: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_response = np.zeros_like(regular_feature_response)
    if regular_on:
        feature_response += regular_feature_response
    if activity_on:
        feature_response += activity_delta[:, :, None]
    service_response = feature_response[:, service_feature_indices, :]
    shape = np.einsum(
        "agk,dgkh->dagh", contribution_shares, service_response, optimize=True
    )
    eta = shape * delta_st[None, None, :, None]
    max_abs_eta = float(np.max(np.abs(eta)))
    if max_abs_eta > MAX_ABS_ETA_HARD:
        raise RuntimeError(
            f"Activity/regular eta exceeded hard guardrail: {max_abs_eta:.6f}."
        )
    tilted = baseline_lam * np.exp(eta)
    chi = tilted / tilted.sum(axis=2, keepdims=True)
    simplex_error = float(np.max(np.abs(chi.sum(axis=2) - 1.0)))
    if simplex_error > COMPOSITION_TOL:
        raise RuntimeError(f"Composition simplex failed: {simplex_error}.")
    lam = baseline_total * chi
    conservation_error = float(
        np.max(np.abs(lam.sum(axis=2, keepdims=True) - baseline_total))
    )
    if conservation_error > CONSERVATION_TOL:
        raise RuntimeError(f"Systematic cell conservation failed: {conservation_error}.")
    return lam, chi, eta


def jsd_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    midpoint = 0.5 * (p + q)
    return 0.5 * np.sum(
        p * np.log(p / midpoint) + q * np.log(q / midpoint), axis=-1
    )


def composition_contrast_metrics(
    lam_reference: np.ndarray,
    lam_candidate: np.ndarray,
    label: str,
    replication: int,
    day_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    total = lam_reference.sum(axis=2)
    chi_reference = lam_reference / lam_reference.sum(axis=2, keepdims=True)
    chi_candidate = lam_candidate / lam_candidate.sum(axis=2, keepdims=True)
    if day_mask is not None:
        mask = np.asarray(day_mask, dtype=bool)
        chi_reference = chi_reference[mask]
        chi_candidate = chi_candidate[mask]
        total = total[mask]
    tvd_pp = 50.0 * np.sum(np.abs(chi_candidate - chi_reference), axis=2)
    jsd = jsd_rows(
        np.moveaxis(chi_reference, 2, -1),
        np.moveaxis(chi_candidate, 2, -1),
    )
    weights = total.reshape(-1)
    tvd_flat = tvd_pp.reshape(-1)
    jsd_flat = jsd.reshape(-1)
    weight_sum = float(weights.sum())
    reference_share = lam_reference.sum(axis=(0, 1, 3))
    candidate_share = lam_candidate.sum(axis=(0, 1, 3))
    reference_share /= reference_share.sum()
    candidate_share /= candidate_share.sum()
    out: dict[str, Any] = {
        "replication": replication,
        "contrast": label,
        "n_days_in_metric": int(
            lam_reference.shape[0] if day_mask is None else np.sum(day_mask)
        ),
        "uniform_mean_tvd_pp": float(np.mean(tvd_flat)),
        "demand_weighted_mean_tvd_pp": float(np.dot(tvd_flat, weights) / weight_sum),
        "uniform_mean_jsd_nats": float(np.mean(jsd_flat)),
        "demand_weighted_mean_jsd_nats": float(np.dot(jsd_flat, weights) / weight_sum),
        "p50_tvd_pp": float(np.quantile(tvd_flat, 0.50)),
        "p75_tvd_pp": float(np.quantile(tvd_flat, 0.75)),
        "p95_tvd_pp": float(np.quantile(tvd_flat, 0.95)),
        "max_tvd_pp": float(np.max(tvd_flat)),
        "max_abs_annual_service_share_shift_pp": float(
            100.0 * np.max(np.abs(candidate_share - reference_share))
        ),
    }
    for threshold in (1.0, 2.0, 5.0, 10.0):
        key = str(int(threshold))
        above = tvd_flat >= threshold
        out[f"uniform_coverage_ge_{key}pp"] = float(np.mean(above))
        out[f"demand_coverage_ge_{key}pp"] = float(
            np.sum(weights[above]) / weight_sum
        )
    return out


def sample_daily_area_service_counts(
    mu_area_service: np.ndarray,
    total_rng: np.random.Generator,
    allocation_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(mu_area_service, dtype=float)
    daily_mu = mu.sum(axis=(1, 2))
    daily_total = total_rng.poisson(daily_mu).astype(np.int64)
    counts = np.zeros(mu.shape, dtype=np.int32)
    for d, n_d in enumerate(daily_total):
        if n_d:
            probability = mu[d].reshape(-1) / daily_mu[d]
            counts[d] = allocation_rng.multinomial(
                int(n_d), probability
            ).reshape(mu.shape[1:])
    return counts, daily_total


def acf1(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or np.std(x[:-1]) == 0.0 or np.std(x[1:]) == 0.0:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def residual_correlation(
    daily_service_counts: np.ndarray,
    daily_service_mean: np.ndarray,
) -> np.ndarray:
    residual = (
        np.asarray(daily_service_counts, dtype=float) - daily_service_mean
    ) / np.sqrt(daily_service_mean)
    return np.corrcoef(residual.T)


def offdiag_mean(matrix: np.ndarray) -> float:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return float(np.mean(matrix[mask]))


def offdiag_min(matrix: np.ndarray) -> float:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return float(np.min(matrix[mask]))


def offdiag_max(matrix: np.ndarray) -> float:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return float(np.max(matrix[mask]))


def realized_composition_error(
    counts_service: np.ndarray,
    expected_service: np.ndarray,
) -> tuple[float, float]:
    n = counts_service.sum(axis=1)
    valid = n > 0
    realized = counts_service[valid] / n[valid, None]
    expected = expected_service[valid] / expected_service[valid].sum(axis=1, keepdims=True)
    tvd_pp = 50.0 * np.sum(np.abs(realized - expected), axis=1)
    jsd = jsd_rows(realized, expected)
    return float(np.mean(tvd_pp)), float(np.mean(jsd))


def summarize_numeric(
    frame: pd.DataFrame,
    group_column: str,
    numeric_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group, part in frame.groupby(group_column, sort=False):
        row: dict[str, Any] = {group_column: group, "n": len(part)}
        for column in numeric_columns:
            values = part[column].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if len(finite) == 0:
                row[f"{column}_mean"] = float("nan")
                row[f"{column}_p025"] = float("nan")
                row[f"{column}_p50"] = float("nan")
                row[f"{column}_p975"] = float("nan")
            else:
                row[f"{column}_mean"] = float(np.mean(finite))
                row[f"{column}_p025"] = float(np.quantile(finite, 0.025))
                row[f"{column}_p50"] = float(np.quantile(finite, 0.50))
                row[f"{column}_p975"] = float(np.quantile(finite, 0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_numeric_multi(
    frame: pd.DataFrame,
    group_columns: list[str],
    numeric_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group, part in frame.groupby(group_columns, sort=False):
        group_values = group if isinstance(group, tuple) else (group,)
        row: dict[str, Any] = dict(zip(group_columns, group_values))
        row["n"] = len(part)
        for column in numeric_columns:
            values = part[column].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if len(finite) == 0:
                for suffix in ("mean", "p025", "p50", "p975"):
                    row[f"{column}_{suffix}"] = float("nan")
            else:
                row[f"{column}_mean"] = float(np.mean(finite))
                row[f"{column}_p025"] = float(np.quantile(finite, 0.025))
                row[f"{column}_p50"] = float(np.quantile(finite, 0.50))
                row[f"{column}_p975"] = float(np.quantile(finite, 0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, path_stem: Path) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".png"), dpi=190, bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figures(
    base,
    composition_metrics: pd.DataFrame,
    condition_summary: pd.DataFrame,
    area_archetype_summary: pd.DataFrame,
    realized_contrasts: pd.DataFrame,
    correlation_means: dict[str, np.ndarray],
    oracle_correlation_means: dict[str, np.ndarray],
    latent_v_correlation_means: dict[str, np.ndarray],
    representative: dict[str, Any],
    feature_selection_frequency: np.ndarray,
    all_activity_amplitudes: np.ndarray,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    # 1. Deterministic composition contrasts.
    ordered_contrasts = [
        "B: C1-C0 (all days)",
        "Activity: C2-C0 (active days)",
        "Activity given B: C3-C1 (active days)",
    ]
    labels = ["Regular B", "Activity only", "Activity given B"]
    means, lows, highs = [], [], []
    for contrast in ordered_contrasts:
        values = composition_metrics.loc[
            composition_metrics["contrast"] == contrast, "uniform_mean_tvd_pp"
        ].to_numpy(dtype=float)
        means.append(float(np.mean(values)))
        lows.append(float(np.quantile(values, 0.025)))
        highs.append(float(np.quantile(values, 0.975)))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(labels))
    ax.bar(x, means, color=["#4c78a8", "#f58518", "#54a24b"], width=0.64)
    ax.errorbar(
        x,
        means,
        yerr=[
            np.maximum(0.0, np.asarray(means) - np.asarray(lows)),
            np.maximum(0.0, np.asarray(highs) - np.asarray(means)),
        ],
        fmt="none",
        ecolor="black",
        capsize=4,
        lw=1,
    )
    for xi, value in zip(x, means):
        ax.text(xi, value, f"{value:.2f} pp", ha="center", va="bottom")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean cell-level TVD (percentage points)")
    ax.set_title("Deterministic service-composition reallocation")
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, FIGURE_DIR / "01_deterministic_composition_effects")

    # 2. Activity draw audit.
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    axes[0].bar(base.FEATURE_ORDER, feature_selection_frequency, color="#4c78a8")
    axes[0].axhline(3.0 / 8.0, color="black", ls="--", lw=1, label="Target 3/8")
    axes[0].set_ylim(0.30, 0.45)
    axes[0].set_ylabel("Selection probability on active days")
    axes[0].set_title("Feature-selection balance")
    axes[0].legend(frameon=False)
    axes[1].hist(all_activity_amplitudes, bins=45, density=True, color="#f58518", alpha=0.8)
    grid = np.linspace(-1.2, 1.2, 300)
    density = np.exp(-0.5 * (grid / ACTIVITY_AMPLITUDE_SD) ** 2) / (
        ACTIVITY_AMPLITUDE_SD * math.sqrt(2.0 * math.pi)
    )
    axes[1].plot(grid, density, color="black", lw=1.2, label="N(0, 0.35²)")
    axes[1].set_xlabel("Activity amplitude (normalized-feature units)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Activity amplitude audit")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "02_activity_randomization_audit")

    # 3. Selected active day hourly composition heatmaps.
    hourly = representative["hourly_composition"]
    day_label = representative["selected_activity_date"]
    area_label = representative["selected_area_id"]
    panels = ["C0", "C1", "C3"]
    titles = ["Baseline", "Regular B", "B + Activity"]
    vmax = max(float(np.max(hourly[key])) for key in panels)
    fig = plt.figure(figsize=(13.0, 4.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045])
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    color_axis = fig.add_subplot(grid[0, 3])
    image = None
    for ax, key, title in zip(axes, panels, titles):
        image = ax.imshow(hourly[key] * 100.0, aspect="auto", vmin=0.0, vmax=vmax * 100.0, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Hour")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_yticks(np.arange(len(base.SERVICES)), base.SERVICES)
    axes[0].set_ylabel("Service")
    fig.colorbar(image, cax=color_axis, label="Expected service share (%)")
    fig.suptitle(f"Hourly composition on active day {day_label}, area {area_label}")
    save_figure(fig, FIGURE_DIR / "03_selected_activity_day_composition")

    # 4. U path and volatility state.
    n_show = min(150, len(representative["u_state"]))
    days = np.arange(1, n_show + 1)
    fig, ax = plt.subplots(figsize=(11.0, 4.1))
    state = representative["u_state"][:n_show]
    ax.fill_between(days, 0.75, 1.35, where=state == 1, color="#dddddd", step="mid", label="High-volatility state")
    for key, color in [
        ("iid_fixed", "#4c78a8"),
        ("persistent_fixed", "#f58518"),
        ("persistent_switching", "#54a24b"),
    ]:
        ax.plot(days, representative["u_paths"][key][:n_show], lw=1.2, label=key.replace("_", " "), color=color)
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_xlabel("Day index")
    ax.set_ylabel("Citywide multiplier U")
    ax.set_title("Common innovations: IID, persistent, and Markov-volatility U")
    ax.legend(ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, FIGURE_DIR / "04_u_path_ablation")

    # 5. Representative realized daily totals.
    fig, ax = plt.subplots(figsize=(11.0, 4.3))
    n_show = 180
    day = np.arange(1, n_show + 1)
    for condition, color in [
        ("C3_B_activity", "#4c78a8"),
        ("U1_iid_fixed", "#f58518"),
        ("U3_persistent_switching", "#54a24b"),
        ("V2_full_persistent", "#b279a2"),
    ]:
        ax.plot(
            day,
            representative["daily_totals"][condition][:n_show],
            lw=0.9,
            alpha=0.88,
            label=CONDITION_LABELS[condition],
            color=color,
        )
    ax.plot(day, representative["baseline_daily_mean"][:n_show], color="black", lw=1.2, label="Systematic mean")
    ax.set_xlabel("Day index")
    ax.set_ylabel("Realized requests/day")
    ax.set_title("Representative daily totals under volume ablations")
    ax.legend(ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, FIGURE_DIR / "05_representative_daily_totals")

    # 6. Mean residual-correlation matrices.
    corr_conditions = [
        "C3_B_activity",
        "V0_persistent_no_U",
        "U1_iid_fixed",
        "U2_persistent_fixed",
        "U3_persistent_switching",
        "V2_full_persistent",
    ]
    fig = plt.figure(figsize=(13.0, 8.0), constrained_layout=True)
    grid = fig.add_gridspec(
        2,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.055],
        wspace=0.10,
        hspace=0.10,
    )
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[1, 2]),
    ]
    color_axis = fig.add_subplot(grid[:, 3])
    image = None
    for ax, condition in zip(axes, corr_conditions):
        image = ax.imshow(correlation_means[condition], vmin=-0.15, vmax=0.75, cmap="RdBu_r")
        ax.set_title(CONDITION_LABELS[condition])
        ax.set_xticks(np.arange(len(base.SERVICES)), [s.replace("Public ", "P. ") for s in base.SERVICES], rotation=45, ha="right")
        ax.set_yticks(np.arange(len(base.SERVICES)), [s.replace("Public ", "P. ") for s in base.SERVICES])
    fig.colorbar(image, cax=color_axis, label="Mean Pearson-residual correlation")
    fig.suptitle("Cross-service residual correlation after removing systematic composition")
    save_figure(fig, FIGURE_DIR / "06_residual_correlation_ablation")

    # 7. Condition-level metrics with 95% empirical intervals.
    plot_metrics = [
        ("systematic_residual_corr_mean", "Mean off-diagonal residual correlation"),
        ("daily_residual_ratio_acf1", "Lag-1 ACF of daily residual ratio"),
        ("pearson_dispersion_systematic", "Pearson dispersion vs systematic mean"),
    ]
    condition_order = list(CONDITIONS)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    for ax, (metric, title) in zip(axes, plot_metrics):
        means = condition_summary.set_index("condition").loc[condition_order, f"{metric}_mean"].to_numpy()
        lows = condition_summary.set_index("condition").loc[condition_order, f"{metric}_p025"].to_numpy()
        highs = condition_summary.set_index("condition").loc[condition_order, f"{metric}_p975"].to_numpy()
        y = np.arange(len(condition_order))
        ax.errorbar(means, y, xerr=[means - lows, highs - means], fmt="o", color="#4c78a8", ecolor="#777777", capsize=2)
        ax.set_yticks(y, [CONDITION_LABELS[item] for item in condition_order])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "07_ablation_metric_intervals")

    # 8. V paths for one area per archetype.
    fig, ax = plt.subplots(figsize=(11.0, 4.5))
    n_show = 160
    for area_id, values in representative["v_paths_by_area"].items():
        ax.plot(np.arange(1, n_show + 1), values[:n_show], lw=1.0, label=area_id)
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_xlabel("Day index")
    ax.set_ylabel("Normalized area multiplier V")
    ax.set_title("Independent persistent area paths (one area per archetype)")
    ax.legend(ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, FIGURE_DIR / "08_area_v_persistent_paths")

    # 9. Deterministic-vs-realized contrast observability.
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1))
    activity_det = composition_metrics.loc[
        composition_metrics["contrast"] == "Activity given B: C3-C1 (active days)",
        "uniform_mean_tvd_pp",
    ].to_numpy()
    activity_real = realized_contrasts.loc[
        realized_contrasts["contrast"] == "Activity given B: C3-C1",
        "mean_daily_service_tvd_pp",
    ].to_numpy()
    axes[0].boxplot(
        [activity_det, activity_real],
        tick_labels=["Deterministic cell TVD", "Realized daily-service TVD"],
        showfliers=False,
    )
    axes[0].set_ylabel("TVD (percentage points)")
    axes[0].set_title("Activity signal versus count-level observation")
    annual_conditions = [
        "C3_B_activity",
        "V0_persistent_no_U",
        "U1_iid_fixed",
        "U2_persistent_fixed",
        "U3_persistent_switching",
        "V2_full_persistent",
    ]
    annual_data = [
        representative["annual_totals_by_rep"][condition]
        for condition in annual_conditions
    ]
    axes[1].boxplot(
        annual_data,
        tick_labels=["C3", "V0", "U1", "U2", "U3", "V2"],
        showfliers=False,
    )
    axes[1].axhline(base.TARGET_ANNUAL_MEAN, color="black", ls="--", lw=1)
    axes[1].set_ylabel("Annual realized requests")
    axes[1].set_title("Annual-total uncertainty by volume mechanism")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "09_signal_observability_and_annual_total")

    # 10. V-specific metrics must be evaluated at area level, conditional on U.
    v_focus_conditions = [
        "C3_B_activity",
        "V0_persistent_no_U",
        "U3_persistent_switching",
        "V1_area_iid",
        "V2_full_persistent",
    ]
    v_focus_labels = ["No U, no V", "Persistent V, no U", "U only", "IID V + U", "Persistent V + U"]
    v_metrics = [
        (
            "area_pearson_dispersion_pre_v",
            "Area Pearson dispersion\n(before conditioning on V)",
        ),
        (
            "mean_area_residual_ratio_acf1_pre_v",
            "Mean area residual lag-1 ACF\n(before conditioning on V)",
        ),
        (
            "mean_spatial_tvd_pp_due_v",
            "Expected spatial reallocation\n(mean TVD, pp)",
        ),
    ]
    summary_index = condition_summary.set_index("condition")
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    for ax, (metric, title) in zip(axes, v_metrics):
        means = summary_index.loc[v_focus_conditions, f"{metric}_mean"].to_numpy(dtype=float)
        lows = summary_index.loc[v_focus_conditions, f"{metric}_p025"].to_numpy(dtype=float)
        highs = summary_index.loc[v_focus_conditions, f"{metric}_p975"].to_numpy(dtype=float)
        y = np.arange(len(v_focus_conditions))
        ax.errorbar(
            means,
            y,
            xerr=[means - lows, highs - means],
            fmt="o",
            color="#4c78a8",
            ecolor="#777777",
            capsize=2,
        )
        ax.axvline(1.0 if "dispersion" in metric else 0.0, color="black", ls="--", lw=0.8)
        ax.set_yticks(y, v_focus_labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Area-level diagnostics isolate the effect of V")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "10_v_area_level_ablation")

    # 11. One area: expected multiplier and observed counts with U disabled.
    v_area_index = int(representative["v_diagnostic_area_index"])
    v_area_id = representative["v_diagnostic_area_id"]
    n_show = 180
    days = np.arange(1, n_show + 1)
    expected_without_v = representative["area_pre_v_mean"]["V0_persistent_no_U"][:n_show, v_area_index]
    expected_with_v = representative["area_full_mean"]["V0_persistent_no_U"][:n_show, v_area_index]
    v_multiplier = expected_with_v / expected_without_v
    counts_no_v = representative["daily_area_counts"]["C3_B_activity"][:n_show, v_area_index]
    counts_with_v = representative["daily_area_counts"]["V0_persistent_no_U"][:n_show, v_area_index]
    rolling_no_v = pd.Series(counts_no_v).rolling(7, center=True, min_periods=1).mean()
    rolling_with_v = pd.Series(counts_with_v).rolling(7, center=True, min_periods=1).mean()
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.2), sharex=True)
    axes[0].plot(days, v_multiplier, color="#b2182b", lw=1.2)
    axes[0].axhline(1.0, color="black", lw=0.8)
    axes[0].set_ylabel("Expected V multiplier")
    axes[0].set_title(f"Persistent local effect with U off: area {v_area_id} (High Risk)")
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].plot(days, counts_no_v, color="#4c78a8", alpha=0.25, lw=0.7)
    axes[1].plot(days, counts_with_v, color="#b2182b", alpha=0.25, lw=0.7)
    axes[1].plot(days, rolling_no_v, color="#4c78a8", lw=1.3, label="No V: 7-day mean")
    axes[1].plot(days, rolling_with_v, color="#b2182b", lw=1.3, label="Persistent V: 7-day mean")
    axes[1].plot(days, expected_without_v, color="black", lw=0.9, label="Expected without V")
    axes[1].set_xlabel("Day index")
    axes[1].set_ylabel("Area requests/day")
    axes[1].legend(ncol=3, frameon=False)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "11_v_only_representative_area")

    # 12. Archetype-specific V behavior for the no-U ablation.
    archetype_part = area_archetype_summary.loc[
        area_archetype_summary["condition"] == "V0_persistent_no_U"
    ].set_index("archetype").loc[base.ARCHETYPES]
    x = np.arange(len(base.ARCHETYPES))
    archetype_labels = [name.replace("Environmental", "Environ.") for name in base.ARCHETYPES]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    archetype_panels = [
        ("mean_latent_v_cv", 100.0, "Observed latent V CV (%)"),
        ("mean_latent_v_acf1", 1.0, "Observed latent V lag-1 ACF"),
        ("mean_abs_expected_area_change_pct", 1.0, "Mean |expected area change| (%)"),
    ]
    for ax, (metric, scale, title) in zip(axes, archetype_panels):
        means = archetype_part[f"{metric}_mean"].to_numpy(dtype=float) * scale
        lows = archetype_part[f"{metric}_p025"].to_numpy(dtype=float) * scale
        highs = archetype_part[f"{metric}_p975"].to_numpy(dtype=float) * scale
        ax.bar(x, means, color="#4c78a8", width=0.68)
        ax.errorbar(
            x,
            means,
            yerr=[means - lows, highs - means],
            fmt="none",
            ecolor="black",
            capsize=2,
            lw=0.8,
        )
        ax.set_xticks(x, archetype_labels, rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Persistent V differs by archetype but realizations remain area-specific")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "12_v_archetype_breakdown")

    # 13. V-only cross-service correlation decomposition.
    matrices = [
        correlation_means["C3_B_activity"],
        latent_v_correlation_means["V0_persistent_no_U"],
        correlation_means["V0_persistent_no_U"],
        oracle_correlation_means["V0_persistent_no_U"],
    ]
    titles = [
        "Null realized residual",
        "Latent expected shift from V",
        "Realized residual before V",
        "Oracle residual after V",
    ]
    fig = plt.figure(figsize=(15.0, 4.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.05])
    axes = [fig.add_subplot(grid[0, index]) for index in range(4)]
    color_axis = fig.add_subplot(grid[0, 4])
    image = None
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    short_services = [service.replace("Public ", "P. ") for service in base.SERVICES]
    for ax, matrix, title in zip(axes, matrices, titles):
        off_diagonal = np.asarray(matrix, dtype=float).copy()
        np.fill_diagonal(off_diagonal, np.nan)
        image = ax.imshow(off_diagonal, vmin=-1.0, vmax=1.0, cmap=cmap)
        ax.set_title(title)
        ax.set_xticks(
            np.arange(len(base.SERVICES)),
            short_services,
            rotation=45,
            ha="right",
        )
        ax.set_yticks(np.arange(len(base.SERVICES)), short_services)
    fig.colorbar(image, cax=color_axis, label="Cross-service correlation")
    fig.suptitle("V-only, U off: separating latent structure from count noise")
    save_figure(fig, FIGURE_DIR / "13_v_only_cross_service_correlation")

    # Condition-specific folders requested by the established ablation workflow.
    rep_dates = pd.to_datetime(representative["dates"])
    for condition in CONDITIONS:
        condition_dir = FIGURE_DIR / "conditions" / condition
        counts = representative["daily_service_counts"][condition]
        n_services = len(base.SERVICES)
        fig, axes = plt.subplots(
            n_services, 1, figsize=(12.0, 2.4 * n_services),
            sharex=True, gridspec_kw={"hspace": 0.15},
        )
        fig.suptitle(CONDITION_LABELS[condition], fontsize=13, y=0.995)
        for gi, (ax, service) in enumerate(zip(axes, base.SERVICES)):
            ax.plot(
                rep_dates, counts[:, gi],
                lw=0.9, color=SERVICE_COLORS[gi], label=service,
            )
            ax.fill_between(
                rep_dates, counts[:, gi],
                alpha=0.12, color=SERVICE_COLORS[gi],
            )
            ax.set_ylabel(service, fontsize=9)
            ax.grid(axis="y", alpha=0.25, lw=0.5)
            ax.tick_params(axis="y", labelsize=8)
        axes[-1].set_xlabel("Date")
        fig.align_ylabels(axes)
        save_figure(fig, condition_dir / "daily_service_counts")

        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        image = ax.imshow(representative["residual_corr"][condition], vmin=-0.15, vmax=0.75, cmap="RdBu_r")
        ax.set_xticks(np.arange(len(base.SERVICES)), base.SERVICES, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(base.SERVICES)), base.SERVICES)
        ax.set_title(f"Residual correlation - {CONDITION_LABELS[condition]}")
        fig.colorbar(image, ax=ax, shrink=0.78, label="Correlation")
        fig.tight_layout()
        save_figure(fig, condition_dir / "residual_correlation")


def build_analysis_report(
    base,
    condition_summary: pd.DataFrame,
    composition_summary: pd.DataFrame,
    v_only_pair_summary: pd.DataFrame,
    feature_frequency: np.ndarray,
    amplitude_values: np.ndarray,
    activity_summary: dict[str, float],
    qa: dict[str, float],
) -> str:
    csum = condition_summary.set_index("condition")
    comp = composition_summary.set_index("contrast")

    def value(condition: str, metric: str) -> float:
        return float(csum.loc[condition, f"{metric}_mean"])

    def interval(condition: str, metric: str) -> tuple[float, float]:
        return (
            float(csum.loc[condition, f"{metric}_p025"]),
            float(csum.loc[condition, f"{metric}_p975"]),
        )

    b_tvd = float(
        comp.loc[
            "B: C1-C0 (all days)", "demand_weighted_mean_tvd_pp_mean"
        ]
    )
    b_annual_shift = float(
        comp.loc[
            "B: C1-C0 (all days)",
            "max_abs_annual_service_share_shift_pp_mean",
        ]
    )
    activity_tvd = float(
        comp.loc[
            "Activity given B: C3-C1 (active days)",
            "demand_weighted_mean_tvd_pp_mean",
        ]
    )
    activity_p95 = float(
        comp.loc[
            "Activity given B: C3-C1 (active days)", "p95_tvd_pp_mean"
        ]
    )
    corr_c3 = value("C3_B_activity", "systematic_residual_corr_mean")
    corr_v0 = value("V0_persistent_no_U", "systematic_residual_corr_mean")
    latent_corr_v0 = value(
        "V0_persistent_no_U", "latent_v_expected_corr_mean"
    )
    oracle_corr_v0 = value("V0_persistent_no_U", "oracle_residual_corr_mean")
    pair_v0 = v_only_pair_summary.loc[
        v_only_pair_summary["condition"] == "V0_persistent_no_U"
    ].copy()
    strongest_latent_pair = pair_v0.iloc[
        np.argmax(np.abs(pair_v0["latent_v_expected_correlation_mean"].to_numpy()))
    ]
    robust_realized_pair_count = int(
        np.sum(
            (
                pair_v0["systematic_residual_correlation_p025"] > 0.0
            )
            | (
                pair_v0["systematic_residual_correlation_p975"] < 0.0
            )
        )
    )
    corr_u1 = value("U1_iid_fixed", "systematic_residual_corr_mean")
    corr_u2 = value("U2_persistent_fixed", "systematic_residual_corr_mean")
    corr_u3 = value("U3_persistent_switching", "systematic_residual_corr_mean")
    corr_v2 = value("V2_full_persistent", "systematic_residual_corr_mean")
    oracle_v2 = value("V2_full_persistent", "oracle_residual_corr_mean")
    corr_v2_ci = interval("V2_full_persistent", "systematic_residual_corr_mean")
    acf_u1 = value("U1_iid_fixed", "daily_residual_ratio_acf1")
    acf_u2 = value("U2_persistent_fixed", "daily_residual_ratio_acf1")
    acf_u3 = value("U3_persistent_switching", "daily_residual_ratio_acf1")
    pearson_c3 = value("C3_B_activity", "pearson_dispersion_systematic")
    pearson_u3 = value("U3_persistent_switching", "pearson_dispersion_systematic")
    pearson_v2 = value("V2_full_persistent", "pearson_dispersion_systematic")
    area_disp_c3 = value("C3_B_activity", "area_pearson_dispersion_pre_v")
    area_disp_v0 = value("V0_persistent_no_U", "area_pearson_dispersion_pre_v")
    area_disp_v0_oracle = value(
        "V0_persistent_no_U", "area_pearson_dispersion_oracle"
    )
    area_acf_c3 = value(
        "C3_B_activity", "mean_area_residual_ratio_acf1_pre_v"
    )
    area_acf_v0 = value(
        "V0_persistent_no_U", "mean_area_residual_ratio_acf1_pre_v"
    )
    area_acf_v0_oracle = value(
        "V0_persistent_no_U", "mean_area_residual_ratio_acf1_oracle"
    )
    spatial_tvd_v0 = value("V0_persistent_no_U", "mean_spatial_tvd_pp_due_v")
    spatial_tvd_v0_p95 = value(
        "V0_persistent_no_U", "p95_spatial_tvd_pp_due_v"
    )
    selection_min = float(np.min(feature_frequency))
    selection_max = float(np.max(feature_frequency))

    lines = [
        "# LAE v5 - Kết quả ablation và đánh giá",
        "",
        "## 1. Kết luận ngắn",
        "",
        f"Regular `B` tạo mức tái phân bố composition trung bình có demand-weight **{b_tvd:.2f} pp** trên toàn bộ area-day-hour cells. Trên riêng các ngày Activity, sparse stochastic Activity tạo thêm **{activity_tvd:.2f} pp** TVD trung bình có demand-weight conditional on `B`; P95 cell-level đạt **{activity_p95:.2f} pp**.",
        "",
        f"Không có latent volume shock, mean off-diagonal residual correlation là **{corr_c3:.3f}**. IID common `U` đưa giá trị này lên **{corr_u1:.3f}**; thêm persistence cho `U` cho **{corr_u2:.3f}**; Markov switching dispersion cho **{corr_u3:.3f}**. Full model với area-specific persistent `V` có mean residual correlation **{corr_v2:.3f}**, empirical 95% interval **[{corr_v2_ci[0]:.3f}, {corr_v2_ci[1]:.3f}]**.",
        "",
        f"Khi residual được tính bằng full conditional expectation đã biết `U` và `V`, full-model oracle correlation giảm còn **{oracle_v2:.3f}**. Điều này cho thấy phần correlation tăng thêm chủ yếu đến từ latent common/local volume multipliers, không phải lỗi của multinomial allocation.",
        "",
        f"Trong ablation mới tắt `U` nhưng bật persistent `V`, citywide total không đổi theo thiết kế. Ở đúng cấp area, mean expected spatial TVD là **{spatial_tvd_v0:.2f} pp** (daily P95 **{spatial_tvd_v0_p95:.2f} pp**), area Pearson dispersion tăng từ **{area_disp_c3:.2f}** lên **{area_disp_v0:.2f}**, và mean area residual lag-1 ACF tăng từ **{area_acf_c3:.3f}** lên **{area_acf_v0:.3f}**.",
        "",
        "## 2. Kiểm tra Activity randomization",
        "",
        f"Tỷ lệ active-day trung bình là **{100.0 * activity_summary['mean_active_fraction']:.2f}%**, gần stationary target 16.67%. Mean active run quan sát được là **{activity_summary['mean_run_length']:.2f} ngày**, so với target 2.50 ngày.",
        "",
        f"Tần suất chọn của tám feature nằm trong **[{100.0 * selection_min:.2f}%, {100.0 * selection_max:.2f}%]**, bao quanh target 37.50%. Các signed amplitudes có mean **{float(np.mean(amplitude_values)):.4f}** và SD **{float(np.std(amplitude_values, ddof=1)):.4f}**, so với cấu hình `Normal(0, 0.35²)`.",
        "",
        "Feature set được chọn một lần khi state chuyển `0 -> 1` và giữ nguyên trong toàn active episode; kiểm tra runtime yêu cầu số lần đổi feature bên trong episode bằng zero. Signed amplitude vẫn được lấy lại theo ngày, nên episode giữ cùng event identity nhưng severity có thể biến thiên giữa các ngày.",
        "",
        "## 3. Tác dụng của regular B và Activity",
        "",
        f"`B` tạo systematic temporal recomposition lặp lại theo hour-weekday-month. Activity không thay thế `B`; nó bổ sung một perturbation có dấu lên ba feature được chọn trong ngày. Kết quả {activity_tvd:.2f} pp trung bình và {activity_p95:.2f} pp ở P95 cho thấy Activity đủ quan sát ở deterministic layer mà không cần thay đổi total cell demand.",
        "",
        "Cùng một feature amplitude được truyền tới mọi service dùng feature đó. Vì vậy cross-service response có cấu trúc theo mapping feature, thay vì sáu vector response độc lập hoặc một ma trận service-context dày đặc.",
        "",
        "## 4. Tác dụng của U và volatility regime",
        "",
        f"Lag-1 ACF của daily residual ratio tăng từ **{acf_u1:.3f}** với IID `U` lên **{acf_u2:.3f}** với persistent fixed-dispersion `U`, và bằng **{acf_u3:.3f}** khi thêm Markov volatility. Đây là bằng chứng trực tiếp rằng `rho_U`, không phải Markov state một mình, tạo value persistence.",
        "",
        f"Pearson dispersion so với systematic mean tăng từ **{pearson_c3:.2f}** khi không có latent volume shock lên **{pearson_u3:.2f}** với persistent switching `U`, và **{pearson_v2:.2f}** trong full model. High-volatility state làm tail rộng hơn theo cả hai hướng; nó không đồng nghĩa demand luôn cao hoặc luôn thấp.",
        "",
        "## 5. Tác dụng của area-specific V",
        "",
        "Mỗi area có innovation và realization riêng. Các area cùng archetype chỉ chia sẻ Gamma shape. Daily demand-weight normalization giữ citywide volume do `U` sở hữu, trong khi `V` tái phân bố volume tương đối giữa area.",
        "",
        f"Ablation `V0 persistent, no U` xác nhận local effect trực tiếp: service-level residual correlation chỉ đổi từ **{corr_c3:.3f}** lên **{corr_v0:.3f}**, nhưng đây không phải thước đo chính của `V`. Ở cấp area, dispersion tăng lên **{area_disp_v0:.2f}** và persistence lên **{area_acf_v0:.3f}**. Sau khi conditioning trên chính `V`, oracle dispersion trở lại **{area_disp_v0_oracle:.2f}** và oracle ACF còn **{area_acf_v0_oracle:.3f}**, nên tín hiệu này đúng là do latent local multiplier chứ không phải Poisson/multinomial artifact.",
        "",
        f"Phân rã cross-service riêng cho `V0` cho mean off-diagonal latent expected correlation **{latent_corr_v0:.3f}**, realized correlation trước khi condition trên `V` **{corr_v0:.3f}**, và oracle correlation **{oracle_corr_v0:.3f}**. Cặp latent có magnitude lớn nhất là **{strongest_latent_pair['service_i']}–{strongest_latent_pair['service_j']}** với correlation **{strongest_latent_pair['latent_v_expected_correlation_mean']:.3f}**. Chỉ **{robust_realized_pair_count}/15** cặp realized có empirical 95% interval không chứa zero, cho thấy count noise làm suy giảm mạnh cấu trúc pairwise của `V`.",
        "",
        f"So với `U3`, full model thay mean residual correlation từ **{corr_u3:.3f}** thành **{corr_v2:.3f}**. `V` không được kỳ vọng loại bỏ common correlation của `U`; vai trò của nó là thêm local heterogeneity có persistence mà không tạo thêm citywide total.",
        "",
        "## 6. Nghiệm thu toán học và giới hạn",
        "",
        f"- Max composition-simplex error: `{qa['max_composition_simplex_error']:.3e}`.",
        f"- Max systematic cell-conservation error: `{qa['max_systematic_cell_conservation_error']:.3e}`.",
        f"- Max V weighted-normalization error: `{qa['max_v_normalization_error']:.3e}`.",
        f"- Max absolute eta: `{qa['max_abs_eta']:.4f}`; hard guardrail là `{MAX_ABS_ETA_HARD:.2f}`.",
        f"- Regular `B` làm dịch annual service share tối đa `{b_annual_shift:.3f} pp`; giá trị này cao hơn `{b_annual_shift - 2.0:.3f} pp` so với ngưỡng nghiệm thu 2 pp trước đây và cần calibration nếu ngưỡng đó vẫn bắt buộc.",
        "- Weather chưa được bật; không được gán kết quả cho mưa, nhiệt độ hoặc air quality.",
        "- Các parameter Markov/Gamma/Normal là scenario assumptions. Kết quả chứng minh tính hoạt động và khả năng nhận dạng trong synthetic model, không phải external validation.",
        "",
        "## 7. Figure nên xem trước",
        "",
        "1. `01_deterministic_composition_effects.png`: độ lớn riêng của regular B và Activity.",
        "2. `03_selected_activity_day_composition.png`: thay đổi composition theo giờ trên một active day.",
        "3. `04_u_path_ablation.png`: phân biệt IID, value persistence và volatility-state persistence.",
        "4. `06_residual_correlation_ablation.png`: correlation do common U và thay đổi sau khi thêm V.",
        "5. `07_ablation_metric_intervals.png`: so sánh định lượng kèm empirical 95% intervals.",
        "6. `09_signal_observability_and_annual_total.png`: deterministic signal, realized noise và annual uncertainty.",
        "7. `10_v_area_level_ablation.png`: ablation `V` bằng dispersion, persistence và spatial TVD ở đúng cấp area.",
        "8. `11_v_only_representative_area.png`: một area minh họa khi `U` tắt nhưng persistent `V` bật.",
        "9. `12_v_archetype_breakdown.png`: CV, ACF và expected area change theo archetype.",
        "10. `13_v_only_cross_service_correlation.png`: phân rã correlation riêng của `V` thành latent, realized và oracle.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ensure_pre_run_registry()
    base = load_base_model()
    for directory in (OUTPUT_ROOT, TABLE_DIR, FIGURE_DIR, REPRESENTATIVE_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range(base.START_DATE, periods=base.N_DAYS, freq="D")
    baseline_rng = np.random.default_rng(BASELINE_SEED)
    areas = base.generate_areas(baseline_rng)
    areas = base.compute_scores(areas)
    areas, pi, baseline_metadata = base.add_activity_and_service_mix(areas)
    baseline_lam, tau, temporal, kappa = base.build_baseline_intensity(
        areas, pi, dates
    )
    baseline_total = baseline_lam.sum(axis=2, keepdims=True)
    baseline_area_daily = baseline_lam.sum(axis=(2, 3))
    baseline_daily = baseline_area_daily.sum(axis=1)
    baseline_area_weights = baseline_area_daily / baseline_daily[:, None]
    contribution_shares = base.driver_contribution_shares(areas)
    feature_matrix, feature_metadata = base.load_feature_dynamic_matrix(dates)
    regular_feature_response = feature_temporal_response(feature_matrix, dates)
    service_feature_indices = np.asarray(
        [base.SERVICE_FEATURE_ROW_INDICES[s] for s in base.SERVICES], dtype=int
    )
    delta_st = np.log(
        np.asarray([base.M_ST_BY_SERVICE[s] for s in base.SERVICES], dtype=float)
    )

    zero_activity = np.zeros((base.N_DAYS, len(base.FEATURE_ORDER)), dtype=float)
    c0_lam, c0_chi, c0_eta = build_systematic_intensity(
        baseline_lam,
        baseline_total,
        contribution_shares,
        regular_feature_response,
        zero_activity,
        service_feature_indices,
        delta_st,
        regular_on=False,
        activity_on=False,
    )
    c1_lam, c1_chi, c1_eta = build_systematic_intensity(
        baseline_lam,
        baseline_total,
        contribution_shares,
        regular_feature_response,
        zero_activity,
        service_feature_indices,
        delta_st,
        regular_on=True,
        activity_on=False,
    )
    c0_as = c0_lam.sum(axis=3)
    c1_as = c1_lam.sum(axis=3)

    static_b_metric = composition_contrast_metrics(
        c0_lam, c1_lam, "B: C1-C0 (all days)", 0
    )
    composition_rows: list[dict[str, Any]] = []
    condition_rows: list[dict[str, Any]] = []
    residual_corr_rows: list[dict[str, Any]] = []
    realized_contrast_rows: list[dict[str, Any]] = []
    activity_rows: list[dict[str, Any]] = []
    u_rows: list[dict[str, Any]] = []
    v_rows: list[dict[str, Any]] = []
    area_archetype_rows: list[dict[str, Any]] = []
    correlation_sums = {
        condition: np.zeros((len(base.SERVICES), len(base.SERVICES)), dtype=float)
        for condition in CONDITIONS
    }
    oracle_correlation_sums = {
        condition: np.zeros((len(base.SERVICES), len(base.SERVICES)), dtype=float)
        for condition in CONDITIONS
    }
    latent_v_correlation_sums = {
        condition: np.zeros((len(base.SERVICES), len(base.SERVICES)), dtype=float)
        for condition, config in CONDITIONS.items()
        if config["v"] != "none"
    }
    feature_selected_count = np.zeros(len(base.FEATURE_ORDER), dtype=np.int64)
    total_active_days = 0
    all_activity_amplitudes: list[float] = []
    representative: dict[str, Any] = {}
    annual_totals_by_condition = {condition: [] for condition in CONDITIONS}

    qa = {
        "max_composition_simplex_error": 0.0,
        "max_systematic_cell_conservation_error": 0.0,
        "max_v_normalization_error": 0.0,
        "max_abs_eta": float(max(np.max(np.abs(c0_eta)), np.max(np.abs(c1_eta)))),
    }

    for replication in range(1, ANNUAL_REPLICATIONS + 1):
        seed_sequence = np.random.SeedSequence([ABLATION_ROOT_SEED, replication])
        children = seed_sequence.spawn(6)
        activity = generate_activity(
            base.N_DAYS,
            len(base.FEATURE_ORDER),
            np.random.default_rng(children[0]),
            np.random.default_rng(children[1]),
            np.random.default_rng(children[2]),
        )
        u_paths = generate_u_paths(
            base.N_DAYS,
            np.random.default_rng(children[3]),
            np.random.default_rng(children[4]),
        )
        v_paths = generate_v_paths(
            areas,
            base.N_DAYS,
            baseline_area_weights,
            np.random.default_rng(children[5]),
        )

        active_mask = activity["state"].astype(bool)
        n_active = int(active_mask.sum())
        total_active_days += n_active
        feature_selected_count += activity["selected"].sum(axis=0)
        all_activity_amplitudes.extend(
            activity["amplitude"][activity["selected"]].tolist()
        )
        active_runs = run_lengths(activity["state"], 1)
        within_episode_feature_changes = int(
            np.sum(
                (activity["state"][1:] == 1)
                & (activity["state"][:-1] == 1)
                & np.any(
                    activity["selected_ids"][1:]
                    != activity["selected_ids"][:-1],
                    axis=1,
                )
            )
        )
        if within_episode_feature_changes != 0:
            raise RuntimeError("Activity feature set changed inside an active episode.")
        activity_rows.append(
            {
                "replication": replication,
                "active_days": n_active,
                "active_fraction": n_active / base.N_DAYS,
                "n_active_runs": len(active_runs),
                "mean_active_run": float(np.mean(active_runs)) if active_runs else 0.0,
                "max_active_run": max(active_runs) if active_runs else 0,
                "within_episode_feature_changes": within_episode_feature_changes,
                "amplitude_mean": float(
                    np.mean(activity["amplitude"][activity["selected"]])
                ),
                "amplitude_sd": float(
                    np.std(activity["amplitude"][activity["selected"]], ddof=1)
                ),
            }
        )

        c2_lam, c2_chi, c2_eta = build_systematic_intensity(
            baseline_lam,
            baseline_total,
            contribution_shares,
            regular_feature_response,
            activity["delta"],
            service_feature_indices,
            delta_st,
            regular_on=False,
            activity_on=True,
        )
        c3_lam, c3_chi, c3_eta = build_systematic_intensity(
            baseline_lam,
            baseline_total,
            contribution_shares,
            regular_feature_response,
            activity["delta"],
            service_feature_indices,
            delta_st,
            regular_on=True,
            activity_on=True,
        )
        c2_as = c2_lam.sum(axis=3)
        c3_as = c3_lam.sum(axis=3)

        b_row = dict(static_b_metric)
        b_row["replication"] = replication
        composition_rows.append(b_row)
        composition_rows.append(
            composition_contrast_metrics(
                c0_lam,
                c2_lam,
                "Activity: C2-C0 (active days)",
                replication,
                active_mask,
            )
        )
        composition_rows.append(
            composition_contrast_metrics(
                c1_lam,
                c3_lam,
                "Activity given B: C3-C1 (active days)",
                replication,
                active_mask,
            )
        )

        systematic_area_service = {
            "C0": c0_as,
            "C1": c1_as,
            "C2": c2_as,
            "C3": c3_as,
        }
        u_by_mode = {
            "none": u_paths["none"],
            "iid_fixed": u_paths["iid_fixed"],
            "persistent_fixed": u_paths["persistent_fixed"],
            "persistent_switching": u_paths["persistent_switching"],
        }
        v_by_mode = {
            "none": v_paths["none"],
            "iid": v_paths["iid"],
            "persistent": v_paths["persistent"],
        }
        sampled_counts_by_condition: dict[str, np.ndarray] = {}
        sampled_area_counts_by_condition: dict[str, np.ndarray] = {}
        area_pre_v_mean_by_condition: dict[str, np.ndarray] = {}
        area_full_mean_by_condition: dict[str, np.ndarray] = {}
        daily_totals_rep: dict[str, np.ndarray] = {}
        residual_corr_rep: dict[str, np.ndarray] = {}
        latent_v_corr_rep: dict[str, np.ndarray] = {}

        for condition, config in CONDITIONS.items():
            mu_system_as = systematic_area_service[config["systematic"]]
            u = u_by_mode[config["u"]]
            v = v_by_mode[config["v"]]
            mu_full_as = mu_system_as * u[:, None, None] * v[:, :, None]
            mu_system_daily = mu_system_as.sum(axis=(1, 2))
            mu_full_daily = mu_full_as.sum(axis=(1, 2))
            expected_from_u = mu_system_daily * u
            relative_total_error = float(
                np.max(np.abs(mu_full_daily - expected_from_u) / expected_from_u)
            )
            if relative_total_error > CONSERVATION_TOL:
                raise RuntimeError(
                    f"Final citywide ownership failed for {condition}: {relative_total_error}."
                )

            total_rng = np.random.default_rng(
                np.random.SeedSequence([ABLATION_ROOT_SEED, replication, 701])
            )
            allocation_rng = np.random.default_rng(
                np.random.SeedSequence([ABLATION_ROOT_SEED, replication, 702])
            )
            counts_as, daily_total = sample_daily_area_service_counts(
                mu_full_as, total_rng, allocation_rng
            )
            counts_service = counts_as.sum(axis=1)
            counts_area = counts_as.sum(axis=2)
            mu_system_service = mu_system_as.sum(axis=1)
            mu_full_service = mu_full_as.sum(axis=1)
            mu_pre_v_as = mu_system_as * u[:, None, None]
            mu_pre_v_service = mu_pre_v_as.sum(axis=1)
            mu_system_area = mu_system_as.sum(axis=2)
            mu_pre_v_area = mu_system_area * u[:, None]
            mu_full_area = mu_full_as.sum(axis=2)

            area_pre_v_pearson = (
                counts_area - mu_pre_v_area
            ) / np.sqrt(mu_pre_v_area)
            area_oracle_pearson = (
                counts_area - mu_full_area
            ) / np.sqrt(mu_full_area)
            area_pre_v_ratio = (
                counts_area - mu_pre_v_area
            ) / mu_pre_v_area
            area_oracle_ratio = (
                counts_area - mu_full_area
            ) / mu_full_area
            area_pre_v_acf_values = np.asarray(
                [acf1(area_pre_v_ratio[:, ai]) for ai in range(len(areas))],
                dtype=float,
            )
            area_oracle_acf_values = np.asarray(
                [acf1(area_oracle_ratio[:, ai]) for ai in range(len(areas))],
                dtype=float,
            )
            reference_area_share = (
                mu_pre_v_area / mu_pre_v_area.sum(axis=1, keepdims=True)
            )
            full_area_share = (
                mu_full_area / mu_full_area.sum(axis=1, keepdims=True)
            )
            spatial_tvd_pp = 50.0 * np.sum(
                np.abs(full_area_share - reference_area_share), axis=1
            )
            expected_area_change_pct = 100.0 * np.abs(
                mu_full_area / mu_pre_v_area - 1.0
            )
            if config["v"] == "none":
                latent_v_corr = np.full(
                    (len(base.SERVICES), len(base.SERVICES)),
                    np.nan,
                    dtype=float,
                )
            else:
                latent_v_expected_residual = (
                    mu_full_service - mu_pre_v_service
                ) / np.sqrt(mu_pre_v_service)
                latent_v_corr = np.corrcoef(latent_v_expected_residual.T)
                latent_v_correlation_sums[condition] += latent_v_corr
                latent_v_corr_rep[condition] = latent_v_corr
            corr_system = residual_correlation(counts_service, mu_system_service)
            corr_oracle = residual_correlation(counts_service, mu_full_service)
            correlation_sums[condition] += corr_system
            oracle_correlation_sums[condition] += corr_oracle
            residual_corr_rep[condition] = corr_system
            for gi, service_i in enumerate(base.SERVICES):
                for gj, service_j in enumerate(base.SERVICES):
                    residual_corr_rows.append(
                        {
                            "replication": replication,
                            "condition": condition,
                            "service_i": service_i,
                            "service_j": service_j,
                            "systematic_residual_correlation": float(corr_system[gi, gj]),
                            "oracle_residual_correlation": float(corr_oracle[gi, gj]),
                            "latent_v_expected_correlation": float(
                                latent_v_corr[gi, gj]
                            ),
                        }
                    )

            mean_realized_tvd, mean_realized_jsd = realized_composition_error(
                counts_service, mu_full_service
            )
            systematic_residual_ratio = (
                daily_total - mu_system_daily
            ) / mu_system_daily
            oracle_residual_ratio = (daily_total - mu_full_daily) / mu_full_daily
            expected_annual_share = mu_full_service.sum(axis=0)
            expected_annual_share /= expected_annual_share.sum()
            realized_annual_share = counts_service.sum(axis=0)
            realized_annual_share = realized_annual_share / realized_annual_share.sum()
            condition_rows.append(
                {
                    "replication": replication,
                    "condition": condition,
                    "annual_expected_total": float(mu_full_daily.sum()),
                    "annual_realized_total": int(daily_total.sum()),
                    "daily_mean": float(np.mean(daily_total)),
                    "daily_raw_vmr": float(np.var(daily_total, ddof=1) / np.mean(daily_total)),
                    "pearson_dispersion_systematic": float(
                        np.mean((daily_total - mu_system_daily) ** 2 / mu_system_daily)
                    ),
                    "pearson_dispersion_oracle": float(
                        np.mean((daily_total - mu_full_daily) ** 2 / mu_full_daily)
                    ),
                    "daily_residual_ratio_acf1": acf1(systematic_residual_ratio),
                    "oracle_residual_ratio_acf1": acf1(oracle_residual_ratio),
                    "systematic_residual_corr_mean": offdiag_mean(corr_system),
                    "systematic_residual_corr_min": offdiag_min(corr_system),
                    "systematic_residual_corr_max": offdiag_max(corr_system),
                    "oracle_residual_corr_mean": offdiag_mean(corr_oracle),
                    "latent_v_expected_corr_mean": (
                        offdiag_mean(latent_v_corr)
                        if config["v"] != "none"
                        else float("nan")
                    ),
                    "latent_v_expected_corr_min": (
                        offdiag_min(latent_v_corr)
                        if config["v"] != "none"
                        else float("nan")
                    ),
                    "latent_v_expected_corr_max": (
                        offdiag_max(latent_v_corr)
                        if config["v"] != "none"
                        else float("nan")
                    ),
                    "mean_realized_vs_expected_tvd_pp": mean_realized_tvd,
                    "mean_realized_vs_expected_jsd_nats": mean_realized_jsd,
                    "annual_service_share_mae_pp": float(
                        100.0 * np.mean(np.abs(realized_annual_share - expected_annual_share))
                    ),
                    "latent_u_cv": float(np.std(u, ddof=1) / np.mean(u)),
                    "latent_u_acf1": acf1(u),
                    "mean_effective_v_cv": float(
                        np.mean(np.std(v, axis=0, ddof=1) / np.mean(v, axis=0))
                    ),
                    "area_pearson_dispersion_pre_v": float(
                        np.mean(area_pre_v_pearson**2)
                    ),
                    "area_pearson_dispersion_oracle": float(
                        np.mean(area_oracle_pearson**2)
                    ),
                    "mean_area_residual_ratio_acf1_pre_v": float(
                        np.nanmean(area_pre_v_acf_values)
                    ),
                    "mean_area_residual_ratio_acf1_oracle": float(
                        np.nanmean(area_oracle_acf_values)
                    ),
                    "mean_spatial_tvd_pp_due_v": float(np.mean(spatial_tvd_pp)),
                    "p95_spatial_tvd_pp_due_v": float(
                        np.quantile(spatial_tvd_pp, 0.95)
                    ),
                    "mean_abs_expected_area_change_pct_due_v": float(
                        np.mean(expected_area_change_pct)
                    ),
                    "p95_abs_expected_area_change_pct_due_v": float(
                        np.quantile(expected_area_change_pct, 0.95)
                    ),
                    "max_relative_citywide_ownership_error": relative_total_error,
                }
            )
            if condition in {
                "C3_B_activity",
                "V0_persistent_no_U",
                "U3_persistent_switching",
                "V1_area_iid",
                "V2_full_persistent",
            }:
                area_types = areas["area_type"].to_numpy()
                for archetype in base.ARCHETYPES:
                    area_mask = area_types == archetype
                    latent = v[:, area_mask]
                    latent_acf = np.asarray(
                        [acf1(latent[:, ai]) for ai in range(latent.shape[1])],
                        dtype=float,
                    )
                    finite_latent_acf = latent_acf[np.isfinite(latent_acf)]
                    area_archetype_rows.append(
                        {
                            "replication": replication,
                            "condition": condition,
                            "archetype": archetype,
                            "n_areas": int(np.sum(area_mask)),
                            "area_pearson_dispersion_pre_v": float(
                                np.mean(area_pre_v_pearson[:, area_mask] ** 2)
                            ),
                            "area_pearson_dispersion_oracle": float(
                                np.mean(area_oracle_pearson[:, area_mask] ** 2)
                            ),
                            "mean_area_residual_ratio_acf1_pre_v": float(
                                np.nanmean(area_pre_v_acf_values[area_mask])
                            ),
                            "mean_area_residual_ratio_acf1_oracle": float(
                                np.nanmean(area_oracle_acf_values[area_mask])
                            ),
                            "mean_latent_v_cv": float(
                                np.mean(
                                    np.std(latent, axis=0, ddof=1)
                                    / np.mean(latent, axis=0)
                                )
                            ),
                            "mean_latent_v_acf1": float(
                                np.mean(finite_latent_acf)
                                if len(finite_latent_acf)
                                else float("nan")
                            ),
                            "mean_abs_expected_area_change_pct": float(
                                np.mean(expected_area_change_pct[:, area_mask])
                            ),
                        }
                    )
            annual_totals_by_condition[condition].append(int(daily_total.sum()))
            sampled_counts_by_condition[condition] = counts_service
            sampled_area_counts_by_condition[condition] = counts_area
            area_pre_v_mean_by_condition[condition] = mu_pre_v_area
            area_full_mean_by_condition[condition] = mu_full_area
            daily_totals_rep[condition] = daily_total

        # Realized paired composition contrasts at daily-service level.
        for label, candidate, reference, mask in [
            ("B: C1-C0", "C1_B_only", "C0_baseline", np.ones(base.N_DAYS, dtype=bool)),
            ("Activity only: C2-C0", "C2_activity_only", "C0_baseline", active_mask),
            ("Activity given B: C3-C1", "C3_B_activity", "C1_B_only", active_mask),
        ]:
            cand = sampled_counts_by_condition[candidate][mask]
            ref = sampled_counts_by_condition[reference][mask]
            cand_share = cand / cand.sum(axis=1, keepdims=True)
            ref_share = ref / ref.sum(axis=1, keepdims=True)
            tvd_pp = 50.0 * np.sum(np.abs(cand_share - ref_share), axis=1)
            realized_contrast_rows.append(
                {
                    "replication": replication,
                    "contrast": label,
                    "mean_daily_service_tvd_pp": float(np.mean(tvd_pp)),
                    "p95_daily_service_tvd_pp": float(np.quantile(tvd_pp, 0.95)),
                }
            )

        for mode in ("iid_fixed", "persistent_fixed", "persistent_switching"):
            values = u_paths[mode]
            u_rows.append(
                {
                    "replication": replication,
                    "mode": mode,
                    "mean": float(np.mean(values)),
                    "cv": float(np.std(values, ddof=1) / np.mean(values)),
                    "acf1": acf1(values),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "high_state_fraction": float(np.mean(u_paths["state"])),
                }
            )
        for mode in ("iid", "persistent"):
            values = v_paths[mode]
            v_rows.append(
                {
                    "replication": replication,
                    "mode": mode,
                    "mean_area_cv": float(
                        np.mean(np.std(values, axis=0, ddof=1) / np.mean(values, axis=0))
                    ),
                    "mean_area_acf1": float(
                        np.mean([acf1(values[:, ai]) for ai in range(len(areas))])
                    ),
                    "max_weighted_normalization_error": float(
                        np.max(
                            np.abs(
                                np.sum(baseline_area_weights * values, axis=1) - 1.0
                            )
                        )
                    ),
                }
            )

        qa["max_composition_simplex_error"] = max(
            qa["max_composition_simplex_error"],
            float(np.max(np.abs(c2_chi.sum(axis=2) - 1.0))),
            float(np.max(np.abs(c3_chi.sum(axis=2) - 1.0))),
        )
        qa["max_systematic_cell_conservation_error"] = max(
            qa["max_systematic_cell_conservation_error"],
            float(np.max(np.abs(c2_lam.sum(axis=2, keepdims=True) - baseline_total))),
            float(np.max(np.abs(c3_lam.sum(axis=2, keepdims=True) - baseline_total))),
        )
        qa["max_v_normalization_error"] = max(
            qa["max_v_normalization_error"],
            float(
                np.max(
                    np.abs(
                        np.sum(baseline_area_weights * v_paths["persistent"], axis=1)
                        - 1.0
                    )
                )
            ),
        )
        qa["max_abs_eta"] = max(
            qa["max_abs_eta"],
            float(np.max(np.abs(c2_eta))),
            float(np.max(np.abs(c3_eta))),
        )

        if replication == REPRESENTATIVE_REPLICATION:
            if not np.any(active_mask):
                raise RuntimeError("Representative replication has no active day.")
            activity_strength = np.sum(np.abs(activity["amplitude"]), axis=1)
            selected_day = int(np.argmax(activity_strength))
            area_order = np.argsort(areas["activity_multiplier"].to_numpy())
            selected_area = int(area_order[len(area_order) // 2])
            area_indices = {
                archetype: int(np.flatnonzero(areas["area_type"].to_numpy() == archetype)[0])
                for archetype in base.ARCHETYPES
            }
            representative = {
                "dates": dates.strftime("%Y-%m-%d").tolist(),
                "selected_activity_day_index": selected_day + 1,
                "selected_activity_date": dates[selected_day].date().isoformat(),
                "selected_area_index": selected_area,
                "selected_area_id": str(areas.iloc[selected_area]["area_id"]),
                "selected_features": [
                    base.FEATURE_ORDER[index]
                    for index in activity["selected_ids"][selected_day]
                ],
                "selected_amplitudes": {
                    base.FEATURE_ORDER[index]: float(activity["amplitude"][selected_day, index])
                    for index in activity["selected_ids"][selected_day]
                },
                "hourly_composition": {
                    "C0": c0_chi[selected_day, selected_area],
                    "C1": c1_chi[selected_day, selected_area],
                    "C2": c2_chi[selected_day, selected_area],
                    "C3": c3_chi[selected_day, selected_area],
                },
                "activity_state": activity["state"],
                "activity_episode_id": activity["episode_id"],
                "activity_selected_ids": activity["selected_ids"],
                "activity_amplitude": activity["amplitude"],
                "u_state": u_paths["state"],
                "u_paths": {
                    key: u_paths[key]
                    for key in ("iid_fixed", "persistent_fixed", "persistent_switching")
                },
                "v_paths_by_area": {
                    f"{areas.iloc[index]['area_id']} ({archetype})": v_paths["persistent"][:, index]
                    for archetype, index in area_indices.items()
                },
                "daily_totals": daily_totals_rep,
                "daily_service_counts": sampled_counts_by_condition,
                "daily_area_counts": sampled_area_counts_by_condition,
                "area_pre_v_mean": area_pre_v_mean_by_condition,
                "area_full_mean": area_full_mean_by_condition,
                "v_diagnostic_area_index": area_indices["High Risk"],
                "v_diagnostic_area_id": str(
                    areas.iloc[area_indices["High Risk"]]["area_id"]
                ),
                "residual_corr": residual_corr_rep,
                "latent_v_corr": latent_v_corr_rep,
                "baseline_daily_mean": baseline_daily,
            }

    condition_df = pd.DataFrame(condition_rows)
    composition_df = pd.DataFrame(composition_rows)
    residual_corr_df = pd.DataFrame(residual_corr_rows)
    realized_contrast_df = pd.DataFrame(realized_contrast_rows)
    activity_df = pd.DataFrame(activity_rows)
    u_df = pd.DataFrame(u_rows)
    v_df = pd.DataFrame(v_rows)
    area_archetype_df = pd.DataFrame(area_archetype_rows)

    condition_numeric = [
        "annual_expected_total",
        "annual_realized_total",
        "daily_mean",
        "daily_raw_vmr",
        "pearson_dispersion_systematic",
        "pearson_dispersion_oracle",
        "daily_residual_ratio_acf1",
        "oracle_residual_ratio_acf1",
        "systematic_residual_corr_mean",
        "systematic_residual_corr_min",
        "systematic_residual_corr_max",
        "oracle_residual_corr_mean",
        "latent_v_expected_corr_mean",
        "latent_v_expected_corr_min",
        "latent_v_expected_corr_max",
        "mean_realized_vs_expected_tvd_pp",
        "mean_realized_vs_expected_jsd_nats",
        "annual_service_share_mae_pp",
        "latent_u_cv",
        "latent_u_acf1",
        "mean_effective_v_cv",
        "area_pearson_dispersion_pre_v",
        "area_pearson_dispersion_oracle",
        "mean_area_residual_ratio_acf1_pre_v",
        "mean_area_residual_ratio_acf1_oracle",
        "mean_spatial_tvd_pp_due_v",
        "p95_spatial_tvd_pp_due_v",
        "mean_abs_expected_area_change_pct_due_v",
        "p95_abs_expected_area_change_pct_due_v",
    ]
    condition_summary = summarize_numeric(
        condition_df, "condition", condition_numeric
    )
    composition_numeric = [
        "uniform_mean_tvd_pp",
        "demand_weighted_mean_tvd_pp",
        "uniform_mean_jsd_nats",
        "demand_weighted_mean_jsd_nats",
        "p50_tvd_pp",
        "p75_tvd_pp",
        "p95_tvd_pp",
        "max_tvd_pp",
        "max_abs_annual_service_share_shift_pp",
        "uniform_coverage_ge_1pp",
        "uniform_coverage_ge_2pp",
        "uniform_coverage_ge_5pp",
        "uniform_coverage_ge_10pp",
        "demand_coverage_ge_1pp",
        "demand_coverage_ge_2pp",
        "demand_coverage_ge_5pp",
        "demand_coverage_ge_10pp",
    ]
    composition_summary = summarize_numeric(
        composition_df, "contrast", composition_numeric
    )
    area_archetype_numeric = [
        "area_pearson_dispersion_pre_v",
        "area_pearson_dispersion_oracle",
        "mean_area_residual_ratio_acf1_pre_v",
        "mean_area_residual_ratio_acf1_oracle",
        "mean_latent_v_cv",
        "mean_latent_v_acf1",
        "mean_abs_expected_area_change_pct",
    ]
    area_archetype_summary = summarize_numeric_multi(
        area_archetype_df,
        ["condition", "archetype"],
        area_archetype_numeric,
    )
    correlation_means = {
        condition: matrix / ANNUAL_REPLICATIONS
        for condition, matrix in correlation_sums.items()
    }
    oracle_correlation_means = {
        condition: matrix / ANNUAL_REPLICATIONS
        for condition, matrix in oracle_correlation_sums.items()
    }
    latent_v_correlation_means = {
        condition: matrix / ANNUAL_REPLICATIONS
        for condition, matrix in latent_v_correlation_sums.items()
    }
    service_order = {service: index for index, service in enumerate(base.SERVICES)}
    v_only_pair_rows = residual_corr_df.loc[
        residual_corr_df["condition"].isin(
            ["C3_B_activity", "V0_persistent_no_U"]
        )
        & (
            residual_corr_df["service_i"].map(service_order)
            < residual_corr_df["service_j"].map(service_order)
        )
    ].copy()
    v_only_pair_summary = summarize_numeric_multi(
        v_only_pair_rows,
        ["condition", "service_i", "service_j"],
        [
            "systematic_residual_correlation",
            "oracle_residual_correlation",
            "latent_v_expected_correlation",
        ],
    )
    feature_selection_frequency = feature_selected_count / total_active_days
    amplitude_array = np.asarray(all_activity_amplitudes, dtype=float)

    activity_summary = {
        "mean_active_fraction": float(activity_df["active_fraction"].mean()),
        "mean_run_length": float(
            np.sum(activity_df["active_days"]) / np.sum(activity_df["n_active_runs"])
        ),
        "amplitude_mean": float(np.mean(amplitude_array)),
        "amplitude_sd": float(np.std(amplitude_array, ddof=1)),
        "amplitude_positive_fraction": float(np.mean(amplitude_array > 0.0)),
        "max_within_episode_feature_changes": int(
            activity_df["within_episode_feature_changes"].max()
        ),
        "feature_selection_frequency": {
            feature: float(feature_selection_frequency[index])
            for index, feature in enumerate(base.FEATURE_ORDER)
        },
    }

    # Persist all requested tables before rendering figures.
    areas.to_csv(TABLE_DIR / "areas_v5.csv", index=False)
    condition_df.to_csv(TABLE_DIR / "condition_metrics_by_replication.csv", index=False)
    condition_summary.to_csv(TABLE_DIR / "condition_metrics_summary.csv", index=False)
    composition_df.to_csv(TABLE_DIR / "deterministic_composition_contrasts.csv", index=False)
    composition_summary.to_csv(TABLE_DIR / "deterministic_composition_summary.csv", index=False)
    residual_corr_df.to_csv(TABLE_DIR / "residual_correlation_by_replication.csv", index=False)
    realized_contrast_df.to_csv(TABLE_DIR / "realized_composition_contrasts.csv", index=False)
    activity_df.to_csv(TABLE_DIR / "activity_diagnostics_by_replication.csv", index=False)
    u_df.to_csv(TABLE_DIR / "u_diagnostics_by_replication.csv", index=False)
    v_df.to_csv(TABLE_DIR / "v_diagnostics_by_replication.csv", index=False)
    area_archetype_df.to_csv(
        TABLE_DIR / "v_area_archetype_metrics_by_replication.csv", index=False
    )
    area_archetype_summary.to_csv(
        TABLE_DIR / "v_area_archetype_metrics_summary.csv", index=False
    )
    v_only_pair_summary.to_csv(
        TABLE_DIR / "v_only_cross_service_pairwise_summary.csv", index=False
    )
    for condition, matrix in correlation_means.items():
        pd.DataFrame(matrix, index=base.SERVICES, columns=base.SERVICES).to_csv(
            TABLE_DIR / f"mean_systematic_residual_corr_{condition}.csv"
        )
        pd.DataFrame(
            oracle_correlation_means[condition],
            index=base.SERVICES,
            columns=base.SERVICES,
        ).to_csv(TABLE_DIR / f"mean_oracle_residual_corr_{condition}.csv")
    for condition, matrix in latent_v_correlation_means.items():
        pd.DataFrame(matrix, index=base.SERVICES, columns=base.SERVICES).to_csv(
            TABLE_DIR / f"mean_latent_v_expected_corr_{condition}.csv"
        )

    representative_activity = pd.DataFrame(
        {
            "date": dates,
            "activity_state": representative["activity_state"],
            "activity_episode_id": representative["activity_episode_id"],
            "selected_feature_1": [
                base.FEATURE_ORDER[row[0]] if row[0] >= 0 else ""
                for row in representative["activity_selected_ids"]
            ],
            "selected_feature_2": [
                base.FEATURE_ORDER[row[1]] if row[1] >= 0 else ""
                for row in representative["activity_selected_ids"]
            ],
            "selected_feature_3": [
                base.FEATURE_ORDER[row[2]] if row[2] >= 0 else ""
                for row in representative["activity_selected_ids"]
            ],
        }
    )
    for feature_index, feature in enumerate(base.FEATURE_ORDER):
        representative_activity[f"amplitude_{feature}"] = representative[
            "activity_amplitude"
        ][:, feature_index]
    representative_activity.to_csv(
        REPRESENTATIVE_DIR / "activity_path_and_draws.csv", index=False
    )
    pd.DataFrame(
        {
            "date": dates,
            "volatility_state": representative["u_state"],
            **representative["u_paths"],
        }
    ).to_csv(REPRESENTATIVE_DIR / "u_paths.csv", index=False)
    for condition in CONDITIONS:
        daily_frame = pd.DataFrame(
            representative["daily_service_counts"][condition],
            columns=base.SERVICES,
        )
        daily_frame.insert(0, "date", dates)
        daily_frame["daily_total"] = representative["daily_totals"][condition]
        daily_frame.to_csv(
            REPRESENTATIVE_DIR / f"daily_service_counts_{condition}.csv", index=False
        )

    v_area_index = int(representative["v_diagnostic_area_index"])
    for condition in (
        "C3_B_activity",
        "V0_persistent_no_U",
        "U3_persistent_switching",
        "V1_area_iid",
        "V2_full_persistent",
    ):
        pd.DataFrame(
            {
                "date": dates,
                "area_id": representative["v_diagnostic_area_id"],
                "realized_area_count": representative["daily_area_counts"][condition][
                    :, v_area_index
                ],
                "expected_without_v": representative["area_pre_v_mean"][condition][
                    :, v_area_index
                ],
                "expected_with_v": representative["area_full_mean"][condition][
                    :, v_area_index
                ],
            }
        ).to_csv(
            REPRESENTATIVE_DIR / f"selected_area_daily_{condition}.csv",
            index=False,
        )

    representative["annual_totals_by_rep"] = {
        condition: np.asarray(values, dtype=float)
        for condition, values in annual_totals_by_condition.items()
    }
    make_figures(
        base,
        composition_df,
        condition_summary,
        area_archetype_summary,
        realized_contrast_df,
        correlation_means,
        oracle_correlation_means,
        latent_v_correlation_means,
        representative,
        feature_selection_frequency,
        amplitude_array,
    )

    parameter_snapshot = {
        "schema_version": V5_SCHEMA_VERSION,
        "baseline_seed": BASELINE_SEED,
        "ablation_root_seed": ABLATION_ROOT_SEED,
        "annual_replications": ANNUAL_REPLICATIONS,
        "activity": {
            "p01": ACTIVITY_P01,
            "p10": ACTIVITY_P10,
            "stationary_active_probability": ACTIVITY_P01 / (ACTIVITY_P01 + ACTIVITY_P10),
            "feature_count": ACTIVITY_FEATURE_COUNT,
            "selection": "uniform_without_replacement",
            "feature_draw_scope": ACTIVITY_FEATURE_DRAW_SCOPE,
            "amplitude_draw_scope": ACTIVITY_AMPLITUDE_DRAW_SCOPE,
            "amplitude_mean": ACTIVITY_AMPLITUDE_MEAN,
            "amplitude_sd": ACTIVITY_AMPLITUDE_SD,
            "intraday_shape": "constant_24h",
        },
        "u": {
            "p_lh": U_VOL_P_LH,
            "p_hl": U_VOL_P_HL,
            "cv_low": CV_U_LOW,
            "cv_high": CV_U_HIGH,
            "k_low": K_U_LOW,
            "k_high": K_U_HIGH,
            "rho": RHO_U,
            "cv_fixed": CV_U_FIXED,
            "k_fixed": K_U_FIXED,
        },
        "v": {
            "rho": RHO_V,
            "cv_by_archetype": CV_V_BY_ARCHETYPE,
            "k_by_archetype": K_V_BY_ARCHETYPE,
            "normalization": "daily_baseline_demand_weighted",
        },
        "weather_enabled": False,
        "conditions": CONDITIONS,
        "m_st_by_service": base.M_ST_BY_SERVICE,
        "feature_order": base.FEATURE_ORDER,
    }
    manifest = {
        "schema_version": V5_SCHEMA_VERSION,
        "status": "completed",
        "parameters": parameter_snapshot,
        "baseline_metadata": baseline_metadata,
        "feature_metadata": feature_metadata,
        "kappa": kappa,
        "qa": qa,
        "activity_summary": activity_summary,
        "representative": {
            "replication": REPRESENTATIVE_REPLICATION,
            "selected_activity_day_index": representative[
                "selected_activity_day_index"
            ],
            "selected_activity_date": representative["selected_activity_date"],
            "selected_area_id": representative["selected_area_id"],
            "v_diagnostic_area_id": representative["v_diagnostic_area_id"],
            "selected_features": representative["selected_features"],
            "selected_amplitudes": representative["selected_amplitudes"],
        },
        "source_sha256": {
            "code_v5.py": sha256_file(Path(__file__)),
            "code.py": sha256_file(BASE_MODEL_PATH),
            B_MATRIX_PATH.name: sha256_file(B_MATRIX_PATH),
            PARAMETER_REGISTRY_PATH.name: sha256_file(PARAMETER_REGISTRY_PATH),
        },
    }
    summary = {
        "manifest": manifest,
        "condition_summary": condition_summary.to_dict(orient="records"),
        "composition_summary": composition_summary.to_dict(orient="records"),
        "v_area_archetype_summary": area_archetype_summary.to_dict(
            orient="records"
        ),
        "v_only_cross_service_pairwise_summary": v_only_pair_summary.to_dict(
            orient="records"
        ),
    }
    (OUTPUT_ROOT / "manifest.json").write_text(
        json.dumps(to_jsonable(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = build_analysis_report(
        base,
        condition_summary,
        composition_summary,
        v_only_pair_summary,
        feature_selection_frequency,
        amplitude_array,
        activity_summary,
        qa,
    )
    (OUTPUT_ROOT / "V5_RESULTS_ANALYSIS.md").write_text(report, encoding="utf-8")
    shutil.copyfile(
        PARAMETER_REGISTRY_PATH, OUTPUT_ROOT / PARAMETER_REGISTRY_PATH.name
    )

    print(json.dumps(to_jsonable({
        "output_root": OUTPUT_ROOT,
        "replications": ANNUAL_REPLICATIONS,
        "qa": qa,
        "activity_summary": activity_summary,
        "representative": manifest["representative"],
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

'''
_FROZEN_BASE = ModuleType("_lae_base")
_FROZEN_BASE.__file__ = str(Path(__file__).resolve().parent / "_embedded" / "base.py")
exec(compile(_BASE_SOURCE, _FROZEN_BASE.__file__, "exec"), _FROZEN_BASE.__dict__)
_FROZEN_STOCHASTIC = ModuleType("_lae_stochastic")
_FROZEN_STOCHASTIC.__file__ = str(Path(__file__).resolve().parent / "_embedded" / "stochastic.py")
exec(compile(_STOCHASTIC_SOURCE, _FROZEN_STOCHASTIC.__file__, "exec"), _FROZEN_STOCHASTIC.__dict__)
_FROZEN_STOCHASTIC.load_base_model = lambda: _FROZEN_BASE

# Scenario orchestration and exports.
#!/usr/bin/env python3
"""LAE: consolidated current spatial, composition and volume framework.

The generator combines:

* the 8 x 8 contiguous spatial grid from code.py (64 cells, 15 km2 each);
* the global B-v2 feature matrix and integer service-specific M_ST values;
* area-local hourly Markov Activity C_h with a 6-hour mean active episode;
* three episode-fixed Normal feature perturbations drawn from all eight features;
* fixed persistent U2 as the sole citywide residual-volume multiplier;
* persistent area-specific V_i,d with exact demand-weighted normalization;
* Poisson daily totals followed by multinomial area-service allocation;
* paired ablations, diagnostics, spatial exports, figures and a manifest;
* automatic request-level and companion CSV exports for the representative run.

All numerical values are scenario parameters, not empirical estimates of a
specific city. Run ``python main.py --check-parameters`` to verify the configuration.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parent
BASE_MODEL_PATH = Path(__file__).resolve()
V5_PATH = Path(__file__).resolve()
B_MATRIX_PATH = CODE_DIR / "parameter.json"
REGISTRY_PATH = ROOT / "parameter.json"
_PARAMETER_DOCUMENT = json.loads(B_MATRIX_PATH.read_text(encoding="utf-8"))
_SCENARIO = _PARAMETER_DOCUMENT["final_model"]["scenario"]
OUTPUT_ROOT = ROOT / "output" / "seed_20260818"
TABLE_DIR = OUTPUT_ROOT / "tables"
FIGURE_DIR = OUTPUT_ROOT / "figures"
REPRESENTATIVE_DIR = OUTPUT_ROOT / "representative"
SPATIAL_DIR = OUTPUT_ROOT / "spatial"
MONTE_CARLO_DIR = OUTPUT_ROOT / "monte_carlo_paper_protocol"
PAPER_FIGURE_DIR = ROOT / "figure_final"
DATA_DIR = ROOT / "data"
DEFAULT_REQUEST_CSV = DATA_DIR / "lae_service_requests_365d_revised.csv"

SCHEMA_VERSION = "7.0"
BASELINE_SEED = int(_SCENARIO["baseline_seed"])
ROOT_SEED = int(_SCENARIO["root_seed"])
N_REPLICATIONS = int(_SCENARIO["replications_default"])
REPRESENTATIVE_REPLICATION = 1
DAILY_MOMENT_REPLICATIONS = 1_000
ANNUAL_MARGINAL_REPLICATIONS = 200
ANNUAL_TARGET = float(_SCENARIO["annual_target"])
ANNUAL_BAND = 0.10

# Scenario map.  Counts are intentionally non-uniform while the
# cells remain interleaved: no equal archetypes share a rook edge.
GRID_ARCHETYPE_LAYOUT = tuple(
    tuple(row) for row in _SCENARIO["archetype_layout"]
)
ARCHETYPE_COUNTS = OrderedDict(
    (name, sum(cell == name for row in GRID_ARCHETYPE_LAYOUT for cell in row))
    for name in (
        "Residential",
        "Commercial",
        "Industrial",
        "Tourism",
        "Environmental",
        "High Risk",
    )
)

# Read the active strengths from JSON in the canonical service order.
M_ST_BY_SERVICE = OrderedDict(
    (service, int(_SCENARIO["m_st_by_service"][service]))
    for service in _FROZEN_BASE.SERVICES
)

# Each area has its own hourly C_h chain. The 6/18 active/inactive mean-run
# design implies a stationary active fraction of 1/4 per area.
CH_P10 = float(_SCENARIO["ch_p10"])
CH_P01 = float(_SCENARIO["ch_p01"])
CH_STATIONARY_ACTIVE = CH_P01 / (CH_P01 + CH_P10)
CH_FEATURES_PER_EPISODE = int(_SCENARIO["ch_features_per_episode"])
CH_DYNAMIC_FEATURES = tuple(_SCENARIO["ch_eligible_features"])
CH_EXCLUDED_FEATURES: tuple[str, ...] = ()
CH_SPATIAL_SCOPE = _SCENARIO["ch_spatial_scope"]
CH_AMPLITUDE_MEAN = float(_SCENARIO["ch_amplitude_mean"])
CH_AMPLITUDE_SD = float(_SCENARIO["ch_amplitude_draw_sd"])
CH_AMPLITUDE_CLIP = float(_SCENARIO["amplitude_clip"])
CH_AMPLITUDE_DRAW_SCOPE = "active_episode"
MAX_ABS_ETA_HARD = 4.0

# Persistent U2: Markov volatility controls dispersion, while the conditional
# Gamma mean remains one in both states.
U_P_LH = float(_SCENARIO["u_volatility_transition_low_high"])
U_P_HL = float(_SCENARIO["u_volatility_transition_high_low"])
CV_U_LOW = float(_SCENARIO["u_cv_low"])
CV_U_HIGH = float(_SCENARIO["u_cv_high"])
RHO_U = float(_SCENARIO["u_ar1_rho"])
K_U_LOW = 1.0 / CV_U_LOW**2
K_U_HIGH = 1.0 / CV_U_HIGH**2

# Persistent area effect. CV values and rho are inherited from the accepted
# V5/V6 scenario, but partial normalization is retired: alpha is exactly one.
RHO_V = float(_SCENARIO["v_ar1_rho"])
CV_V_BY_ARCHETYPE = OrderedDict(
    (archetype, float(_SCENARIO["v_cv_by_archetype"][archetype]))
    for archetype in _FROZEN_BASE.ARCHETYPES
)
K_V_BY_ARCHETYPE = {
    archetype: 1.0 / cv**2 for archetype, cv in CV_V_BY_ARCHETYPE.items()
}
V_NORMALIZATION_ALPHA = 1.0

COMPOSITION_TOL = 1e-12
CONSERVATION_TOL = 1e-10
V_NORMALIZATION_TOL = 1e-10

CONDITIONS = OrderedDict(
    [
        ("REFERENCE_BC", "Reference: B-v2 + C_h"),
        ("BC_PLUS_U", "Reference plus persistent citywide U"),
        ("BC_PLUS_V", "Reference plus exact-normalized spatial V"),
        ("BC_PLUS_UV", "Reference plus both U and V"),
    ]
)

REQUEST_COLUMNS = [
    "request_id",
    "date",
    "day_index",
    "month",
    "day_of_week",
    "is_weekend",
    "area_id",
    "area_type",
    "latitude",
    "longitude",
    "hour",
    "arrival_time_min_day",
    "arrival_time_min_year",
    "service_class",
    "priority_class",
    "service_duration_min",
    "deadline_min",
    "required_success_probability",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v5 = _FROZEN_STOCHASTIC


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_json_sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parameter_payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "seeds": {"baseline": BASELINE_SEED, "root": ROOT_SEED},
        "replications": N_REPLICATIONS,
        "annual_target": ANNUAL_TARGET,
        "annual_band": ANNUAL_BAND,
        "spatial": {
            "archetype_layout": GRID_ARCHETYPE_LAYOUT,
            "archetype_counts": ARCHETYPE_COUNTS,
            "rook_equal_neighbor_pairs": 0,
        },
        "b_matrix_file": B_MATRIX_PATH.name,
        "b_matrix_semantic_sha256": semantic_json_sha256(B_MATRIX_PATH),
        "m_st_by_service": M_ST_BY_SERVICE,
        "ch": {
            "resolution": "hour",
            "spatial_scope": CH_SPATIAL_SCOPE,
            "p01": CH_P01,
            "p10": CH_P10,
            "stationary_active": CH_STATIONARY_ACTIVE,
            "expected_active_hours": 1.0 / CH_P10,
            "expected_inactive_hours": 1.0 / CH_P01,
            "features_per_episode": CH_FEATURES_PER_EPISODE,
            "eligible_features": CH_DYNAMIC_FEATURES,
            "excluded_features": CH_EXCLUDED_FEATURES,
            "amplitude_distribution": "clipped Normal(0, 0.35^2) on [-1, 1]",
            "amplitude_mean": CH_AMPLITUDE_MEAN,
            "amplitude_sd": CH_AMPLITUDE_SD,
            "amplitude_clip": CH_AMPLITUDE_CLIP,
            "draw_scope": CH_AMPLITUDE_DRAW_SCOPE,
        },
        "u": {
            "variant": "U2 persistent Markov-volatility Gamma marginal",
            "p_lh": U_P_LH,
            "p_hl": U_P_HL,
            "cv_low": CV_U_LOW,
            "cv_high": CV_U_HIGH,
            "k_low": K_U_LOW,
            "k_high": K_U_HIGH,
            "rho": RHO_U,
            "conditional_mean": 1.0,
        },
        "v": {
            "rho": RHO_V,
            "cv_by_archetype": CV_V_BY_ARCHETYPE,
            "k_by_archetype": K_V_BY_ARCHETYPE,
            "normalization_alpha": V_NORMALIZATION_ALPHA,
            "normalization": "exact daily demand-weighted mean one",
        },
        "sampler": "Poisson daily total plus multinomial area-service allocation",
        "conditions": CONDITIONS,
        "tolerances": {
            "composition": COMPOSITION_TOL,
            "conservation": CONSERVATION_TOL,
            "v_normalization": V_NORMALIZATION_TOL,
            "max_abs_eta": MAX_ABS_ETA_HARD,
        },
    }


def parameter_fingerprint() -> str:
    encoded = json.dumps(
        jsonable(parameter_payload()), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def render_registry() -> str:
    p = parameter_payload()
    mst_rows = "\n".join(
        f"| {service} | {value} |" for service, value in M_ST_BY_SERVICE.items()
    )
    spatial_rows = "\n".join(
        f"| {name} | {count} | {100.0 * count / 64.0:.3f}% |"
        for name, count in ARCHETYPE_COUNTS.items()
    )
    v_rows = "\n".join(
        f"| {name} | {cv:.2f} | {K_V_BY_ARCHETYPE[name]:.6f} |"
        for name, cv in CV_V_BY_ARCHETYPE.items()
    )
    condition_rows = "\n".join(
        f"| {name} | {description} |" for name, description in CONDITIONS.items()
    )
    return rf"""# LAE Parameter Registry

Status: **current consolidated implementation**

Schema: `{SCHEMA_VERSION}`

Implementation: `main.py`

Parameter fingerprint: `{parameter_fingerprint()}`

All values are reproducible scenario assumptions rather than empirical
estimates for a specific city. This file is generated by `main.py`; do not
edit it independently.

## 1. Dimensions, spatial layer and seeds

| Parameter | Value |
|---|---:|
| Grid | 8 x 8 contiguous cells |
| Number of areas | 64 |
| Area per cell | 15 km2 |
| Total synthetic city area | 960 km2 |
| Adjacency | rook / shared edge |
| Services | 6 |
| Days | 365 |
| Hours per day | 24 |
| Expected daily city demand | 2,000 |
| Expected annual city demand | 730,000 |
| Annual replications | {N_REPLICATIONS} |
| Baseline seed | {BASELINE_SEED} |
| Root seed | {ROOT_SEED} |

The grid geometry, polygons, centroids and adjacency are inherited from
`code.py`. The scenario overrides only the archetype labels with a non-uniform,
interleaved scenario map. No equal archetypes share a rook edge.

| Archetype | Cells | Share |
|---|---:|---:|
{spatial_rows}

## 2. Global B-v2 and service strengths

Global matrix: `{B_MATRIX_PATH.name}`. Its semantic SHA-256 is
`{p['b_matrix_semantic_sha256']}`. The 8 x 43 raw matrix is centered and
normalized once by the base loader. Every service matrix B_g is obtained by
exact row selection.

| Service | M_ST |
|---|---:|
{mst_rows}

For area i, day d, service g and hour h, the systematic composition is

$$
\chi^{{B,C_h}}_{{i,d,g,h}}
=\frac{{\lambda^0_{{i,d,g,h}}\exp(\eta_{{i,d,g,h}})}}
{{\sum_r\lambda^0_{{i,d,r,h}}\exp(\eta_{{i,d,r,h}})}}.
$$

This normalization preserves total expected demand inside every
area-day-hour cell.

## 3. Hourly Activity C_h

| Parameter | Value |
|---|---:|
| Spatial scope | one independent chain per area; each episode is local |
| p01 | {CH_P01:.12f} = 1/18 |
| p10 | {CH_P10:.12f} = 1/6 |
| Stationary active probability per area | {CH_STATIONARY_ACTIVE:.12f} = 1/4 |
| Expected active episode | 6 hours |
| Expected inactive interval | 18 hours |
| Selected features | 3 per episode |
| Eligible pool | P, B, V, T, R, 1-H, I, E |
| Excluded from episode draw | none |
| Amplitude | Normal(0, 0.35^2), clipped to [-{CH_AMPLITUDE_CLIP:g}, +{CH_AMPLITUDE_CLIP:g}] |
| Feature/amplitude scope | fixed for the complete episode |

All eight features are eligible as episodic relevance drivers. The static
area feature values themselves do not change. An episode affects one area,
although episodes in different areas can overlap. C_h changes service
composition and does not multiply citywide volume.

## 4. Persistent citywide U2

| Parameter | Value |
|---|---:|
| Volatility p_low_to_high | {U_P_LH} |
| Volatility p_high_to_low | {U_P_HL} |
| CV low | {CV_U_LOW} |
| CV high | {CV_U_HIGH} |
| Gamma shape low | {K_U_LOW:.6f} |
| Gamma shape high | {K_U_HIGH:.6f} |
| Gaussian AR(1) rho | {RHO_U} |

For volatility state S_d,

$$
U_d=F^{{-1}}_{{\Gamma(k_{{S_d}},k_{{S_d}})}}(\Phi(Z_d)),
\qquad Z_d=\rho_U Z_{{d-1}}+\sqrt{{1-\rho_U^2}}\epsilon_d.
$$

Both Gamma states have conditional mean one. U_d is the only explicit
citywide residual-volume multiplier in the model.

## 5. Persistent area multiplier V_i,d

| Archetype | CV | Gamma shape k=1/CV2 |
|---|---:|---:|
{v_rows}

The persistence parameter is `rho_V={RHO_V}`. Let omega_i,d be the baseline
expected area share on day d. The model uses exact normalization:

$$
V_{{i,d}}=\frac{{V^{{raw}}_{{i,d}}}}
{{\sum_j\omega_{{j,d}}V^{{raw}}_{{j,d}}}},
\qquad
\sum_i\omega_{{i,d}}V_{{i,d}}=1.
$$

Thus V redistributes demand among areas but cannot change the expected
citywide daily total. Partial normalization and its Monte Carlo correction are
removed.

## 6. Final intensity and sampling

$$
\lambda^*_{{i,d,g,h}}
=L^0_{{i,d,h}}\chi^{{B,C_h}}_{{i,d,g,h}}U_dV_{{i,d}}.
$$

$$
N_d\sim\operatorname{{Poisson}}(\Lambda_d^*),
\qquad
\mathbf X_d\mid N_d\sim\operatorname{{Multinomial}}(N_d,\mathbf p_d).
$$

No annual path normalization, truncated Poisson or Negative-Binomial
replacement is used.

## 7. Paired ablations

| Condition | Definition |
|---|---|
{condition_rows}

All four conditions share the same B-v2/C_h realization and paired sampling
seeds. A-C and B-D have identical daily expected totals because exact-normalized
V changes spatial allocation only.
"""


def write_registry() -> None:
    REGISTRY_PATH.write_text(render_registry(), encoding="utf-8")


def ensure_registry_current() -> None:
    if not B_MATRIX_PATH.is_file():
        raise RuntimeError("parameter.json is missing.")
    configured = json.loads(B_MATRIX_PATH.read_text(encoding="utf-8"))
    if configured.get("B_shape") != [8, 43]:
        raise RuntimeError("Expected one 8 x 43 B-v2 matrix.")
    expected = configured["final_model"]["scenario"]
    if configured != _PARAMETER_DOCUMENT:
        raise RuntimeError("Parameter file changed after the configuration was loaded.")
    if expected["annual_target"] != ANNUAL_TARGET:
        raise RuntimeError("Annual target differs from parameter file.")
    if expected["amplitude_clip"] != CH_AMPLITUDE_CLIP:
        raise RuntimeError("Activity amplitude bound differs from parameter file.")
    if expected["archetype_counts"] != dict(ARCHETYPE_COUNTS):
        raise RuntimeError("Archetype counts differ from parameter file.")
    if expected["archetype_layout"] != [list(row) for row in GRID_ARCHETYPE_LAYOUT]:
        raise RuntimeError("Archetype layout differs from parameter file.")
    if expected["activity_power_mean_p"] != _FROZEN_BASE.POWER_P:
        raise RuntimeError("Power-mean exponent differs from parameter file.")
    if expected["activity_contrast_max_min"] != _FROZEN_BASE.ACTIVITY_CONTRAST_TARGET:
        raise RuntimeError("Activity contrast differs from parameter file.")
    if expected["mean_normalized_service_entropy"] != _FROZEN_BASE.TARGET_MEAN_ENTROPY:
        raise RuntimeError("Entropy target differs from parameter file.")
    if expected["m_st_by_service"] != dict(M_ST_BY_SERVICE):
        raise RuntimeError("Service interaction strengths differ from parameter file.")
    if expected["ch_p01"] != CH_P01 or expected["ch_p10"] != CH_P10:
        raise RuntimeError("C_h transition probabilities differ from parameter file.")
    if expected["ch_spatial_scope"] != CH_SPATIAL_SCOPE:
        raise RuntimeError("C_h spatial scope differs from parameter file.")
    if expected["ch_features_per_episode"] != CH_FEATURES_PER_EPISODE:
        raise RuntimeError("C_h feature count differs from parameter file.")
    if expected["ch_eligible_features"] != list(CH_DYNAMIC_FEATURES):
        raise RuntimeError("C_h eligible features differ from parameter file.")
    if expected["ch_amplitude_draw_sd"] != CH_AMPLITUDE_SD:
        raise RuntimeError("C_h amplitude SD differs from parameter file.")
    if expected["u_ar1_rho"] != RHO_U or expected["v_ar1_rho"] != RHO_V:
        raise RuntimeError("Persistence parameters differ from parameter file.")
    if expected["v_cv_by_archetype"] != dict(CV_V_BY_ARCHETYPE):
        raise RuntimeError("V archetype CVs differ from parameter file.")
    if expected["archetype_feature_means"] != _FROZEN_BASE.ARCHETYPE_MEANS:
        raise RuntimeError("Archetype feature means differ from parameter file.")
    embedded = {
        "archetype_land_means": {
            name: values.tolist() for name, values in _FROZEN_BASE.LAND_MEANS.items()
        },
        "beta_concentration": _FROZEN_BASE.BETA_CONCENTRATION,
        "land_dirichlet_concentration": _FROZEN_BASE.LAND_CONCENTRATION,
        "environment_weights_crop_forest_water": _FROZEN_BASE.ENV_WEIGHTS.tolist(),
        "service_driver_weights": {
            service: [
                {"driver": driver, "weight": weight} for driver, weight in specs
            ]
            for service, specs in _FROZEN_BASE.SERVICE_DRIVER_SPECS.items()
        },
        "baseline_temporal_raw": {
            "hourly": {name: values.tolist() for name, values in _FROZEN_BASE.HOURLY_RAW.items()},
            "weekday": {name: values.tolist() for name, values in _FROZEN_BASE.WEEKDAY_RAW.items()},
            "monthly": {name: values.tolist() for name, values in _FROZEN_BASE.MONTHLY_RAW.items()},
        },
        "request_marks": {
            "priority": _FROZEN_BASE.PRIORITY,
            "service_duration_mean_minutes": _FROZEN_BASE.SERVICE_MEAN_MIN,
            "service_duration_cv": _FROZEN_BASE.SERVICE_CV,
            "deadline_minutes_range": {
                name: list(values) for name, values in _FROZEN_BASE.DEADLINE_RANGE.items()
            },
            "required_success_probability_range": {
                name: list(values) for name, values in _FROZEN_BASE.SERVICE_SUCCESS_RANGE.items()
            },
        },
    }
    for name, actual in embedded.items():
        if expected[name] != actual:
            raise RuntimeError(f"Embedded baseline {name} differs from parameter file.")
    if _FROZEN_BASE.TARGET_ANNUAL_MEAN != ANNUAL_TARGET:
        raise RuntimeError("Embedded baseline annual target differs from parameter file.")
    if expected["grid"] != "8 x 8, 15 km2 per cell":
        raise RuntimeError("Grid specification differs from the model.")


def load_scenario_base():
    base = _FROZEN_BASE
    base.B_MATRIX_PATH = B_MATRIX_PATH
    base.M_ST_BY_SERVICE = dict(M_ST_BY_SERVICE)
    base.GRID_ARCHETYPE_LAYOUT = GRID_ARCHETYPE_LAYOUT
    if base.N_AREAS != 64 or (base.GRID_ROWS, base.GRID_COLS) != (8, 8):
        raise RuntimeError("The model requires the current 8 x 8, 64-area base grid.")
    if not math.isclose(base.CELL_AREA_KM2, 15.0, abs_tol=1e-12):
        raise RuntimeError("The model requires 15 km2 per spatial cell.")
    if list(base.SERVICES) != list(M_ST_BY_SERVICE):
        raise RuntimeError("M_ST service order does not match the base model.")
    actual_counts = OrderedDict(
        (name, sum(cell == name for row in base.GRID_ARCHETYPE_LAYOUT for cell in row))
        for name in base.ARCHETYPES
    )
    if actual_counts != ARCHETYPE_COUNTS:
        raise RuntimeError(f"archetype counts are invalid: {actual_counts}.")
    equal_rook_pairs = 0
    for row in range(base.GRID_ROWS):
        for col in range(base.GRID_COLS):
            current = base.GRID_ARCHETYPE_LAYOUT[row][col]
            if row + 1 < base.GRID_ROWS:
                equal_rook_pairs += int(current == base.GRID_ARCHETYPE_LAYOUT[row + 1][col])
            if col + 1 < base.GRID_COLS:
                equal_rook_pairs += int(current == base.GRID_ARCHETYPE_LAYOUT[row][col + 1])
    if equal_rook_pairs:
        raise RuntimeError(f"map has {equal_rook_pairs} equal-archetype rook pairs.")
    return base


def prepare_baseline() -> dict[str, Any]:
    base = load_scenario_base()
    dates = pd.date_range(base.START_DATE, periods=base.N_DAYS, freq="D")
    rng = np.random.default_rng(BASELINE_SEED)
    areas = base.generate_areas(rng)
    spatial_audit = base.validate_spatial_grid(areas)
    areas = base.compute_scores(areas)
    areas, pi, baseline_metadata = base.add_activity_and_service_mix(areas)
    baseline_lam, _tau, _temporal, kappa = base.build_baseline_intensity(
        areas, pi, dates
    )
    baseline_total = baseline_lam.sum(axis=2, keepdims=True)
    baseline_area_service = baseline_lam.sum(axis=3)
    baseline_area_daily = baseline_area_service.sum(axis=2)
    baseline_daily = baseline_area_daily.sum(axis=1)
    baseline_weights = baseline_area_daily / baseline_daily[:, None]
    contribution_shares = base.driver_contribution_shares(areas)
    feature_matrix, feature_metadata = base.load_feature_dynamic_matrix(dates)
    if feature_metadata.get("source_file") != B_MATRIX_PATH.name:
        raise RuntimeError("The base did not load B-v2.")
    regular_response = v5.feature_temporal_response(feature_matrix, dates)
    service_feature_indices = np.asarray(
        [base.SERVICE_FEATURE_ROW_INDICES[s] for s in base.SERVICES], dtype=int
    )
    delta_st = np.log(
        np.asarray([M_ST_BY_SERVICE[s] for s in base.SERVICES], dtype=float)
    )
    zeros = np.zeros((base.N_DAYS, len(base.FEATURE_ORDER)), dtype=float)
    no_b_lam, _chi, _eta = v5.build_systematic_intensity(
        baseline_lam,
        baseline_total,
        contribution_shares,
        regular_response,
        zeros,
        service_feature_indices,
        delta_st,
        regular_on=False,
        activity_on=False,
    )
    b_lam, _chi, _eta = v5.build_systematic_intensity(
        baseline_lam,
        baseline_total,
        contribution_shares,
        regular_response,
        zeros,
        service_feature_indices,
        delta_st,
        regular_on=True,
        activity_on=False,
    )
    b_metric = v5.composition_contrast_metrics(no_b_lam, b_lam, "B_v2", 0)
    if abs(float(baseline_daily.sum()) - ANNUAL_TARGET) > 1e-6:
        raise RuntimeError("Baseline annual expected total changed unexpectedly.")
    return {
        "base": base,
        "dates": dates,
        "areas": areas,
        "spatial_audit": spatial_audit,
        "baseline_metadata": baseline_metadata,
        "feature_metadata": feature_metadata,
        "kappa": kappa,
        "baseline_lam": baseline_lam,
        "baseline_total": baseline_total,
        "baseline_area_service": baseline_area_service,
        "baseline_daily": baseline_daily,
        "baseline_weights": baseline_weights,
        "contribution_shares": contribution_shares,
        "regular_response": regular_response,
        "service_feature_indices": service_feature_indices,
        "delta_st": delta_st,
        "no_b_lam": no_b_lam,
        "b_lam": b_lam,
        "b_metric": b_metric,
    }


def generate_ch(state: dict[str, Any], replication: int) -> dict[str, np.ndarray]:
    base = state["base"]
    feature_names = list(base.FEATURE_ORDER)
    dynamic_ids = np.asarray([feature_names.index(x) for x in CH_DYNAMIC_FEATURES])
    n_steps = base.N_DAYS * 24
    n_areas = len(state["areas"])
    n_features = len(feature_names)
    state_rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 101])
    )
    selection_rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 102])
    )
    amplitude_rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 103])
    )
    path = np.empty((n_steps, n_areas), dtype=bool)
    path[0] = state_rng.random(n_areas) < CH_STATIONARY_ACTIVE
    transition_draws = state_rng.random((n_steps - 1, n_areas))
    for step in range(1, n_steps):
        previous = path[step - 1]
        path[step] = np.where(
            previous,
            transition_draws[step - 1] >= CH_P10,
            transition_draws[step - 1] < CH_P01,
        )

    selected = np.zeros((n_steps, n_areas, n_features), dtype=bool)
    amplitude = np.zeros((n_steps, n_areas, n_features), dtype=float)
    episode_id = np.full((n_steps, n_areas), -1, dtype=np.int32)
    lengths: list[int] = []
    current_episode = 0
    for area in range(n_areas):
        edges = np.diff(np.r_[False, path[:, area], False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        for start, end in zip(starts, ends):
            ids = np.sort(
                selection_rng.choice(
                    dynamic_ids, size=CH_FEATURES_PER_EPISODE, replace=False
                )
            )
            values = np.clip(
                amplitude_rng.normal(
                    CH_AMPLITUDE_MEAN, CH_AMPLITUDE_SD,
                    size=CH_FEATURES_PER_EPISODE,
                ),
                -CH_AMPLITUDE_CLIP,
                CH_AMPLITUDE_CLIP,
            )
            selected[start:end, area, ids] = True
            amplitude[start:end, area, ids] = values
            episode_id[start:end, area] = current_episode
            current_episode += 1
            lengths.append(int(end - start))

    delta = (selected * amplitude).reshape(
        base.N_DAYS, 24, n_areas, n_features
    ).transpose(0, 2, 3, 1)
    return {
        "state": path.reshape(base.N_DAYS, 24, n_areas).transpose(0, 2, 1),
        "selected": selected.reshape(base.N_DAYS, 24, n_areas, n_features).transpose(0, 2, 1, 3),
        "amplitude": amplitude.reshape(base.N_DAYS, 24, n_areas, n_features).transpose(0, 2, 1, 3),
        "delta": delta,
        "episode_id": episode_id.reshape(base.N_DAYS, 24, n_areas).transpose(0, 2, 1),
        "episode_lengths": np.asarray(lengths, dtype=int),
    }


def build_systematic_intensity(
    state: dict[str, Any], activity_delta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    feature_response = state["regular_response"][:, None, :, :] + activity_delta
    shape = np.zeros_like(state["baseline_lam"])
    for service, feature_ids in enumerate(state["service_feature_indices"]):
        for slot, feature_id in enumerate(feature_ids):
            shape[:, :, service, :] += (
                state["contribution_shares"][None, :, service, slot, None]
                * feature_response[:, :, feature_id, :]
            )
    eta = shape * state["delta_st"][None, None, :, None]
    max_abs_eta = float(np.max(np.abs(eta)))
    if max_abs_eta > MAX_ABS_ETA_HARD:
        raise RuntimeError(f"eta exceeded the hard guardrail: {max_abs_eta}.")
    tilted = state["baseline_lam"] * np.exp(eta)
    chi = tilted / tilted.sum(axis=2, keepdims=True)
    lam = state["baseline_total"] * chi
    simplex_error = float(np.max(np.abs(chi.sum(axis=2) - 1.0)))
    conservation_error = float(
        np.max(np.abs(lam.sum(axis=2, keepdims=True) - state["baseline_total"]))
    )
    if simplex_error > COMPOSITION_TOL:
        raise RuntimeError(f"composition simplex failed: {simplex_error}.")
    if conservation_error > CONSERVATION_TOL:
        raise RuntimeError(f"area-time conservation failed: {conservation_error}.")
    return lam, lam.sum(axis=3), max_abs_eta


def generate_u(n_days: int, replication: int) -> tuple[np.ndarray, np.ndarray]:
    volatility_state = v5.binary_markov_path(
        n_days,
        U_P_LH,
        U_P_HL,
        np.random.default_rng(np.random.SeedSequence([ROOT_SEED, replication, 201])),
    )
    innovations = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 202])
    ).normal(size=n_days)
    z = v5.ar1_from_innovations(innovations, RHO_U)
    shape = np.where(volatility_state == 1, K_U_HIGH, K_U_LOW)
    return volatility_state, v5.gamma_quantile_from_z(z, shape)


def generate_v_exact(
    state: dict[str, Any], replication: int
) -> tuple[np.ndarray, np.ndarray, float]:
    n_areas = len(state["areas"])
    innovations = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 301])
    ).normal(size=(n_areas, state["base"].N_DAYS))
    z = v5.ar1_from_innovations(innovations, RHO_V)
    shapes = np.asarray(
        [K_V_BY_ARCHETYPE[x] for x in state["areas"]["area_type"]], dtype=float
    )
    raw = v5.gamma_quantile_from_z(z, shapes[:, None]).T
    denominator = np.sum(state["baseline_weights"] * raw, axis=1)
    value = raw / denominator[:, None]
    aggregate = np.sum(state["baseline_weights"] * value, axis=1)
    error = float(np.max(np.abs(aggregate - 1.0)))
    if error > V_NORMALIZATION_TOL:
        raise RuntimeError(f"Exact V normalization failed: {error}.")
    return raw, value, error


def weekly_sum(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values)
    n_weeks = x.shape[0] // 7
    return x[: n_weeks * 7].reshape((n_weeks, 7) + x.shape[1:]).sum(axis=1)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) == 0.0 or np.std(y[valid]) == 0.0:
        return float("nan")
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def ch_active_tvd_pp(
    state: dict[str, Any], systematic_lam: np.ndarray, active: np.ndarray
) -> float:
    """Baseline-demand-weighted composition change in active area-hours only."""
    total = state["baseline_total"]
    baseline_mix = state["b_lam"] / total
    active_mix = systematic_lam / total
    tvd_pp = 50.0 * np.abs(active_mix - baseline_mix).sum(axis=2)
    weights = total[:, :, 0, :]
    active_weights = weights[active]
    return float(np.dot(tvd_pp[active], active_weights) / active_weights.sum())


def sample_area_service(
    mu: np.ndarray, replication: int
) -> tuple[np.ndarray, np.ndarray]:
    return v5.sample_daily_area_service_counts(
        mu,
        np.random.default_rng(np.random.SeedSequence([ROOT_SEED, replication, 701])),
        np.random.default_rng(np.random.SeedSequence([ROOT_SEED, replication, 702])),
    )


def annual_marginal_metrics(
    state: dict[str, Any],
    replication: int,
    systematic_lam: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    oracle_as: np.ndarray,
    daily_total: np.ndarray,
) -> dict[str, Any]:
    """Reproduce the legacy annual marginal checks for the full model."""
    expected_class = oracle_as.sum(axis=(0, 1))
    expected_area = oracle_as.sum(axis=(0, 2))
    daily_hour_mu = np.einsum(
        "digh,d,di->dh", systematic_lam, u, v, optimize=True
    )
    allocation_rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 703])
    )
    realized_class = np.zeros(len(state["base"].SERVICES), dtype=np.int64)
    realized_area = np.zeros(len(state["areas"]), dtype=np.int64)
    realized_hour = np.zeros(24, dtype=np.int64)
    for day_index, n_requests in enumerate(daily_total):
        n_requests = int(n_requests)
        if n_requests:
            weights = (
                systematic_lam[day_index]
                * v[day_index, :, None, None]
            )
            counts = allocation_rng.multinomial(
                n_requests, weights.reshape(-1) / weights.sum()
            ).reshape(weights.shape)
            realized_class += counts.sum(axis=(0, 2))
            realized_area += counts.sum(axis=(1, 2))
            realized_hour += counts.sum(axis=(0, 1))

    def normalized(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return values / values.sum()

    expected_total = float(oracle_as.sum())
    realized_total = int(daily_total.sum())
    target_class = normalized(expected_class)
    target_area = normalized(expected_area)
    target_hour = normalized(daily_hour_mu.sum(axis=0))
    class_share = normalized(realized_class)
    area_share = normalized(realized_area)
    hour_share = normalized(realized_hour)
    return {
        "replication": replication,
        "annual_expected_total": expected_total,
        "annual_total": realized_total,
        "annual_relative_error": abs(realized_total - ANNUAL_TARGET) / ANNUAL_TARGET,
        "annual_sampling_relative_error": abs(realized_total - expected_total) / expected_total,
        "class_share_mae": float(np.mean(np.abs(class_share - target_class))),
        "area_share_mae": float(np.mean(np.abs(area_share - target_area))),
        "hour_share_mae": float(np.mean(np.abs(hour_share - target_hour))),
        "area_rank_spearman": state["base"].spearman_correlation(
            realized_area, target_area
        ),
    }


def daily_moment_validation(
    state: dict[str, Any], replications: int = DAILY_MOMENT_REPLICATIONS
) -> pd.DataFrame:
    """Validate all 365 daily means and variances over 1,000 draws."""
    baseline_daily = np.asarray(state["baseline_daily"], dtype=float)
    draws = np.empty((replications, len(baseline_daily)), dtype=np.int64)
    for replication in range(1, replications + 1):
        _volatility_state, u = generate_u(len(baseline_daily), replication)
        conditional_mean = baseline_daily * u
        total_rng = np.random.default_rng(
            np.random.SeedSequence([ROOT_SEED, replication, 701])
        )
        draws[replication - 1] = total_rng.poisson(conditional_mean)
        if replication % 100 == 0 or replication == replications:
            print(
                f"[daily moments] completed replication "
                f"{replication}/{replications}",
                flush=True,
            )

    stationary_high = U_P_LH / (U_P_LH + U_P_HL)
    variance_u = (
        (1.0 - stationary_high) * CV_U_LOW**2
        + stationary_high * CV_U_HIGH**2
    )
    theoretical_mean = baseline_daily
    theoretical_variance = baseline_daily + baseline_daily**2 * variance_u
    empirical_mean = draws.mean(axis=0)
    empirical_variance = draws.var(axis=0, ddof=1)
    return pd.DataFrame(
        {
            "day_index": np.arange(1, len(baseline_daily) + 1),
            "theoretical_mean": theoretical_mean,
            "empirical_mean": empirical_mean,
            "theoretical_variance": theoretical_variance,
            "empirical_variance": empirical_variance,
            "mean_relative_error": np.abs(empirical_mean - theoretical_mean)
            / theoretical_mean,
            "variance_relative_error": np.abs(
                empirical_variance - theoretical_variance
            )
            / theoretical_variance,
        }
    )


def write_monte_carlo_paper_protocol(
    daily_detail: pd.DataFrame, annual_detail: pd.DataFrame
) -> dict[str, Any]:
    """Write the two legacy-style Monte Carlo checks using the model."""
    MONTE_CARLO_DIR.mkdir(parents=True, exist_ok=True)
    daily_detail.to_csv(
        MONTE_CARLO_DIR / "monte_carlo_daily_moments.csv", index=False
    )
    annual_detail.to_csv(
        MONTE_CARLO_DIR / "monte_carlo_annual_metrics.csv", index=False
    )
    summary = {
        "protocol": "legacy paper checks evaluated under the stochastic model",
        "daily_moment_reference": (
            "exact marginal mean and variance under stationary two-regime U; "
            "C_h and exact-normalized V preserve citywide daily intensity"
        ),
        "annual_marginal_reference": "replication-specific conditional BC_PLUS_UV margins",
        "rep_daily": int(DAILY_MOMENT_REPLICATIONS),
        "rep_annual": int(len(annual_detail)),
        "median_daily_mean_relative_error": float(
            daily_detail["mean_relative_error"].median()
        ),
        "median_daily_variance_relative_error": float(
            daily_detail["variance_relative_error"].median()
        ),
        "p95_daily_mean_relative_error": float(
            daily_detail["mean_relative_error"].quantile(0.95)
        ),
        "p95_daily_variance_relative_error": float(
            daily_detail["variance_relative_error"].quantile(0.95)
        ),
        "median_annual_relative_error": float(
            annual_detail["annual_relative_error"].median()
        ),
        "median_annual_sampling_relative_error": float(
            annual_detail["annual_sampling_relative_error"].median()
        ),
        "median_class_share_mae": float(
            annual_detail["class_share_mae"].median()
        ),
        "median_area_share_mae": float(
            annual_detail["area_share_mae"].median()
        ),
        "median_hour_share_mae": float(
            annual_detail["hour_share_mae"].median()
        ),
        "median_area_rank_spearman": float(
            annual_detail["area_rank_spearman"].median()
        ),
    }
    (MONTE_CARLO_DIR / "monte_carlo_summary.json").write_text(
        json.dumps(jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([summary]).to_csv(
        MONTE_CARLO_DIR / "monte_carlo_summary.csv", index=False
    )

    for x_column, y_column, title, filename in (
        (
            "theoretical_mean",
            "empirical_mean",
            "Monte Carlo verification of daily mean",
            "monte_carlo_daily_mean.png",
        ),
        (
            "theoretical_variance",
            "empirical_variance",
            "Monte Carlo verification of daily variance",
            "monte_carlo_daily_variance.png",
        ),
    ):
        fig, ax = plt.subplots(figsize=(6.0, 5.2))
        x = daily_detail[x_column].to_numpy(dtype=float)
        y = daily_detail[y_column].to_numpy(dtype=float)
        lower = float(min(x.min(), y.min()))
        upper = float(max(x.max(), y.max()))
        ax.scatter(x, y, s=12, alpha=0.65)
        ax.plot([lower, upper], [lower, upper], "--", color="#111827", lw=1.0)
        ax.set_xlabel(x_column.replace("_", " ").title())
        ax.set_ylabel(y_column.replace("_", " ").title())
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(MONTE_CARLO_DIR / filename, dpi=180)
        plt.close(fig)
    return summary


def v_visibility(
    counts_area: np.ndarray, pre_v_area: np.ndarray, oracle_area: np.ndarray
) -> dict[str, float]:
    latent_daily = oracle_area / pre_v_area - 1.0
    observed_daily = counts_area / pre_v_area - 1.0
    pre_week = weekly_sum(pre_v_area)
    oracle_week = weekly_sum(oracle_area)
    count_week = weekly_sum(counts_area)
    return {
        "daily_latent_realized_v_corr": safe_corr(latent_daily, observed_daily),
        "weekly_latent_realized_v_corr": safe_corr(
            oracle_week / pre_week - 1.0, count_week / pre_week - 1.0
        ),
    }


def spatial_reallocation_tvd_pp(
    pre_v_area: np.ndarray, post_v_area: np.ndarray
) -> np.ndarray:
    """Daily TVD in percentage points between conditional area shares."""
    before = np.asarray(pre_v_area, dtype=float)
    after = np.asarray(post_v_area, dtype=float)
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("Spatial TVD requires matching day-by-area arrays.")
    before_total = before.sum(axis=1)
    after_total = after.sum(axis=1)
    if np.any(before_total <= 0) or np.any(after_total <= 0):
        raise ValueError("Spatial TVD requires positive daily citywide means.")
    before_share = before / before_total[:, None]
    after_share = after / after_total[:, None]
    tvd = 50.0 * np.abs(after_share - before_share).sum(axis=1)
    if np.any(tvd > 100.0 + 1e-9):
        raise RuntimeError("Spatial TVD exceeded 100 percentage points.")
    return tvd


def paired_ablation_effects(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize within-replication differences, not marginal quantiles."""
    comparisons = (
        ("ADD_U_TO_REFERENCE", "BC_PLUS_U", "REFERENCE_BC", "systematic_residual_corr_mean"),
        ("ADD_U_WITH_V", "BC_PLUS_UV", "BC_PLUS_V", "systematic_residual_corr_mean"),
        ("ADD_V_TO_REFERENCE", "BC_PLUS_V", "REFERENCE_BC", "v_spatial_tvd_mean_pp"),
        ("ADD_V_WITH_U", "BC_PLUS_UV", "BC_PLUS_U", "v_spatial_tvd_mean_pp"),
    )
    results = []
    for name, treated, control, metric in comparisons:
        wide = frame.pivot(index="replication", columns="condition", values=metric)
        delta = (wide[treated] - wide[control]).dropna().to_numpy(dtype=float)
        if not len(delta):
            raise RuntimeError(f"No paired values for {name}.")
        results.append({
            "contrast": name, "treated": treated, "control": control,
            "metric": metric, "replications": len(delta),
            "mean": float(np.mean(delta)),
            "p025": float(np.quantile(delta, 0.025)),
            "p975": float(np.quantile(delta, 0.975)),
        })
    return pd.DataFrame(results)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "annual_expected_ratio",
        "annual_realized_ratio",
        "annual_realized_deviation_pct",
        "systematic_residual_corr_mean",
        "oracle_residual_corr_mean",
        "daily_latent_realized_v_corr",
        "weekly_latent_realized_v_corr",
        "ch_active_fraction",
        "ch_episode_count_per_area",
        "ch_mean_episode_hours",
        "ch_tvd_vs_regular_b_pp",
        "ch_active_tvd_vs_regular_b_pp",
        "max_abs_eta",
        "v_normalization_error",
        "v_spatial_tvd_mean_pp",
        "v_spatial_tvd_p95_day_pp",
    ]
    rows = []
    for condition, group in frame.groupby("condition", sort=False):
        row: dict[str, Any] = {
            "condition": condition,
            "description": CONDITIONS[condition],
            "replications": len(group),
        }
        for column in numeric:
            values = group[column].dropna().to_numpy(dtype=float)
            if len(values):
                row[f"{column}_mean"] = float(np.mean(values))
                row[f"{column}_p025"] = float(np.quantile(values, 0.025))
                row[f"{column}_p975"] = float(np.quantile(values, 0.975))
            else:
                row[f"{column}_mean"] = float("nan")
                row[f"{column}_p025"] = float("nan")
                row[f"{column}_p975"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def run_replication(
    state: dict[str, Any], replication: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    activity = generate_ch(state, replication)
    systematic_lam, systematic_as, max_eta = build_systematic_intensity(
        state, activity["delta"]
    )
    _u_state, u = generate_u(state["base"].N_DAYS, replication)
    _raw_v, v, v_error = generate_v_exact(state, replication)
    ones_u = np.ones(state["base"].N_DAYS)
    ones_v = np.ones((state["base"].N_DAYS, len(state["areas"])))
    condition_values = {
        "REFERENCE_BC": (ones_u, ones_v),
        "BC_PLUS_U": (u, ones_v),
        "BC_PLUS_V": (ones_u, v),
        "BC_PLUS_UV": (u, v),
    }
    ch_metric = v5.composition_contrast_metrics(
        state["b_lam"], systematic_lam, "C_h_increment", replication
    )
    active_ch_tvd = ch_active_tvd_pp(state, systematic_lam, activity["state"])
    active_fraction = float(np.mean(activity["state"]))
    mean_episode = (
        float(np.mean(activity["episode_lengths"]))
        if len(activity["episode_lengths"])
        else 0.0
    )
    rows = []
    representative_conditions: dict[str, Any] = {}
    paper_annual_metrics: dict[str, Any] | None = None
    for condition, (u_value, v_value) in condition_values.items():
        pre_v_as = systematic_as * u_value[:, None, None]
        oracle_as = pre_v_as * v_value[:, :, None]
        pre_v_daily = pre_v_as.sum(axis=(1, 2))
        oracle_daily = oracle_as.sum(axis=(1, 2))
        daily_spatial_tvd = spatial_reallocation_tvd_pp(
            pre_v_as.sum(axis=2), oracle_as.sum(axis=2)
        )
        expected_v_error = float(
            np.max(np.abs(oracle_daily - pre_v_daily))
        ) if condition in {"BC_PLUS_V", "BC_PLUS_UV"} else 0.0
        if expected_v_error > CONSERVATION_TOL:
            raise RuntimeError(
                f"V changed citywide daily expected demand in {condition}: "
                f"{expected_v_error}."
            )
        counts_as, daily_total = sample_area_service(oracle_as, replication)
        counts_service = counts_as.sum(axis=1)
        systematic_service = systematic_as.sum(axis=1)
        oracle_service = oracle_as.sum(axis=1)
        systematic_corr = v5.residual_correlation(
            counts_service, systematic_service
        )
        oracle_corr = v5.residual_correlation(counts_service, oracle_service)
        expected_total = float(oracle_daily.sum())
        realized_total = int(daily_total.sum())
        row = {
            "replication": replication,
            "condition": condition,
            "description": CONDITIONS[condition],
            "annual_expected_total": expected_total,
            "annual_realized_total": realized_total,
            "annual_expected_ratio": expected_total / ANNUAL_TARGET,
            "annual_realized_ratio": realized_total / ANNUAL_TARGET,
            "annual_realized_deviation_pct": 100.0 * (
                realized_total / ANNUAL_TARGET - 1.0
            ),
            "annual_within_10pct": float(
                abs(realized_total / ANNUAL_TARGET - 1.0) <= ANNUAL_BAND
            ),
            "systematic_residual_corr_mean": v5.offdiag_mean(systematic_corr),
            "oracle_residual_corr_mean": v5.offdiag_mean(oracle_corr),
            "ch_active_fraction": active_fraction,
            "ch_episode_count": int(len(activity["episode_lengths"])),
            "ch_episode_count_per_area": len(activity["episode_lengths"]) / len(state["areas"]),
            "ch_mean_episode_hours": mean_episode,
            "ch_tvd_vs_regular_b_pp": ch_metric["demand_weighted_mean_tvd_pp"],
            "ch_active_tvd_vs_regular_b_pp": active_ch_tvd,
            "max_abs_eta": max_eta,
            "v_normalization_error": v_error,
            "max_daily_citywide_v_leakage": expected_v_error,
            "v_spatial_tvd_mean_pp": float(np.mean(daily_spatial_tvd)),
            "v_spatial_tvd_p95_day_pp": float(np.quantile(daily_spatial_tvd, 0.95)),
        }
        if condition in {"BC_PLUS_V", "BC_PLUS_UV"}:
            row.update(
                v_visibility(
                    counts_as.sum(axis=2),
                    pre_v_as.sum(axis=2),
                    oracle_as.sum(axis=2),
                )
            )
        else:
            row["daily_latent_realized_v_corr"] = float("nan")
            row["weekly_latent_realized_v_corr"] = float("nan")
        if condition == "BC_PLUS_UV":
            paper_annual_metrics = annual_marginal_metrics(
                state,
                replication,
                systematic_lam,
                u_value,
                v_value,
                oracle_as,
                daily_total,
            )
        rows.append(row)
        representative_condition = {
            "expected_daily": oracle_daily,
            "realized_daily": daily_total,
            "systematic_corr": systematic_corr,
            "oracle_corr": oracle_corr,
        }
        if (
            replication == REPRESENTATIVE_REPLICATION
            and condition == "BC_PLUS_UV"
        ):
            # Only the representative BC_PLUS_UV run needs the large arrays used
            # to materialize request-level CSVs. Correlation summaries above
            # remain available for every Monte Carlo replication.
            representative_condition["counts_as"] = counts_as
            representative_condition["hourly_expected"] = (
                systematic_lam
                * u_value[:, None, None, None]
                * v_value[:, :, None, None]
            )
        representative_conditions[condition] = representative_condition
    representative = {
        "activity": activity,
        "u": u,
        "v": v,
        "conditions": representative_conditions,
        "paper_annual_metrics": paper_annual_metrics,
    }
    return rows, representative


def reconstruct_hourly_counts(
    daily_area_service: np.ndarray,
    hourly_expected: np.ndarray,
    replication: int = REPRESENTATIVE_REPLICATION,
) -> np.ndarray:
    """Allocate area-day-service counts across hours exactly."""
    counts = np.zeros(hourly_expected.shape, dtype=np.int32)
    rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, replication, 803])
    )
    for day_index in range(hourly_expected.shape[0]):
        for area_index in range(hourly_expected.shape[1]):
            for service_index in range(hourly_expected.shape[2]):
                n_requests = int(
                    daily_area_service[day_index, area_index, service_index]
                )
                if n_requests == 0:
                    continue
                weights = hourly_expected[day_index, area_index, service_index]
                total = float(weights.sum())
                if total <= 0.0:
                    raise RuntimeError("Positive count has no hourly probability mass.")
                counts[day_index, area_index, service_index] = rng.multinomial(
                    n_requests, weights / total
                )
    if not np.array_equal(counts.sum(axis=3), daily_area_service):
        raise RuntimeError("Hourly reconstruction did not preserve daily counts.")
    return counts


def _atomic_dataframe_csv(
    frame: pd.DataFrame, path: Path, *, index: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=index)
    os.replace(temporary, path)


def _request_rows_for_day(
    *,
    day_index: int,
    counts: np.ndarray,
    areas: pd.DataFrame,
    dates: pd.DatetimeIndex,
    services: list[str],
    base: Any,
    marks_rng: np.random.Generator,
    spatial_rng: np.random.Generator,
    first_request_number: int,
) -> Iterable[tuple[object, ...]]:
    flat_counts = counts[day_index].reshape(-1)
    cells = np.repeat(np.arange(flat_counts.size, dtype=np.int64), flat_counts)
    n_requests = len(cells)
    if not n_requests:
        return []

    n_services = len(services)
    area_indices = cells // (n_services * 24)
    remainder = cells % (n_services * 24)
    service_indices = remainder // 24
    hours = remainder % 24

    within_hour = marks_rng.uniform(0.0, 60.0, size=n_requests)
    durations = np.empty(n_requests, dtype=float)
    deadlines = np.empty(n_requests, dtype=np.int64)
    success = np.empty(n_requests, dtype=float)
    priorities = np.empty(n_requests, dtype=np.int64)
    service_names = np.asarray(services, dtype=object)[service_indices]
    for service_index, service in enumerate(services):
        mask = service_indices == service_index
        n_service = int(mask.sum())
        mean = base.SERVICE_MEAN_MIN[service]
        cv = base.SERVICE_CV[service]
        shape = 1.0 / (cv * cv)
        durations[mask] = marks_rng.gamma(
            shape=shape, scale=mean / shape, size=n_service
        )
        deadline_low, deadline_high = base.DEADLINE_RANGE[service]
        deadlines[mask] = marks_rng.integers(
            deadline_low, deadline_high + 1, size=n_service
        )
        success_low, success_high = base.SERVICE_SUCCESS_RANGE[service]
        success[mask] = marks_rng.uniform(
            success_low, success_high, size=n_service
        )
        priorities[mask] = base.PRIORITY[service]

    latitudes = spatial_rng.uniform(
        areas["latitude_min"].to_numpy(dtype=float)[area_indices],
        areas["latitude_max"].to_numpy(dtype=float)[area_indices],
    )
    longitudes = spatial_rng.uniform(
        areas["longitude_min"].to_numpy(dtype=float)[area_indices],
        areas["longitude_max"].to_numpy(dtype=float)[area_indices],
    )
    date = dates[day_index]
    arrivals_day = hours * 60.0 + within_hour
    arrivals_year = day_index * 1440.0 + arrivals_day
    area_ids = areas["area_id"].to_numpy(dtype=object)[area_indices]
    area_types = areas["area_type"].to_numpy(dtype=object)[area_indices]

    return (
        (
            f"R{first_request_number + offset:07d}",
            date.date().isoformat(),
            day_index + 1,
            int(date.month),
            date.day_name(),
            bool(date.dayofweek >= 5),
            area_ids[offset],
            area_types[offset],
            float(latitudes[offset]),
            float(longitudes[offset]),
            int(hours[offset]),
            float(arrivals_day[offset]),
            float(arrivals_year[offset]),
            service_names[offset],
            int(priorities[offset]),
            float(durations[offset]),
            int(deadlines[offset]),
            float(success[offset]),
        )
        for offset in range(n_requests)
    )


def _export_request_csv(
    state: dict[str, Any], counts: np.ndarray, destination: Path
) -> int:
    areas = state["areas"]
    dates = state["dates"]
    services = list(state["base"].SERVICES)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    marks_rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, REPRESENTATIVE_REPLICATION, 804])
    )
    spatial_rng = np.random.default_rng(
        np.random.SeedSequence([ROOT_SEED, REPRESENTATIVE_REPLICATION, 805])
    )
    request_number = 1
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(REQUEST_COLUMNS)
            for day_index in range(counts.shape[0]):
                writer.writerows(
                    _request_rows_for_day(
                        day_index=day_index,
                        counts=counts,
                        areas=areas,
                        dates=dates,
                        services=services,
                        base=state["base"],
                        marks_rng=marks_rng,
                        spatial_rng=spatial_rng,
                        first_request_number=request_number,
                    )
                )
                request_number += int(counts[day_index].sum())
                if (
                    day_index == 0
                    or (day_index + 1) % 50 == 0
                    or day_index == counts.shape[0] - 1
                ):
                    print(
                        f"[request export] completed day "
                        f"{day_index + 1}/{counts.shape[0]}",
                        flush=True,
                    )
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    realized_total = request_number - 1
    if realized_total != int(counts.sum()):
        raise RuntimeError("Request CSV total does not match the count tensor.")
    return realized_total


def _export_companion_csvs(
    state: dict[str, Any], counts: np.ndarray, expected: np.ndarray
) -> list[Path]:
    areas = state["areas"].copy()
    dates = state["dates"]
    services = list(state["base"].SERVICES)
    daily_realized = counts.sum(axis=(1, 2, 3))
    daily_expected = expected.sum(axis=(1, 2, 3))
    outputs: list[Path] = []

    daily_path = DATA_DIR / "daily_counts.csv"
    _atomic_dataframe_csv(
        pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "day_index": np.arange(1, len(dates) + 1),
                "expected_count": daily_expected,
                "realized_count": daily_realized,
                "daily_effect_mode": "persistent_u_exact_v",
            }
        ),
        daily_path,
    )
    outputs.append(daily_path)

    annual_area_service = counts.sum(axis=(0, 3))
    expected_area_service = expected.sum(axis=(0, 3))
    annual_area = annual_area_service.sum(axis=1)
    annual_service = annual_area_service.sum(axis=0)
    expected_service = expected_area_service.sum(axis=0)
    tables = {
        "area_counts.csv": pd.DataFrame(
            {"area_id": areas["area_id"], "request_count": annual_area}
        ),
        "class_counts.csv": pd.DataFrame(
            {"service_class": services, "request_count": annual_service}
        ),
        "hourly_counts.csv": pd.DataFrame(
            {
                "hour": np.arange(24),
                "request_count": counts.sum(axis=(0, 1, 2)),
            }
        ),
    }
    month_counts = pd.Series(daily_realized, index=dates).groupby(dates.month).sum()
    tables["monthly_counts.csv"] = pd.DataFrame(
        {"month": month_counts.index, "request_count": month_counts.to_numpy()}
    )
    tables["synthetic_urban_areas_lae_revised.csv"] = areas
    target_service_share = expected_service / expected_service.sum()
    realized_service_share = annual_service / annual_service.sum()
    tables["class_share_comparison.csv"] = pd.DataFrame(
        {
            "service": services,
            "target_share": target_service_share,
            "realized_share": realized_service_share,
            "absolute_error": np.abs(realized_service_share - target_service_share),
        }
    )
    for filename, frame in tables.items():
        path = DATA_DIR / filename
        _atomic_dataframe_csv(frame, path)
        outputs.append(path)

    pi_columns = {
        "Emergency": "pi_eme",
        "Public Safety": "pi_safe",
        "Inspection": "pi_ins",
        "Monitoring": "pi_mon",
        "Logistics": "pi_log",
        "Tourism": "pi_tour",
    }
    area_rows = []
    for area_index, area in areas.iterrows():
        expected_total = float(expected_area_service[area_index].sum())
        realized_total = int(annual_area_service[area_index].sum())
        for service_index, service in enumerate(services):
            target_share = float(
                expected_area_service[area_index, service_index] / expected_total
            )
            realized_share = float(
                annual_area_service[area_index, service_index] / realized_total
            )
            area_rows.append(
                {
                    "area_id": area["area_id"],
                    "service": service,
                    "baseline_static_pi": float(area[pi_columns[service]]),
                    "target_share": target_share,
                    "realized_share": realized_share,
                    "absolute_error": abs(realized_share - target_share),
                }
            )
    area_share_path = DATA_DIR / "area_class_share_comparison.csv"
    _atomic_dataframe_csv(pd.DataFrame(area_rows), area_share_path)
    outputs.append(area_share_path)
    return outputs


def export_representative_csvs(
    state: dict[str, Any],
    representative: dict[str, Any],
    destination: Path = DEFAULT_REQUEST_CSV,
) -> dict[str, Any]:
    """Export the representative BC_PLUS_UV realization and all companion CSVs."""
    full = representative["conditions"]["BC_PLUS_UV"]
    hourly_expected = np.asarray(full["hourly_expected"])
    counts = reconstruct_hourly_counts(
        np.asarray(full["counts_as"]),
        hourly_expected,
        REPRESENTATIVE_REPLICATION,
    )
    realized_total = _export_request_csv(state, counts, destination)
    companions = _export_companion_csvs(state, counts, hourly_expected)
    print(
        f"[request export] wrote {realized_total:,} requests to {destination}",
        flush=True,
    )
    return {
        "request_csv": str(destination.relative_to(ROOT)),
        "request_rows": realized_total,
        "companion_csvs": [str(path.relative_to(ROOT)) for path in companions],
    }


def make_figures(
    summary: pd.DataFrame,
    representative: dict[str, Any],
    dates: pd.DatetimeIndex,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    lengths = representative["activity"]["episode_lengths"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(0.5, max(6.5, float(lengths.max()) + 1.5), 1.0)
    ax.hist(lengths, bins=bins, color="#2563eb", edgecolor="white")
    ax.axvline(6.0, color="#111827", linestyle="--", label="Configured mean = 6 h")
    ax.set_xlabel("Active C_h episode length (hours)")
    ax.set_ylabel("Number of episodes")
    ax.set_title("Representative area-local episode lengths")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_ch_episode_lengths.png", dpi=180)
    plt.close(fig)

    full = representative["conditions"]["BC_PLUS_UV"]
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    ax.plot(dates, full["realized_daily"], lw=0.7, label="Realized")
    ax.plot(dates, full["expected_daily"], lw=1.0, label="Conditional expected")
    ax.set_ylabel("Requests per day")
    ax.set_title("full model: daily expected and realized citywide demand")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_full_daily_path.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 4.8), sharex=True, sharey=True, constrained_layout=True
    )
    matrices = [full["systematic_corr"], full["oracle_corr"]]
    titles = ["Residual after B-v2 + C_h", "Residual after conditioning on U and V"]
    image = None
    for ax, matrix, title in zip(axes, matrices, titles):
        image = ax.imshow(matrix, vmin=-1.0, vmax=1.0, cmap="coolwarm")
        ax.set_xticks(range(6), state_global["base"].SERVICES, rotation=35, ha="right")
        ax.set_yticks(range(6), state_global["base"].SERVICES)
        ax.set_title(title)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Pearson correlation",
        shrink=0.82,
        pad=0.03,
    )
    fig.suptitle("Representative full-model cross-service residual correlation")
    fig.savefig(FIGURE_DIR / "03_full_residual_correlation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(summary))
    values = summary["systematic_residual_corr_mean_mean"].to_numpy()
    ax.bar(x, values, color=["#6b7280", "#2563eb", "#059669", "#7c3aed"])
    ax.set_xticks(x, summary["condition"], rotation=20, ha="right")
    ax.set_ylabel("Mean off-diagonal correlation")
    ax.set_title("module ablation: systematic residual correlation")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_module_residual_correlation.png", dpi=180)
    plt.close(fig)


def make_paper_figures(
    state: dict[str, Any], representative: dict[str, Any],
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """Create every PDF referenced by the revised paper in one final run."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 7.0,
        "axes.titlesize": 7.7, "axes.labelsize": 7.0,
        "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
        "legend.fontsize": 6.2, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    })
    services = list(state["base"].SERVICES)
    archetypes = list(state["base"].ARCHETYPES)
    areas = state["areas"]
    full = representative["conditions"]["BC_PLUS_UV"]
    expected = np.asarray(full["hourly_expected"])
    counts = reconstruct_hourly_counts(
        np.asarray(full["counts_as"]), expected, REPRESENTATIVE_REPLICATION
    )
    outputs: list[str] = []

    def save_paper(fig: Any, filename: str) -> None:
        fig.savefig(PAPER_FIGURE_DIR / filename, facecolor="white")
        plt.close(fig)
        outputs.append(filename)

    # Show the actual georeferenced 8x8 cell boundaries, not only centroids.
    grid = np.empty((8, 8), dtype=float)
    for area in areas.itertuples():
        grid[int(area.grid_row) - 1, int(area.grid_col) - 1] = float(
            area.lae_activity_potential
        )
    west_to_east = areas.loc[areas["grid_row"] == 1].sort_values("grid_col")
    south_to_north = areas.loc[areas["grid_col"] == 1].sort_values("grid_row", ascending=False)
    lon_edges = np.r_[west_to_east["longitude_min"].to_numpy(),
                      west_to_east["longitude_max"].iloc[-1]]
    lat_edges = np.r_[south_to_north["latitude_min"].to_numpy(),
                      south_to_north["latitude_max"].iloc[-1]]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    mesh = ax.pcolormesh(
        lon_edges, lat_edges, np.flipud(grid), cmap="viridis",
        edgecolors="white", linewidth=0.35, shading="flat"
    )
    for area in areas.itertuples():
        scaled = (float(area.lae_activity_potential) - float(grid.min())) / float(
            grid.max() - grid.min()
        )
        red, green, blue, _ = plt.get_cmap("viridis")(scaled)
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ax.text(float(area.longitude), float(area.latitude), str(area.area_id),
                ha="center", va="center", fontsize=6.2,
                color="black" if luminance > 0.56 else "white")
    ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(mesh, ax=ax, pad=0.02, label=r"Activity potential $D_i$")
    fig.tight_layout()
    save_paper(fig, "fig_spatial_grid.pdf")

    service_hour = counts.sum(axis=(0, 1)).astype(float)
    hourly_factor = 24.0 * service_hour / service_hour.sum(axis=1, keepdims=True)
    colors = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"]
    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    for service_index, service in enumerate(services):
        ax.plot(range(24), hourly_factor[service_index], color=colors[service_index],
                lw=1.1, label=service)
    ax.axhline(1.0, color="0.45", ls=":", lw=0.6)
    ax.set(xlabel="Hour of day", ylabel="Within-service hourly factor",
           xlim=(0, 23))
    ax.set_xticks(range(0, 24, 3))
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.subplots_adjust(bottom=0.31)
    save_paper(fig, "fig_intraday_realized.pdf")

    service_counts = counts.sum(axis=(0, 1, 3)).astype(float)
    service_expected = expected.sum(axis=(0, 1, 3))
    area_counts = counts.sum(axis=(0, 2, 3)).astype(float)
    area_expected = expected.sum(axis=(0, 2, 3))
    types = areas["area_type"].to_numpy()
    archetype_counts = np.asarray([area_counts[types == x].sum() for x in archetypes])
    archetype_expected = np.asarray([area_expected[types == x].sum() for x in archetypes])
    cell_share = np.asarray([np.mean(types == x) for x in archetypes])
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.8))
    x = np.arange(6)
    axes[0].bar(x, 100 * service_counts / service_counts.sum(), color=colors,
                width=0.68, label="Realized demand")
    axes[0].plot(x, 100 * service_expected / service_expected.sum(), "k_",
                 ms=8, mew=1.0, label="Conditional share")
    axes[0].set_xticks(x, ["Emergency", "Public safety", "Inspection",
                            "Monitoring", "Logistics", "Tourism"], rotation=32, ha="right")
    axes[0].set(ylabel="Annual share (%)", title="(a) Services")
    axes[1].bar(x - 0.17, 100 * archetype_counts / archetype_counts.sum(),
                width=0.34, color="#4477AA", label="Demand share")
    axes[1].bar(x + 0.17, 100 * cell_share, width=0.34, color="0.72",
                label="Share of 64 cells")
    axes[1].plot(x - 0.17, 100 * archetype_expected / archetype_expected.sum(),
                 "k_", ms=6, mew=0.9, label="Conditional share")
    axes[1].set_xticks(x, archetypes, rotation=32, ha="right")
    axes[1].set(title="(b) Archetypes")
    # Marker meanings are stated in the caption; in-axis legends obscured bars.
    fig.tight_layout(pad=0.4, h_pad=0.9)
    save_paper(fig, "fig_annual_composition.pdf")

    # Density curves describe the 200 paired replication effects; no analytic
    # probability law is assumed for these Monte Carlo summaries.
    from scipy.stats import gaussian_kde

    def density_curve(ax: Any, values: np.ndarray, color: str, label: str) -> None:
        values = np.asarray(values, dtype=float)
        span = float(np.ptp(values))
        grid = np.linspace(values.min() - 0.15 * span,
                           values.max() + 0.15 * span, 400)
        density = gaussian_kde(values)(grid)
        ax.plot(grid, density, color=color, lw=1.8, label=label)
        ax.fill_between(grid, density, color=color, alpha=0.13)
        ax.axvline(np.mean(values), color=color, ls="--", lw=0.9)

    residual = frame.pivot(
        index="replication", columns="condition",
        values="systematic_residual_corr_mean"
    )
    u_without_v = (residual["BC_PLUS_U"] - residual["REFERENCE_BC"]).to_numpy()
    u_with_v = (residual["BC_PLUS_UV"] - residual["BC_PLUS_V"]).to_numpy()
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    density_curve(ax, u_without_v, "#355C9A", r"Add $U$ to reference")
    density_curve(ax, u_with_v, "#C05A43", r"Add $U$ with $V$ active")
    ax.set(xlabel="Paired change in residual correlation",
           ylabel="Estimated probability density")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_paper(fig, "fig_u_ablation_density.pdf")

    spatial = frame.pivot(
        index="replication", columns="condition", values="v_spatial_tvd_mean_pp"
    )
    v_without_u = (spatial["BC_PLUS_V"] - spatial["REFERENCE_BC"]).to_numpy()
    v_with_u = (spatial["BC_PLUS_UV"] - spatial["BC_PLUS_U"]).to_numpy()
    if not np.allclose(v_without_u, v_with_u, atol=1e-10):
        raise RuntimeError("Paired V spatial-TVD distributions differ under U.")
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    density_curve(ax, v_without_u, "#27805A", r"Add $V$ (same with/without $U$)")
    ax.set(xlabel="Paired mean daily spatial TVD (pp)",
           ylabel="Estimated probability density")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_paper(fig, "fig_v_ablation_density.pdf")

    return {
        "directory": str(PAPER_FIGURE_DIR.relative_to(ROOT)),
        "files": outputs,
        "realized_total": int(counts.sum()),
        "service_share_mae": float(np.mean(np.abs(
            service_counts / service_counts.sum()
            - service_expected / service_expected.sum()
        ))),
        "service_shares": dict(zip(services, (service_counts / service_counts.sum()).tolist())),
        "archetype_shares": dict(zip(archetypes, (archetype_counts / archetype_counts.sum()).tolist())),
    }


# EDA figures consume
# this run's representative realization and daily-moment table directly.
_EDA_SERVICE_COLORS = {
    "Emergency": "#4477AA",
    "Public Safety": "#EE6677",
    "Inspection": "#228833",
    "Monitoring": "#CCBB44",
    "Logistics": "#66CCEE",
    "Tourism": "#AA3377",
}


_EDA_ARCHETYPE_COLORS = {
    "Residential": "#4C78A8",
    "Commercial": "#F58518",
    "Industrial": "#54A24B",
    "Tourism": "#B279A2",
    "Environmental": "#72B7B2",
    "High Risk": "#E45756",
}


def _eda_configure() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 7.2,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7.0,
            "legend.fontsize": 5.9,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _eda_save(fig: plt.Figure, name: str) -> None:
    fig.savefig(PAPER_FIGURE_DIR / name, facecolor="white")
    plt.close(fig)


def _eda_normalized(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values / values.sum()


def _eda_lightened(color: str, amount: float = 0.62) -> tuple[float, float, float]:
    """Mix a category color with white for the conditional-target bars."""
    rgb = np.asarray(mcolors.to_rgb(color))
    return tuple((1.0 - amount) * rgb + amount * np.ones(3))


def _eda_spatial_activity(data: dict) -> None:
    areas = data["areas"]
    activity = areas["activity_multiplier"].to_numpy(float)
    potential = areas["lae_activity_potential"].to_numpy(float)
    sizes = 35 + 125 * (activity - activity.min()) / (activity.max() - activity.min())
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    points = ax.scatter(
        areas["longitude"], areas["latitude"], s=sizes, c=potential,
        cmap="viridis", edgecolor="white", linewidth=0.45,
    )
    for idx in np.argsort(activity)[-3:]:
        ax.annotate(
            str(areas.iloc[idx]["area_id"]),
            (areas.iloc[idx]["longitude"], areas.iloc[idx]["latitude"]),
            xytext=(3, 2), textcoords="offset points", fontsize=5.8,
        )
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Spatial LAE Activity Potential and Mean-One Activity Multiplier")
    fig.colorbar(points, ax=ax, pad=0.02, label=r"LAE activity potential $D_i$")
    fig.tight_layout()
    _eda_save(fig, "fig_spatial_activity.pdf")


def _eda_score_heatmap(data: dict) -> None:
    state = data["state"]
    services = data["services"]
    score_cols = [state["base"].SCORE_COLS[s] for s in services]
    values = (
        data["areas"].groupby("area_type")[score_cols].mean()
        .reindex(state["base"].ARCHETYPES)
    )
    fig, ax = plt.subplots(figsize=(3.5, 2.25))
    image = ax.imshow(values.to_numpy(), aspect="auto", cmap="viridis")
    ax.grid(False)
    ax.set_xticks(range(6), services, rotation=25, ha="right")
    ax.set_yticks(range(6), values.index)
    for i in range(6):
        for j in range(6):
            value = values.iloc[i, j]
            color = "white" if value < 0.34 or value > 0.66 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=5.8, color=color)
    ax.set_title("Mean Class-Specific Demand Score by Urban Archetype")
    fig.colorbar(image, ax=ax, pad=0.02, label="Mean demand score")
    fig.tight_layout()
    _eda_save(fig, "fig_score_archetype_heatmap.pdf")


def _eda_score_correlation(data: dict) -> None:
    state = data["state"]
    services = data["services"]
    score_cols = [state["base"].SCORE_COLS[s] for s in services]
    corr = data["areas"][score_cols].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(3.3, 2.85))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.grid(False)
    ax.set_xticks(range(6), services, rotation=30, ha="right")
    ax.set_yticks(range(6), services)
    for i in range(6):
        for j in range(6):
            color = "white" if abs(corr[i, j]) > 0.55 else "black"
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=5.8, color=color)
    ax.set_title("Pairwise Correlation of Six Demand Scores")
    fig.colorbar(image, ax=ax, pad=0.03, label="Pearson correlation")
    fig.tight_layout()
    _eda_save(fig, "fig_score_correlation.pdf")


def _eda_activity_entropy(data: dict) -> None:
    areas = data["areas"]
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for archetype, group in areas.groupby("area_type"):
        ax.scatter(
            group["activity_multiplier"], group["service_entropy"],
            s=26, color=_EDA_ARCHETYPE_COLORS[archetype], label=archetype, alpha=0.9,
        )
    ax.axhline(0.8, color="#222222", linestyle="--", linewidth=1, label="Target mean")
    ax.set(
        xlabel=r"Activity multiplier $A_i$",
        ylabel="Normalized service entropy",
        title="Separation of Total Area Activity and Service Specialization",
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncol=4,
        loc="lower center", bbox_to_anchor=(0.5, 0.015),
        columnspacing=0.9, handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.16, right=0.98, top=0.88, bottom=0.31)
    _eda_save(fig, "fig_activity_entropy.pdf")


def _eda_daily_counts(data: dict) -> None:
    realized = data["counts"].sum(axis=(1, 2, 3))
    expected = data["expected"].sum(axis=(1, 2, 3))
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    ax.plot(data["dates"], realized, lw=0.7, color="#4477AA", label="Realized")
    ax.plot(data["dates"], expected, lw=1.0, color="#E76F51", label="Conditional expected")
    ax.set(ylabel="Requests/day", title="365-Day Demand: Conditional Expected and Realized Counts")
    ax.legend(frameon=False, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    _eda_save(fig, "fig_daily_counts.pdf")


def _eda_hourly_profiles(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for service in data["services"]:
        ax.plot(
            range(24), data["temporal"]["hourly"][service], marker="o",
            markersize=2.2, linewidth=1.15, color=_EDA_SERVICE_COLORS[service], label=service,
        )
    ax.set(
        xlabel="Hour of day", ylabel="Normalized hourly factor",
        title="Class-Specific Intraday Demand Profiles", xlim=(0, 23),
    )
    ax.set_xticks(range(0, 24, 2))
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    _eda_save(fig, "fig_hourly_profiles.pdf")


def _eda_monte_carlo_mean(data: dict) -> None:
    mc = data["mc"]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.scatter(mc["theoretical_mean"], mc["empirical_mean"], s=11, alpha=0.65, color="#4477AA")
    low = min(mc["theoretical_mean"].min(), mc["empirical_mean"].min())
    high = max(mc["theoretical_mean"].max(), mc["empirical_mean"].max())
    ax.plot([low, high], [low, high], "--", color="#222222", lw=1)
    ax.set(
        xlabel="Theoretical daily mean", ylabel="Monte Carlo mean",
        title="Monte Carlo Verification of Daily Mean",
    )
    fig.tight_layout()
    _eda_save(fig, "fig_mc_mean.pdf")


def _eda_monte_carlo_variance(data: dict) -> None:
    mc = data["mc"]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.scatter(
        mc["theoretical_variance"], mc["empirical_variance"],
        s=11, alpha=0.65, color="#4477AA",
    )
    low = min(mc["theoretical_variance"].min(), mc["empirical_variance"].min())
    high = max(mc["theoretical_variance"].max(), mc["empirical_variance"].max())
    ax.plot([low, high], [low, high], "--", color="#222222", lw=1)
    ax.set(
        xlabel="Theoretical daily variance", ylabel="Monte Carlo variance",
        title="Monte Carlo Verification of Daily Variance",
    )
    fig.tight_layout()
    _eda_save(fig, "fig_mc_variance.pdf")


def _eda_sensitivity_entropy(data: dict) -> None:
    frame = pd.DataFrame(data["sensitivity"]["service_entropy"])
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.plot(
        frame["target_mean_entropy"], frame["mean_max_class_probability"],
        marker="o", linewidth=1.7, color="#4477AA",
    )
    ax.set(
        xlabel="Target mean normalized entropy",
        ylabel="Mean largest service probability",
        title="Service Specialization Controlled by Entropy",
    )
    ax.invert_xaxis()
    fig.tight_layout()
    _eda_save(fig, "fig_sensitivity_entropy.pdf")


def _eda_annual_service_composition(data: dict) -> None:
    expected = data["expected"].sum(axis=(0, 1, 3))
    realized = data["counts"].sum(axis=(0, 1, 3))
    target_share = _eda_normalized(expected)
    realized_share = _eda_normalized(realized)
    x = np.arange(6)
    width = 0.36
    colors = [_EDA_SERVICE_COLORS[name] for name in data["services"]]
    target_colors = [_eda_lightened(color) for color in colors]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.bar(
        x - width / 2, 100 * target_share, width,
        color=target_colors, edgecolor=colors, linewidth=0.55,
        label="Conditional target",
    )
    ax.bar(
        x + width / 2, 100 * realized_share, width,
        color=colors, edgecolor=colors, linewidth=0.55,
        label="Realized",
    )
    ax.set_xticks(x, data["services"], rotation=24, ha="right")
    ax.set(ylabel="Annual share (%)", title="Annual Service Composition")
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(0, 1.18 * 100 * max(target_share.max(), realized_share.max()))
    fig.tight_layout()
    _eda_save(fig, "fig_annual_service_composition.pdf")


def _eda_annual_archetype_composition(data: dict) -> None:
    state = data["state"]
    area_types = data["areas"]["area_type"].to_numpy()
    expected_area = data["expected"].sum(axis=(0, 2, 3))
    realized_area = data["counts"].sum(axis=(0, 2, 3))
    archetypes = list(state["base"].ARCHETYPES)
    target = np.asarray([expected_area[area_types == name].sum() for name in archetypes])
    realized = np.asarray([realized_area[area_types == name].sum() for name in archetypes])
    target_share = _eda_normalized(target)
    realized_share = _eda_normalized(realized)
    x = np.arange(6)
    width = 0.36
    colors = [_EDA_ARCHETYPE_COLORS[name] for name in archetypes]
    target_colors = [_eda_lightened(color) for color in colors]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.bar(
        x - width / 2, 100 * target_share, width,
        color=target_colors, edgecolor=colors, linewidth=0.55,
        label="Conditional target",
    )
    ax.bar(
        x + width / 2, 100 * realized_share, width,
        color=colors, edgecolor=colors, linewidth=0.55,
        label="Realized",
    )
    ax.set_xticks(x, archetypes, rotation=24, ha="right")
    ax.set(ylabel="Annual share (%)", title="Annual Archetype Composition")
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(0, 1.18 * 100 * max(target_share.max(), realized_share.max()))
    fig.tight_layout()
    _eda_save(fig, "fig_annual_archetype_composition.pdf")



def make_eda_paper_figures(
    state: dict[str, Any], representative: dict[str, Any],
    daily_moment_detail: pd.DataFrame,
) -> dict[str, Any]:
    """Generate the EDA and Monte Carlo PDFs from the current run."""
    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _eda_configure()
    full = representative["conditions"]["BC_PLUS_UV"]
    expected = np.asarray(full["hourly_expected"])
    counts = reconstruct_hourly_counts(
        np.asarray(full["counts_as"]), expected, REPRESENTATIVE_REPLICATION
    )
    _tau, temporal = state["base"].build_temporal_profiles(state["dates"])
    data = {
        "state": state,
        "areas": state["areas"],
        "dates": state["dates"],
        "services": list(state["base"].SERVICES),
        "expected": expected,
        "counts": counts,
        "temporal": temporal,
        "sensitivity": state["base"].sensitivity_analysis(state["areas"]),
        "mc": daily_moment_detail,
    }
    plots = (
        (_eda_spatial_activity, "fig_spatial_activity.pdf"),
        (_eda_score_heatmap, "fig_score_archetype_heatmap.pdf"),
        (_eda_score_correlation, "fig_score_correlation.pdf"),
        (_eda_activity_entropy, "fig_activity_entropy.pdf"),
        (_eda_daily_counts, "fig_daily_counts.pdf"),
        (_eda_hourly_profiles, "fig_hourly_profiles.pdf"),
        (_eda_monte_carlo_mean, "fig_mc_mean.pdf"),
        (_eda_monte_carlo_variance, "fig_mc_variance.pdf"),
        (_eda_sensitivity_entropy, "fig_sensitivity_entropy.pdf"),
        (_eda_annual_service_composition, "fig_annual_service_composition.pdf"),
        (_eda_annual_archetype_composition, "fig_annual_archetype_composition.pdf"),
    )
    for plot, filename in plots:
        plot(data)
        if not (PAPER_FIGURE_DIR / filename).is_file():
            raise RuntimeError(f"EDA figure was not written: {filename}")
    return {
        "directory": str(PAPER_FIGURE_DIR.relative_to(ROOT)),
        "files": [filename for _plot, filename in plots],
    }


state_global: dict[str, Any] = {}


def smoke_test() -> dict[str, Any]:
    state = prepare_baseline()
    rows, representative = run_replication(state, 1)
    activity = representative["activity"]
    n_features = len(state["base"].FEATURE_ORDER)
    n_areas = len(state["areas"])
    if set(CH_DYNAMIC_FEATURES) != set(state["base"].FEATURE_ORDER):
        raise RuntimeError("C_h must allow all eight baseline features.")
    if activity["state"].shape != (state["base"].N_DAYS, n_areas, 24):
        raise RuntimeError("C_h state must be area-specific and hourly.")
    active = activity["state"].reshape(-1).astype(bool)
    selected = activity["selected"].reshape(-1, n_features)
    if np.any(selected[~active]):
        raise RuntimeError("Inactive area-hours selected C_h features.")
    if np.any(selected[active].sum(axis=1) != CH_FEATURES_PER_EPISODE):
        raise RuntimeError("Active C_h hours must select exactly three features.")
    if not np.all(selected[active].any(axis=0)):
        raise RuntimeError("Not all eight features were reachable by C_h.")
    flat_amplitude = activity["amplitude"].reshape(-1, n_features)
    if np.max(np.abs(flat_amplitude)) > CH_AMPLITUDE_CLIP:
        raise RuntimeError("C_h amplitude exceeded its clipping bound.")
    if np.any(flat_amplitude[~active]):
        raise RuntimeError("Inactive area-hours have nonzero C_h amplitudes.")
    for area in range(n_areas):
        area_path = activity["state"][:, area, :].reshape(-1)
        area_selected = activity["selected"][:, area, :, :].reshape(-1, n_features)
        area_amplitude = activity["amplitude"][:, area, :, :].reshape(-1, n_features)
        edges = np.diff(np.r_[False, area_path, False].astype(np.int8))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if not np.all(area_selected[start:end] == area_selected[start]):
                raise RuntimeError("C_h feature selection changed inside an episode.")
            if not np.all(area_amplitude[start:end] == area_amplitude[start]):
                raise RuntimeError("C_h amplitude changed inside an episode.")
    max_v_leakage = max(float(row["max_daily_citywide_v_leakage"]) for row in rows)
    conditions = representative["conditions"]
    paired_v_totals = bool(
        np.array_equal(
            conditions["REFERENCE_BC"]["realized_daily"],
            conditions["BC_PLUS_V"]["realized_daily"],
        )
        and np.array_equal(
            conditions["BC_PLUS_U"]["realized_daily"],
            conditions["BC_PLUS_UV"]["realized_daily"],
        )
    )
    if not paired_v_totals:
        raise RuntimeError("Exact-normalized V changed paired daily totals.")
    return {
        "schema_version": SCHEMA_VERSION,
        "areas": len(state["areas"]),
        "baseline_shape": list(state["baseline_lam"].shape),
        "annual_expected": float(state["baseline_daily"].sum()),
        "b_matrix": state["feature_metadata"]["source_file"],
        "m_st": M_ST_BY_SERVICE,
        "ch_active_fraction": float(np.mean(activity["state"])),
        "ch_episode_count": int(len(activity["episode_lengths"])),
        "ch_mean_episode_hours": float(np.mean(activity["episode_lengths"])),
        "episode_fixed_selection_and_amplitude": True,
        "max_daily_citywide_v_leakage": max_v_leakage,
        "max_v_normalization_error": max(
            float(row["v_normalization_error"]) for row in rows
        ),
        "paired_v_daily_totals_identical": paired_v_totals,
        "conditions": [row["condition"] for row in rows],
    }


def run_experiment(replications: int) -> None:
    global state_global
    ensure_registry_current()
    for directory in (
        OUTPUT_ROOT,
        TABLE_DIR,
        FIGURE_DIR,
        REPRESENTATIVE_DIR,
        SPATIAL_DIR,
        MONTE_CARLO_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    state = prepare_baseline()
    state_global = state
    state["areas"].to_csv(TABLE_DIR / "areas.csv", index=False)
    spatial_audit = state["base"].save_spatial_grid_outputs(
        state["areas"], SPATIAL_DIR
    )
    state["base"].make_spatial_grid_figures(state["areas"], SPATIAL_DIR)

    rows: list[dict[str, Any]] = []
    paper_annual_rows: list[dict[str, Any]] = []
    representative: dict[str, Any] = {}
    corr_system_sum = {
        condition: np.zeros((6, 6), dtype=float) for condition in CONDITIONS
    }
    corr_oracle_sum = {
        condition: np.zeros((6, 6), dtype=float) for condition in CONDITIONS
    }
    for replication in range(1, replications + 1):
        rep_rows, rep_data = run_replication(state, replication)
        rows.extend(rep_rows)
        if replication <= ANNUAL_MARGINAL_REPLICATIONS:
            paper_annual_rows.append(rep_data["paper_annual_metrics"])
        for condition in CONDITIONS:
            corr_system_sum[condition] += rep_data["conditions"][condition]["systematic_corr"]
            corr_oracle_sum[condition] += rep_data["conditions"][condition]["oracle_corr"]
        if replication == REPRESENTATIVE_REPLICATION:
            representative = rep_data
        if replication == 1 or replication % 20 == 0 or replication == replications:
            print(f"[LAE] completed replication {replication}/{replications}", flush=True)

    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    paired = paired_ablation_effects(frame)
    daily_moment_detail = daily_moment_validation(state)
    annual_marginal_detail = pd.DataFrame(paper_annual_rows)
    monte_carlo_summary = write_monte_carlo_paper_protocol(
        daily_moment_detail, annual_marginal_detail
    )
    frame.to_csv(TABLE_DIR / "ablation_by_replication.csv", index=False)
    summary.to_csv(TABLE_DIR / "ablation_summary.csv", index=False)
    paired.to_csv(TABLE_DIR / "paired_ablation_effects.csv", index=False)
    for condition in CONDITIONS:
        pd.DataFrame(
            corr_system_sum[condition] / replications,
            index=state["base"].SERVICES,
            columns=state["base"].SERVICES,
        ).to_csv(TABLE_DIR / f"mean_systematic_residual_corr_{condition}.csv")
        pd.DataFrame(
            corr_oracle_sum[condition] / replications,
            index=state["base"].SERVICES,
            columns=state["base"].SERVICES,
        ).to_csv(TABLE_DIR / f"mean_oracle_residual_corr_{condition}.csv")

    full = representative["conditions"]["BC_PLUS_UV"]
    pd.DataFrame(
        {
            "date": state["dates"],
            "ch_active_area_hours": representative["activity"]["state"].sum(axis=(1, 2)),
            "ch_mean_active_hours_per_area": representative["activity"]["state"].sum(axis=(1, 2)) / len(state["areas"]),
            "u_multiplier": representative["u"],
            "expected_daily": full["expected_daily"],
            "realized_daily": full["realized_daily"],
        }
    ).to_csv(REPRESENTATIVE_DIR / "representative_daily_path.csv", index=False)
    csv_export = export_representative_csvs(state, representative)
    make_figures(summary, representative, state["dates"])
    paper_figures = make_paper_figures(state, representative, frame)
    eda_paper_figures = make_eda_paper_figures(
        state, representative, daily_moment_detail
    )

    v_mean = frame.pivot(index="replication", columns="condition",
                         values="v_spatial_tvd_mean_pp")
    if not np.allclose(v_mean["BC_PLUS_V"], v_mean["BC_PLUS_UV"], atol=1e-10):
        raise RuntimeError("U changed the normalized daily spatial V TVD.")
    if not np.allclose(v_mean[["REFERENCE_BC", "BC_PLUS_U"]], 0, atol=1e-10):
        raise RuntimeError("V-off conditions have nonzero spatial TVD.")

    manifest = {
        "status": "completed",
        "parameter_fingerprint": parameter_fingerprint(),
        "parameters": parameter_payload(),
        "runtime_replications": replications,
        "spatial_audit": spatial_audit,
        "baseline_metadata": state["baseline_metadata"],
        "feature_metadata": state["feature_metadata"],
        "b_metric": state["b_metric"],
        "paired_ablation_effects": paired.to_dict(orient="records"),
        "paper_figures": paper_figures,
        "eda_paper_figures": eda_paper_figures,
        "monte_carlo_paper_protocol": monte_carlo_summary,
        "request_csv_export": csv_export,
        "source_sha256": {
            "main.py": sha256_file(Path(__file__)),
            B_MATRIX_PATH.name: sha256_file(B_MATRIX_PATH),
        },
    }
    (OUTPUT_ROOT / "manifest.json").write_text(
        json.dumps(jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(
            {
                "manifest": jsonable(manifest),
                "ablation_summary": jsonable(summary.to_dict(orient="records")),
                "monte_carlo_paper_protocol": jsonable(monte_carlo_summary),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"outputs written to {OUTPUT_ROOT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-parameters", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--replications", type=int, default=N_REPLICATIONS)
    args = parser.parse_args()
    selected_actions = sum(
        int(value) for value in (args.check_parameters, args.smoke_test)
    )
    if selected_actions > 1:
        raise SystemExit("Choose only one of --check-parameters, --smoke-test.")
    if args.check_parameters:
        ensure_registry_current()
        print(f"Parameters are valid: {B_MATRIX_PATH}")
        return
    if args.smoke_test:
        ensure_registry_current()
        print(json.dumps(jsonable(smoke_test()), ensure_ascii=False, indent=2))
        return
    if args.replications <= 0:
        raise SystemExit("--replications must be positive.")
    run_experiment(args.replications)


if __name__ == "__main__":
    main()
