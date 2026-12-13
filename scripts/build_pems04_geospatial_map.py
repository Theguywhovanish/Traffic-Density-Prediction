"""Match PEMS04 readings to LargeST sensors and build a geographic map.

LargeST's 2018 flow data is used only to recover station IDs for PEMS04 columns
whose Jan-Feb flow trace has one unique match. Ambiguous matches are omitted
from the geographic outputs instead of being assigned an arbitrary coordinate.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/pems04.npz"
DEFAULT_OUTPUT = ROOT / "data/geo"
DEFAULT_FIGURE = ROOT / "artifacts/pems04_sensor_map.png"
LARGEST_SENSORS_URL = (
    "https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/"
    "resolve/main/large_st/sensors.zip?download=true"
)
LARGEST_2018_URL = (
    "https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/"
    "resolve/main/large_st/2018/data.h5?download=true"
)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match PEMS04 sensors to LargeST metadata and plot an OSM subset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--large-st-data",
        type=Path,
        default=Path(os.environ["LARGEST_DATA_H5"]) if os.getenv("LARGEST_DATA_H5") else None,
        help="LargeST 2018 data.h5 from the TSL LargeST mirror (about 1.2 GB).",
    )
    parser.add_argument(
        "--large-st-sensors",
        type=Path,
        default=Path(os.environ["LARGEST_SENSORS_ZIP"])
        if os.getenv("LARGEST_SENSORS_ZIP")
        else None,
        help="LargeST sensors.zip containing metadata.csv and adj.npz.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument(
        "--skip-overpass",
        action="store_true",
        help="Reuse existing OSM GeoJSON, or draw the map without OSM roads.",
    )
    return parser.parse_args()


def metadata_value(row: dict[str, str], *keys: str, default: str = "") -> str:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return str(row[key])
    return default


def read_metadata(sensors_zip: Path) -> tuple[list[dict[str, str]], np.ndarray]:
    with zipfile.ZipFile(sensors_zip) as archive:
        name = "metadata.csv" if "metadata.csv" in archive.namelist() else "ca_meta.csv"
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open(name), encoding="utf-8")))
    if not rows:
        raise ValueError(f"No sensor rows found in {sensors_zip}")
    ids = np.asarray(
        [int(metadata_value(row, "id", "ID")) for row in rows], dtype=np.int64
    )
    if len(np.unique(ids)) != len(ids):
        raise ValueError("LargeST metadata contains duplicate sensor IDs")
    return rows, ids


def read_largest_slice(
    path: Path, expected_ids: np.ndarray, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as store:
        if "readings/axis0" not in store or "readings/block0_values" not in store:
            raise ValueError(
                "Expected the TSL LargeST HDF5 layout with readings/axis0 and "
                "readings/block0_values."
            )
        ids = np.asarray(store["readings/axis0"][:], dtype=np.int64)
        if not np.array_equal(ids, expected_ids):
            raise ValueError(
                "LargeST data.h5 sensor order does not match sensors.zip metadata.csv."
            )
        values = store["readings/block0_values"]
        if values.shape[0] < n_steps or values.shape[1] != len(ids):
            raise ValueError(
                f"Unexpected LargeST matrix shape {values.shape}; need at least "
                f"({n_steps}, {len(ids)})."
            )
        # PEMS04 covers 2018-01-01 through 2018-02-28, the first 16,992 rows.
        january_february = np.asarray(values[:n_steps, :], dtype=np.float32)
        return ids, january_february


def normalized_columns(values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    counts = valid.sum(axis=0)
    means = np.nansum(values, axis=0) / np.maximum(counts, 1)
    centered = values.copy()
    centered -= means
    centered[~valid] = 0.0
    std = np.sqrt(np.sum(centered * centered, axis=0) / np.maximum(counts, 1))
    std[std < 1e-8] = 1.0
    centered /= std
    return centered


def match_sensor_columns(
    pems_flow: np.ndarray,
    large_flow: np.ndarray,
    large_ids: np.ndarray,
    metadata: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[int, int], dict[str, Any]]:
    districts = np.asarray(
        [int(metadata_value(row, "district", "District", default="-1")) for row in metadata]
    )
    d4_columns = np.flatnonzero(districts == 4)
    ids4 = large_ids[d4_columns]
    raw4 = large_flow[:, d4_columns]

    correlation = normalized_columns(raw4).T @ normalized_columns(pems_flow)
    correlation /= pems_flow.shape[0]

    grouped: dict[bytes, list[int]] = defaultdict(list)
    for sensor_index, series in enumerate(pems_flow.T):
        grouped[series.tobytes()].append(sensor_index)

    candidate_groups: list[dict[str, Any]] = []
    for indices in grouped.values():
        representative = indices[0]
        scores = correlation[:, representative]
        order = np.argsort(scores)[::-1]
        best, runner_up = int(order[0]), int(order[1])
        best_score = float(scores[best])
        margin = best_score - float(scores[runner_up])
        candidate_columns = np.flatnonzero(
            scores >= max(0.995, best_score - 1e-5)
        )
        candidates: list[tuple[int, float, float, float]] = []
        for column in candidate_columns:
            observed = np.isfinite(raw4[:, column])
            coverage = float(observed.mean())
            if coverage < 0.95:
                continue
            errors = raw4[observed, column] - pems_flow[observed, representative]
            rmse = float(np.sqrt(np.mean(errors * errors)))
            # Flow values are integer counts. A unique match within one vehicle
            # on the observed timestamps is strong evidence of sensor identity.
            if rmse <= 1.0:
                candidates.append(
                    (int(ids4[column]), float(scores[column]), coverage, rmse)
                )

        candidate_groups.append(
            {
                "indices": indices,
                "station_candidates": candidates,
                "correlation": best_score,
                "margin": margin,
            }
        )

    # Reject any ID collision across distinct PEMS flow profiles.
    proposed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for group in candidate_groups:
        if len(group["indices"]) == 1 and len(group["station_candidates"]) == 1:
            proposed[group["station_candidates"][0][0]].append(group)

    locations: list[dict[str, Any]] = []
    pems_to_large_row: dict[int, int] = {}
    ambiguous: list[dict[str, Any]] = []
    rejected: list[int] = []
    id_to_row = {int(sensor_id): index for index, sensor_id in enumerate(large_ids)}

    for group in candidate_groups:
        indices = group["indices"]
        candidates = group["station_candidates"]
        if len(indices) != 1 or len(candidates) != 1:
            if candidates:
                ambiguous.append(
                    {
                        "sensor_indices": indices,
                        "candidate_count": len(candidates),
                        "candidate_station_ids": [item[0] for item in candidates[:12]],
                    }
                )
            else:
                rejected.extend(indices)
            continue

        station_id, candidate_corr, coverage, rmse = candidates[0]
        if len(proposed[station_id]) != 1:
            ambiguous.append(
                {
                    "sensor_indices": indices,
                    "candidate_count": 1,
                    "candidate_station_ids": [station_id],
                    "reason": "station ID is also proposed by another flow profile",
                }
            )
            continue

        row = metadata[id_to_row[station_id]]
        correlation_score = group["correlation"]
        margin = group["margin"]
        confidence = (
            "high"
            if correlation_score >= 0.999 and margin >= 0.005 and rmse <= 0.01
            else "medium"
        )
        sensor_index = indices[0]
        locations.append(
            {
                "sensor_index": sensor_index,
                "pems_station_id": station_id,
                "lat": float(metadata_value(row, "lat", "Lat")),
                "lon": float(metadata_value(row, "lng", "Lng")),
                "county": metadata_value(row, "county", "County"),
                "freeway": metadata_value(row, "fwy_id", "Fwy"),
                "direction": metadata_value(row, "direction", "Direction"),
                "match_confidence": confidence,
                "flow_correlation": correlation_score,
                "flow_margin": margin,
                "observed_coverage": coverage,
                "flow_rmse_veh_per_5min": rmse,
            }
        )
        pems_to_large_row[sensor_index] = id_to_row[station_id]

    locations.sort(key=lambda item: item["sensor_index"])
    summary = {
        "total_pems_sensors": int(pems_flow.shape[1]),
        "matched_sensors": len(locations),
        "unmapped_sensors": int(pems_flow.shape[1] - len(locations)),
        "large_st_district4_sensors": int(len(d4_columns)),
        "ambiguous_groups": ambiguous,
        "unmatched_sensor_indices": sorted(set(rejected)),
        "flow_match_window": "2018-01-01 through 2018-02-28 (5-minute flow)",
    }
    return locations, pems_to_large_row, summary


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_large_st_edges(
    sensors_zip: Path, pems_to_large_row: dict[int, int]
) -> list[dict[str, Any]]:
    with zipfile.ZipFile(sensors_zip) as archive:
        with np.load(io.BytesIO(archive.read("adj.npz"))) as graph:
            edge_index = np.asarray(graph["edge_index"], dtype=np.int64)
            edge_weight = np.asarray(graph["edge_weight"], dtype=np.float32)
    row_to_pems = {row: sensor for sensor, row in pems_to_large_row.items()}
    edges: list[dict[str, Any]] = []
    for source, target, affinity in zip(edge_index[0], edge_index[1], edge_weight):
        source_i, target_i = int(source), int(target)
        if source_i == target_i or source_i not in row_to_pems or target_i not in row_to_pems:
            continue
        edges.append(
            {
                "from_sensor": row_to_pems[source_i],
                "to_sensor": row_to_pems[target_i],
                "road_affinity": float(affinity),
            }
        )
    edges.sort(key=lambda item: (item["from_sensor"], item["to_sensor"]))
    return edges


def dense_map_bounds(locations: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    cell = 0.15
    counts = Counter(
        (math.floor(item["lat"] / cell), math.floor(item["lon"] / cell))
        for item in locations
    )
    (lat_cell, lon_cell), _ = counts.most_common(1)[0]
    center_lat = (lat_cell + 0.5) * cell
    center_lon = (lon_cell + 0.5) * cell
    # The densest 0.15-degree cell gives a readable map subset and keeps the
    # Overpass response small enough for public instances.
    half_cell = cell / 2
    return (
        center_lat - half_cell,
        center_lon - half_cell,
        center_lat + half_cell,
        center_lon + half_cell,
    )


def fetch_overpass(bounds: tuple[float, float, float, float]) -> dict[str, Any]:
    south, west, north, east = bounds
    query = (
        "[out:json][timeout:60];"
        "way[\"highway\"~\"^(motorway|motorway_link|trunk|trunk_link|"
        f"primary|primary_link)$\"]({south},{west},{north},{east});"
        "out geom;"
    )
    request = urllib.request.Request(
        OVERPASS_URL,
        data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
        headers={
            "User-Agent": "PEMS04GeospatialDemo/1.0 (educational visualization)",
            "Accept": "application/json",
        },
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read())
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    assert last_error is not None
    raise last_error


def overpass_to_geojson(payload: dict[str, Any]) -> dict[str, Any]:
    features = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry") or []
        if element.get("type") != "way" or len(geometry) < 2:
            continue
        features.append(
            {
                "type": "Feature",
                "id": f"way/{element['id']}",
                "properties": {
                    "osm_id": element["id"],
                    "highway": (element.get("tags") or {}).get("highway", "road"),
                    "name": (element.get("tags") or {}).get("name", ""),
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[point["lon"], point["lat"]] for point in geometry],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def load_roads(path: Path, bounds: tuple[float, float, float, float], skip_overpass: bool):
    if skip_overpass:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        cached_response = path.with_suffix(".json")
        if cached_response.exists():
            geojson = overpass_to_geojson(
                json.loads(cached_response.read_text(encoding="utf-8"))
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(geojson), encoding="utf-8")
            return geojson
        return {"type": "FeatureCollection", "features": []}
    try:
        payload = fetch_overpass(bounds)
        geojson = overpass_to_geojson(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(geojson), encoding="utf-8")
        return geojson
    except Exception as exc:
        if path.exists():
            print(f"Overpass unavailable ({exc}); using cached {path}.")
            return json.loads(path.read_text(encoding="utf-8"))
        print(f"Overpass unavailable ({exc}); generating sensor plot without road lines.")
        return {"type": "FeatureCollection", "features": []}


def plot_subset(
    figure_path: Path,
    locations: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    roads: dict[str, Any],
    pems_flow: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> int:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    south, west, north, east = bounds
    subset = [
        item
        for item in locations
        if south <= item["lat"] <= north and west <= item["lon"] <= east
    ]
    by_index = {item["sensor_index"]: item for item in subset}
    if not subset:
        raise ValueError("The selected Overpass map area contains no matched sensors")

    fig, ax = plt.subplots(figsize=(11, 9), dpi=170, facecolor="#ffffff")
    ax.set_facecolor("#f7f9fc")
    road_styles = {
        "motorway": ("#8fa1b8", 1.25),
        "motorway_link": ("#a7b4c5", 0.9),
        "trunk": ("#a7b4c5", 0.95),
        "trunk_link": ("#bdc7d4", 0.75),
        "primary": ("#c3ccd8", 0.68),
        "primary_link": ("#d4dbe4", 0.55),
        "secondary": ("#dce2e9", 0.45),
    }
    for feature in roads.get("features", []):
        coordinates = feature.get("geometry", {}).get("coordinates", [])
        if len(coordinates) < 2:
            continue
        highway = feature.get("properties", {}).get("highway", "secondary")
        color, width = road_styles.get(highway, ("#dce2e9", 0.45))
        ax.plot(
            [point[0] for point in coordinates],
            [point[1] for point in coordinates],
            color=color,
            linewidth=width,
            alpha=0.85,
            zorder=1,
        )

    local_edges = [
        edge
        for edge in edges
        if edge["from_sensor"] in by_index and edge["to_sensor"] in by_index
        and edge["road_affinity"] >= 0.1
    ]
    flows = [float(pems_flow[0, edge["from_sensor"]]) for edge in local_edges]
    flow_max = max(float(np.quantile(flows, 0.95)) if flows else 1.0, 1.0)
    cmap = plt.get_cmap("magma")
    for edge, volume in zip(local_edges, flows):
        source = by_index[edge["from_sensor"]]
        target = by_index[edge["to_sensor"]]
        ratio = min(1.0, volume / flow_max)
        ax.plot(
            [source["lon"], target["lon"]],
            [source["lat"], target["lat"]],
            color=cmap(ratio),
            linewidth=0.45 + 2.1 * math.sqrt(ratio),
            alpha=0.76,
            zorder=2,
        )

    node_flows = np.asarray([pems_flow[0, item["sensor_index"]] for item in subset])
    scatter = ax.scatter(
        [item["lon"] for item in subset],
        [item["lat"] for item in subset],
        c=node_flows,
        cmap="magma",
        s=28 + np.clip(node_flows / flow_max, 0, 1) * 42,
        edgecolors="#ffffff",
        linewidths=0.8,
        zorder=3,
    )
    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.72, pad=0.02)
    colorbar.set_label("Detector flow (vehicles / 5 min), tick 0")

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1 / math.cos(math.radians((south + north) / 2)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(color="#d8dfe8", linewidth=0.45, alpha=0.65)
    ax.set_title(
        f"PEMS04 sensor graph · South Bay subset\n"
        f"{len(subset)} mapped sensors · {len(local_edges)} LargeST road links",
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=13,
    )
    fig.text(
        0.12,
        0.035,
        "Road geometry © OpenStreetMap contributors · sensor coordinates and adjacency from LargeST",
        color="#4b5563",
        fontsize=8,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return len(subset)


def main() -> int:
    args = parse_args()
    if args.large_st_data is None or args.large_st_sensors is None:
        raise SystemExit(
            "Supply --large-st-data and --large-st-sensors. Download LargeST's "
            "2018 data.h5 and sensors.zip from the links in data/geo/README.md."
        )
    for path in (args.data, args.large_st_data, args.large_st_sensors):
        if not path.exists():
            raise FileNotFoundError(path)

    with np.load(args.data, allow_pickle=False) as archive:
        if "data" not in archive:
            raise ValueError("Expected NPZ key 'data'")
        tensor = np.asarray(archive["data"], dtype=np.float32)
    if tensor.ndim != 3 or tensor.shape[2] < 1 or tensor.shape[0] < 16992:
        raise ValueError(f"Unexpected PEMS04 tensor shape: {tensor.shape}")
    pems_flow = tensor[:16992, :, 0]

    metadata, metadata_ids = read_metadata(args.large_st_sensors)
    h5_ids, large_flow = read_largest_slice(
        args.large_st_data, metadata_ids, pems_flow.shape[0]
    )
    locations, pems_to_large_row, summary = match_sensor_columns(
        pems_flow, large_flow, h5_ids, metadata
    )
    edges = build_large_st_edges(args.large_st_sensors, pems_to_large_row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    location_path = args.output_dir / "pems04_sensor_locations.csv"
    edge_path = args.output_dir / "pems04_geographic_edges.csv"
    roads_path = args.output_dir / "osm_roads_subset.geojson"
    summary_path = args.output_dir / "pems04_sensor_match_summary.json"
    write_csv(
        location_path,
        locations,
        [
            "sensor_index",
            "pems_station_id",
            "lat",
            "lon",
            "county",
            "freeway",
            "direction",
            "match_confidence",
            "flow_correlation",
            "flow_margin",
            "observed_coverage",
            "flow_rmse_veh_per_5min",
        ],
    )
    write_csv(
        edge_path,
        edges,
        ["from_sensor", "to_sensor", "road_affinity"],
    )
    summary["large_st_adjacency_edges"] = len(edges)
    summary["large_st_metadata_source"] = "LargeST, District 4 (GBA)"

    bounds = dense_map_bounds(locations)
    roads = load_roads(roads_path, bounds, args.skip_overpass)
    subset_count = plot_subset(args.figure, locations, edges, roads, pems_flow, bounds)
    summary["map_bounds"] = list(bounds)
    summary["map_subset_sensors"] = subset_count
    summary["overpass_road_features"] = len(roads.get("features", []))
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "matched_sensors": summary["matched_sensors"],
                "unmapped_sensors": summary["unmapped_sensors"],
                "large_st_adjacency_edges": len(edges),
                "overpass_road_features": len(roads.get("features", [])),
                "map_subset_sensors": subset_count,
                "locations": str(location_path),
                "edges": str(edge_path),
                "roads": str(roads_path),
                "figure": str(args.figure),
                "summary": str(summary_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
