"""Build the full benchmark sensor map and conservatively gate graph edges with OSM.

OSM routing is used as a geographic plausibility check only. Unknown or weakly
snapped edges are retained and labeled unverified so map coverage gaps do not
silently remove useful PEMS04 graph paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


ROOT = Path(__file__).resolve().parents[1]
GEO_DIR = ROOT / "data/geo"
DEFAULT_NODES = GEO_DIR / "pems04_benchmark_sensor_nodes.csv"
DEFAULT_LOCATIONS = GEO_DIR / "pems04_sensor_locations.csv"
DEFAULT_COORDINATES = GEO_DIR / "coordinates_PEMS04.csv"
DEFAULT_DISTANCE = ROOT / "data/raw/distance.csv"
DEFAULT_OSM_CACHE = GEO_DIR / "osm_roads_benchmark_overpass.json"
DEFAULT_OUTPUT_EDGES = GEO_DIR / "pems04_osm_validated_edges.csv"
DEFAULT_OUTPUT_DECISIONS = GEO_DIR / "pems04_osm_edge_decisions.csv"
DEFAULT_OUTPUT_MATCHES = GEO_DIR / "pems04_sensor_road_matches.csv"
DEFAULT_OUTPUT_SUMMARY = GEO_DIR / "pems04_benchmark_map_summary.json"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, default=DEFAULT_NODES)
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDINATES)
    parser.add_argument("--distance", type=Path, default=DEFAULT_DISTANCE)
    parser.add_argument("--osm-json", type=Path, default=DEFAULT_OSM_CACHE)
    parser.add_argument("--output-edges", type=Path, default=DEFAULT_OUTPUT_EDGES)
    parser.add_argument("--output-decisions", type=Path, default=DEFAULT_OUTPUT_DECISIONS)
    parser.add_argument("--output-matches", type=Path, default=DEFAULT_OUTPUT_MATCHES)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    parser.add_argument("--max-snap-meters", type=float, default=300.0)
    parser.add_argument("--max-route-ratio", type=float, default=2.25)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_benchmark_sensors(args: argparse.Namespace) -> list[dict[str, Any]]:
    locations = {int(row["sensor_index"]): row for row in read_csv(args.locations)}
    coordinates = {}
    for row in read_csv(args.coordinates):
        if row["district"] == "PEMS04" and row["year"] == "2018":
            station = int(row["sensor_id"])
            if station in coordinates:
                raise ValueError(f"Duplicate 2018 coordinate rows for station {station}")
            coordinates[station] = row

    sensors = []
    for node in read_csv(args.nodes):
        index = int(node["pems04_node"])
        station = int(node["pems_station_id"])
        location = locations.get(index)
        coordinate = coordinates.get(station)
        if location is None or coordinate is None:
            raise ValueError(f"Missing coordinate crosswalk for PEMS04 node {index}")
        if int(location["pems_station_id"]) != station:
            raise ValueError(f"Station-ID mismatch for PEMS04 node {index}")
        sensors.append({
            "sensor_index": index,
            "station_id": station,
            "lat": float(coordinate["lat"]),
            "lon": float(coordinate["lon"]),
            "freeway": location["freeway"],
            "direction": location["direction"],
            "county": location["county"],
            "match_confidence": location["match_confidence"],
            "coordinate_source": coordinate["lat_lon_source"],
        })
    sensors.sort(key=lambda item: item["sensor_index"])
    if not sensors:
        raise ValueError("The benchmark node list is empty")
    return sensors


def sensor_bounds(sensors: list[dict[str, Any]], padding: float = 0.02) -> tuple[float, float, float, float]:
    return (
        min(item["lat"] for item in sensors) - padding,
        min(item["lon"] for item in sensors) - padding,
        max(item["lat"] for item in sensors) + padding,
        max(item["lon"] for item in sensors) + padding,
    )


def load_or_fetch_osm(path: Path, sensors: list[dict[str, Any]]) -> dict[str, Any]:
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    south, west, north, east = sensor_bounds(sensors)
    bbox = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    highway_pattern = "|".join(sorted(HIGHWAYS))
    query = (
        f'[out:json][timeout:240];way["highway"~"^({highway_pattern})$"]'
        f"({bbox});out tags geom;"
    )
    request = urllib.request.Request(
        OVERPASS_URL,
        data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
        headers={"User-Agent": "PEMS04ResearchMap/1.0 (benchmark evaluation)"},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching OSM road geometry for {len(sensors)} sensors…", flush=True)
    with urllib.request.urlopen(request, timeout=300) as response:
        raw = response.read()
    path.write_bytes(raw)
    return json.loads(raw)


def haversine_m(lat1: np.ndarray | float, lon1: np.ndarray | float,
                lat2: np.ndarray | float, lon2: np.ndarray | float) -> np.ndarray:
    lat1r, lat2r = np.radians(lat1), np.radians(lat2)
    dlat = lat2r - lat1r
    dlon = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 6_371_000.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(1 - a, 0)))


def build_osm_graph(elements: list[dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """Create an undirected OSM geometry graph and arrays for nearest-segment search."""
    vertex_ids: dict[tuple[float, float], int] = {}
    vertex_lat: list[float] = []
    vertex_lon: list[float] = []
    edge_min: dict[tuple[int, int], float] = {}
    seg_a_lat: list[float] = []
    seg_a_lon: list[float] = []
    seg_b_lat: list[float] = []
    seg_b_lon: list[float] = []
    seg_a_node: list[int] = []
    seg_b_node: list[int] = []
    seg_length: list[float] = []
    way_id: list[int] = []
    segment_ways: list[dict[str, str]] = []

    def vertex(lat: float, lon: float) -> int:
        key = (round(lat, 6), round(lon, 6))
        found = vertex_ids.get(key)
        if found is not None:
            return found
        found = len(vertex_lat)
        vertex_ids[key] = found
        vertex_lat.append(key[0])
        vertex_lon.append(key[1])
        return found

    for way in elements:
        tags = way.get("tags", {})
        if tags.get("highway") not in HIGHWAYS:
            continue
        geometry = way.get("geometry", [])
        if len(geometry) < 2:
            continue
        metadata = {
            "osm_id": str(way.get("id", "")),
            "highway": str(tags.get("highway", "")),
            "name": str(tags.get("name", "")),
            "ref": str(tags.get("ref", "")),
            "oneway": str(tags.get("oneway", "")),
        }
        metadata_index = len(segment_ways)
        segment_ways.append(metadata)
        previous = geometry[0]
        previous_lat, previous_lon = float(previous["lat"]), float(previous["lon"])
        previous_id = vertex(previous_lat, previous_lon)
        for point in geometry[1:]:
            lat, lon = float(point["lat"]), float(point["lon"])
            current_id = vertex(lat, lon)
            if current_id != previous_id:
                length = float(haversine_m(previous_lat, previous_lon, lat, lon))
                key = (min(previous_id, current_id), max(previous_id, current_id))
                old = edge_min.get(key)
                if old is None or length < old:
                    edge_min[key] = length
                seg_a_lat.append(previous_lat)
                seg_a_lon.append(previous_lon)
                seg_b_lat.append(lat)
                seg_b_lon.append(lon)
                seg_a_node.append(previous_id)
                seg_b_node.append(current_id)
                seg_length.append(length)
                way_id.append(metadata_index)
            previous_lat, previous_lon, previous_id = lat, lon, current_id

    if not edge_min:
        raise ValueError("OSM response contains no usable road segments")
    pairs = np.asarray(list(edge_min.keys()), dtype=np.int32)
    weights = np.fromiter(edge_min.values(), dtype=np.float64, count=len(edge_min))
    n_vertices = len(vertex_lat)
    graph = coo_matrix(
        (np.concatenate([weights, weights]),
         (np.concatenate([pairs[:, 0], pairs[:, 1]]),
          np.concatenate([pairs[:, 1], pairs[:, 0]]))),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    arrays = {
        "vertex_count": n_vertices,
        "segment_count": len(seg_length),
        "vertex_lat": np.asarray(vertex_lat, dtype=np.float64),
        "vertex_lon": np.asarray(vertex_lon, dtype=np.float64),
        "a_lat": np.asarray(seg_a_lat, dtype=np.float64),
        "a_lon": np.asarray(seg_a_lon, dtype=np.float64),
        "b_lat": np.asarray(seg_b_lat, dtype=np.float64),
        "b_lon": np.asarray(seg_b_lon, dtype=np.float64),
        "a_node": np.asarray(seg_a_node, dtype=np.int32),
        "b_node": np.asarray(seg_b_node, dtype=np.int32),
        "length": np.asarray(seg_length, dtype=np.float64),
        "way_index": np.asarray(way_id, dtype=np.int32),
        "ways": segment_ways,
        "highway_types": Counter(
            way.get("tags", {}).get("highway", "")
            for way in elements if way.get("tags", {}).get("highway") in HIGHWAYS
        ),
    }
    return graph, arrays


def nearest_road(sensor: dict[str, Any], road: dict[str, Any]) -> dict[str, Any]:
    """Project one sensor onto its nearest OSM line segment using local meters."""
    lat, lon = sensor["lat"], sensor["lon"]
    cos_lat = math.cos(math.radians(lat))
    ax = (road["a_lon"] - lon) * (111_320.0 * cos_lat)
    ay = (road["a_lat"] - lat) * 110_540.0
    bx = (road["b_lon"] - lon) * (111_320.0 * cos_lat)
    by = (road["b_lat"] - lat) * 110_540.0
    dx, dy = bx - ax, by - ay
    denominator = dx * dx + dy * dy
    t = np.clip(-(ax * dx + ay * dy) / np.maximum(denominator, 1e-9), 0.0, 1.0)
    px, py = ax + t * dx, ay + t * dy
    distance = np.hypot(px, py)
    index = int(np.argmin(distance))
    way = road["ways"][int(road["way_index"][index])]
    return {
        "segment_index": index,
        "fraction": float(t[index]),
        "distance_m": float(distance[index]),
        "way": way,
        "from_node": int(road["a_node"][index]),
        "to_node": int(road["b_node"][index]),
        "segment_length_m": float(road["length"][index]),
    }


def add_sensor_snaps(base_graph: Any, road: dict[str, Any], sensors: list[dict[str, Any]],
                     matches: list[dict[str, Any]]) -> Any:
    n = road["vertex_count"]
    base = base_graph.tocoo()
    extra_rows: list[int] = []
    extra_cols: list[int] = []
    extra_weights: list[float] = []
    for offset, match in enumerate(matches):
        synthetic = n + offset
        first, second = match["from_node"], match["to_node"]
        fraction = match["fraction"]
        length = match["segment_length_m"]
        for endpoint, distance in ((first, fraction * length), (second, (1 - fraction) * length)):
            cost = max(float(distance), 0.001)
            extra_rows.extend((synthetic, endpoint))
            extra_cols.extend((endpoint, synthetic))
            extra_weights.extend((cost, cost))
    all_rows = np.concatenate([base.row, np.asarray(extra_rows, dtype=np.int32)])
    all_cols = np.concatenate([base.col, np.asarray(extra_cols, dtype=np.int32)])
    all_weights = np.concatenate([base.data, np.asarray(extra_weights, dtype=np.float64)])
    return coo_matrix((all_weights, (all_rows, all_cols)), shape=(n + len(sensors),) * 2).tocsr()


def main() -> None:
    args = parse_args()
    if args.max_snap_meters <= 0 or args.max_route_ratio <= 1:
        raise SystemExit("max-snap-meters must be positive and max-route-ratio must exceed 1")
    sensors = load_benchmark_sensors(args)
    started = time.time()
    osm = load_or_fetch_osm(args.osm_json, sensors)
    elements = osm.get("elements", [])
    print(f"OSM ways loaded: {len(elements):,}; building road graph…", flush=True)
    base_graph, road = build_osm_graph(elements)
    n_vertices = road["vertex_count"]
    matches = [nearest_road(sensor, road) for sensor in sensors]
    graph = add_sensor_snaps(base_graph, road, sensors, matches)
    by_index = {sensor["sensor_index"]: i for i, sensor in enumerate(sensors)}
    match_rows = []
    for sensor, match in zip(sensors, matches):
        way = match["way"]
        match_rows.append({
            "pems04_node": sensor["sensor_index"],
            "pems_station_id": sensor["station_id"],
            "lat": sensor["lat"],
            "lon": sensor["lon"],
            "county": sensor["county"],
            "freeway": sensor["freeway"],
            "direction": sensor["direction"],
            "nearest_road_distance_m": round(match["distance_m"], 2),
            "osm_way_id": way["osm_id"],
            "osm_highway": way["highway"],
            "osm_ref": way["ref"],
            "osm_name": way["name"],
            "osm_oneway": way["oneway"],
        })
    write_csv(args.output_matches, match_rows, list(match_rows[0]))

    graph_edges = []
    for row in read_csv(args.distance):
        graph_edges.append((int(row["from"]), int(row["to"]), float(row["cost"])))
    benchmark_ids = set(by_index)
    eligible = [
        (source, target, cost)
        for source, target, cost in graph_edges
        if source in benchmark_ids and target in benchmark_ids and cost > 0
    ]
    scales = [
        float(haversine_m(
            sensors[by_index[source]]["lat"], sensors[by_index[source]]["lon"],
            sensors[by_index[target]]["lat"], sensors[by_index[target]]["lon"],
        )) / cost
        for source, target, cost in eligible
    ]
    cost_to_meters = float(np.median(scales)) if scales else 1.0
    print(
        f"Mapped nodes: {len(sensors)}; mapped graph links: {len(eligible)}; "
        f"median coordinate/cost scale: {cost_to_meters:.2f} m per cost unit; "
        "calculating OSM routes…",
        flush=True,
    )

    # The sparse C++ shortest-path routine runs in small batches to bound memory.
    route_by_pair: dict[tuple[int, int], float] = {}
    source_nodes = sorted({source for source, _, _ in eligible})
    for offset in range(0, len(source_nodes), 8):
        sources = source_nodes[offset:offset + 8]
        source_positions = [n_vertices + by_index[source] for source in sources]
        distances = np.atleast_2d(dijkstra(
            graph, directed=False, indices=source_positions, return_predecessors=False,
        ))
        for row_index, source in enumerate(sources):
            for _, target, _ in (edge for edge in eligible if edge[0] == source):
                target_position = n_vertices + by_index[target]
                value = float(distances[row_index, target_position])
                route_by_pair[(source, target)] = value if math.isfinite(value) else float("inf")
        print(f"Routed {min(offset + len(sources), len(source_nodes))}/{len(source_nodes)} mapped sources", flush=True)

    decision_rows = []
    outcome_counts: Counter[str] = Counter()
    for source, target, cost in graph_edges:
        from_pos, to_pos = by_index.get(source), by_index.get(target)
        route = route_by_pair.get((source, target))
        expected = ""
        ratio = ""
        from_snap = matches[from_pos]["distance_m"] if from_pos is not None else ""
        to_snap = matches[to_pos]["distance_m"] if to_pos is not None else ""
        if from_pos is None or to_pos is None:
            status, reason = "kept_unverified_outside_benchmark", "endpoint_not_in_benchmark_map"
        elif from_snap > args.max_snap_meters or to_snap > args.max_snap_meters:
            status, reason = "kept_unverified_snap_distance", "sensor_more_than_snap_limit_from_OSM"
        elif route is None:
            status, reason = "kept_unverified_outside_benchmark", "edge_not_in_benchmark_pair_set"
        elif not math.isfinite(route):
            status, reason = "removed_disconnected_in_osm", "no_contiguous_OSM_road_path"
        else:
            expected_value = cost * cost_to_meters
            ratio_value = route / max(expected_value, 1.0)
            expected, ratio = round(expected_value, 2), round(ratio_value, 4)
            threshold = max(args.max_route_ratio * expected_value, expected_value + 3_000.0)
            if route > threshold:
                status, reason = "removed_implausible_osm_detour", "OSM_route_exceeds_distance_tolerance"
            else:
                status, reason = "kept_osm_connected", "connected_within_distance_tolerance"
        outcome_counts[status] += 1
        decision_rows.append({
            "from": source,
            "to": target,
            "cost": cost,
            "validation_status": status,
            "reason": reason,
            "from_snap_distance_m": round(from_snap, 2) if from_snap != "" else "",
            "to_snap_distance_m": round(to_snap, 2) if to_snap != "" else "",
            "osm_route_distance_m": round(route, 2)
            if route is not None and math.isfinite(route) else "",
            "expected_distance_m": expected,
            "route_ratio": ratio,
        })
    output_rows = [
        row for row in decision_rows
        if not str(row["validation_status"]).startswith("removed_")
    ]
    write_csv(args.output_edges, output_rows, list(output_rows[0]))
    write_csv(args.output_decisions, decision_rows, list(decision_rows[0]))

    nearest_distances = np.asarray([item["distance_m"] for item in matches])
    summary = {
        "benchmark_sensor_count": len(sensors),
        "sensor_bounds_south_west_north_east": list(sensor_bounds(sensors)),
        "osm_way_count": len(elements),
        "osm_segment_count": int(road["segment_count"]),
        "osm_vertex_count": int(road["vertex_count"]),
        "osm_highway_way_counts": dict(road["highway_types"]),
        "mapped_distance_graph_edges": len(eligible),
        "original_distance_graph_edges": len(graph_edges),
        "retained_distance_graph_edges": len(output_rows),
        "edge_decisions": dict(outcome_counts),
        "median_coordinate_meters_per_distance_cost_unit": cost_to_meters,
        "snap_limit_meters": args.max_snap_meters,
        "max_osm_route_to_expected_distance_ratio": args.max_route_ratio,
        "sensor_nearest_road_distance_m": {
            "min": float(nearest_distances.min()),
            "median": float(np.median(nearest_distances)),
            "p95": float(np.percentile(nearest_distances, 95)),
            "max": float(nearest_distances.max()),
            "within_snap_limit": int(np.count_nonzero(nearest_distances <= args.max_snap_meters)),
        },
        "routing_assumptions": [
            "OSM highway geometry is converted into an undirected connectivity graph; one-way restrictions are ignored because this is an invalid-link screen, not a route planner.",
            "The graph uses the eight queried motorway through secondary highway classes and their links.",
            "An edge is removed only when both endpoint sensors snap within the configured distance and OSM shows either no connected path or a route detour beyond the tolerance.",
            "Edges outside the 266-node map and edges with weak sensor-to-road snaps are kept as unverified.",
        ],
        "osm_source": "OpenStreetMap Overpass API; © OpenStreetMap contributors (ODbL)",
        "osm_cache_file": str(args.osm_json),
        "elapsed_seconds": round(time.time() - started, 2),
        "output_edges": str(args.output_edges),
        "output_edge_decisions": str(args.output_decisions),
        "output_sensor_matches": str(args.output_matches),
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Retained edges: {len(output_rows)}/{len(graph_edges)}")
    print(f"Edge decisions: {dict(outcome_counts)}")
    print(
        "Nearest sensor-to-road snap distance (m): "
        f"median {np.median(nearest_distances):.1f}, p95 {np.percentile(nearest_distances, 95):.1f}, "
        f"max {nearest_distances.max():.1f}"
    )
    print(f"Output: {args.output_edges}")
    print(f"Summary: {args.output_summary}")


if __name__ == "__main__":
    main()
