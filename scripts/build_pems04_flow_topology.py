"""Precompute directed sensor routes, OSM lane branches, merges, and splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data/geo"
DEFAULT_OSM = GEO / "osm_roads_benchmark_topology.json"
DEFAULT_NODES = GEO / "pems04_benchmark_sensor_nodes.csv"
DEFAULT_MATCHES = GEO / "pems04_sensor_road_matches.csv"
DEFAULT_OUTPUT_EDGES = GEO / "pems04_flow_topology_edges.csv"
DEFAULT_OUTPUT_NODES = GEO / "pems04_flow_topology_nodes.csv"
DEFAULT_OUTPUT_JUNCTIONS = GEO / "pems04_flow_topology_junctions.csv"
DEFAULT_SUMMARY = GEO / "pems04_flow_topology_summary.json"
DEFAULT_DISTANCE = ROOT / "data/raw/distance.csv"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
}
CARDINAL_BEARINGS = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm-json", type=Path, default=DEFAULT_OSM)
    parser.add_argument("--nodes", type=Path, default=DEFAULT_NODES)
    parser.add_argument("--sensor-matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--distance", type=Path, default=DEFAULT_DISTANCE)
    parser.add_argument("--output-edges", type=Path, default=DEFAULT_OUTPUT_EDGES)
    parser.add_argument("--output-nodes", type=Path, default=DEFAULT_OUTPUT_NODES)
    parser.add_argument("--output-junctions", type=Path, default=DEFAULT_OUTPUT_JUNCTIONS)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--max-route-km", type=float, default=20.0)
    parser.add_argument("--max-upstream-approaches", type=int, default=4)
    parser.add_argument("--snap-max-meters", type=float, default=300.0)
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


def fetch_osm_if_needed(path: Path, matches_path: Path) -> dict[str, Any]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        node_rows = [
            (float(row["lat"]), float(row["lon"]))
            for row in read_csv(matches_path)
        ]
        padding = 0.02
        bounds = (
            min(lat for lat, _ in node_rows) - padding,
            min(lon for _, lon in node_rows) - padding,
            max(lat for lat, _ in node_rows) + padding,
            max(lon for _, lon in node_rows) + padding,
        )
        bbox = ",".join(f"{value:.6f}" for value in bounds)
        pattern = "|".join(sorted(HIGHWAYS))
        query = (
            f'[out:json][timeout:240];way["highway"~"^({pattern})$"]'
            f"({bbox});out body geom;"
        )
        request = urllib.request.Request(
            OVERPASS_URL,
            data=urllib.parse.urlencode({"data": query}).encode(),
            headers={"User-Agent": "PEMS04FlowTopology/1.0"},
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(request, timeout=300) as response:
            raw = response.read()
        path.write_bytes(raw)
        data = json.loads(raw)
    ways = [item for item in data.get("elements", []) if item.get("type") == "way"]
    missing = sum(not item.get("nodes") for item in ways)
    if missing:
        raise ValueError(
            f"{missing} OSM ways have no original node IDs. Re-fetch with `out body geom` "
            "or pass the topology cache produced by this script."
        )
    return data


def parse_lane_value(value: Any) -> float | None:
    if value in (None, "", "no"):
        return None
    try:
        number = float(str(value).split(";")[0])
    except (ValueError, TypeError):
        return None
    return number if 0.0 < number <= 20.0 else None


def default_lanes(highway: str) -> float:
    if highway.startswith("motorway"):
        return 3.0 if highway == "motorway" else 1.0
    if highway.startswith("trunk"):
        return 2.0 if highway == "trunk" else 1.0
    if highway.startswith("primary"):
        return 2.0 if highway == "primary" else 1.0
    return 1.0


def way_branch_key(tags: dict[str, Any], way_id: int) -> str:
    highway = str(tags.get("highway", ""))
    ref = str(tags.get("ref", "")).strip()
    name = str(tags.get("name", "")).strip()
    if highway.endswith("_link"):
        return f"link:{way_id}"
    if ref:
        return f"ref:{ref}"
    if name:
        return f"name:{name}|{highway}"
    return f"class:{highway}"


def lane_count_for_direction(tags: dict[str, Any], highway: str,
                             direction: str, oneway: str) -> tuple[float, bool]:
    total = parse_lane_value(tags.get("lanes"))
    if oneway in ("yes", "1", "true", "-1"):
        value = total or default_lanes(highway)
        return value, total is not None
    specific_key = "lanes:forward" if direction == "forward" else "lanes:backward"
    specific = parse_lane_value(tags.get(specific_key))
    if specific is not None:
        return specific, True
    if total is not None:
        return max(total / 2.0, 0.5), True
    return default_lanes(highway), False


def bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1r, lat2r = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(lat2r)
    x = math.cos(lat1r) * math.sin(lat2r) - math.sin(lat1r) * math.cos(lat2r) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def corridor_id(freeway: str) -> str:
    parts = freeway.rsplit("-", 1)
    if len(parts) == 2 and parts[1] in CARDINAL_BEARINGS:
        return parts[0]
    return freeway


def angular_difference(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def distance_m(first: dict[str, Any], second: dict[str, Any]) -> float:
    lat1, lon1 = math.radians(float(first["lat"])), math.radians(float(first["lon"]))
    lat2, lon2 = math.radians(float(second["lat"])), math.radians(float(second["lon"]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6_371_000.0 * 2 * math.atan2(math.sqrt(h), math.sqrt(max(1 - h, 0.0)))


def main() -> None:
    args = parse_args()
    started = time.time()
    if args.max_route_km <= 0 or args.max_upstream_approaches <= 0:
        raise SystemExit("Route distance and upstream approach limit must be positive")
    node_rows = read_csv(args.nodes)
    match_rows = {int(row["pems04_node"]): row for row in read_csv(args.sensor_matches)}
    if len(node_rows) != len(match_rows):
        raise ValueError("Benchmark node list and sensor-road match file have different sizes")
    sensors = []
    for row in node_rows:
        index = int(row["pems04_node"])
        match = match_rows.get(index)
        if match is None:
            raise ValueError(f"No OSM road match for benchmark node {index}")
        sensors.append({
            "sensor_index": index,
            "station_id": int(row["pems_station_id"]),
            "lat": float(match["lat"]),
            "lon": float(match["lon"]),
            "freeway": match["freeway"],
            "direction": match["direction"],
            "osm_way_id": int(match["osm_way_id"]),
            "snap_distance_m": float(match["nearest_road_distance_m"]),
        })
    sensors.sort(key=lambda item: item["sensor_index"])
    if any(sensor["snap_distance_m"] > args.snap_max_meters for sensor in sensors):
        raise ValueError("At least one benchmark sensor is farther than the OSM snap limit")

    osm = fetch_osm_if_needed(args.osm_json, args.sensor_matches)
    ways = [item for item in osm["elements"] if item.get("type") == "way"]
    way_by_id = {int(way["id"]): way for way in ways}
    node_coords: dict[int, tuple[float, float]] = {}
    edge_store: dict[tuple[int, int], dict[str, Any]] = {}
    print(f"Building directed OSM graph from {len(ways):,} ways…", flush=True)
    for way in ways:
        tags = way.get("tags", {})
        highway = str(tags.get("highway", ""))
        if highway not in HIGHWAYS:
            continue
        ids = [int(value) for value in way.get("nodes", [])]
        geom = way.get("geometry", [])
        if len(ids) != len(geom) or len(ids) < 2:
            continue
        for node_id, point in zip(ids, geom):
            node_coords[node_id] = (float(point["lat"]), float(point["lon"]))
        oneway = str(tags.get("oneway", "")).lower()
        branch_key = way_branch_key(tags, int(way["id"]))
        for index, (u0, v0) in enumerate(zip(ids, ids[1:])):
            if u0 == v0:
                continue
            a, b = geom[index], geom[index + 1]
            length = distance_m(a, b)
            base = {
                "length_m": length,
                "way_id": int(way["id"]),
                "highway": highway,
                "ref": str(tags.get("ref", "")),
                "name": str(tags.get("name", "")),
                "oneway": oneway,
                "branch_key": branch_key,
                "lanes_known": False,
            }
            if oneway == "-1":
                lane_count, known = lane_count_for_direction(tags, highway, "backward", oneway)
                meta = {**base, "lanes": lane_count, "lanes_known": known}
                edge_store[(v0, u0)] = meta
            else:
                lane_count, known = lane_count_for_direction(tags, highway, "forward", oneway)
                meta = {**base, "lanes": lane_count, "lanes_known": known}
                edge_store[(u0, v0)] = meta
            if oneway not in ("yes", "1", "true", "-1"):
                lane_count, known = lane_count_for_direction(tags, highway, "backward", oneway)
                reverse_meta = {**base, "lanes": lane_count, "lanes_known": known}
                edge_store[(v0, u0)] = reverse_meta

    if not edge_store:
        raise ValueError("No directed OSM road links were created")

    # Locate each sensor on its matched way and split that directed road segment.
    arcs: dict[tuple[int, int], dict[str, Any]] = dict(edge_store)
    sensor_snaps: dict[int, dict[str, Any]] = {}
    for offset, sensor in enumerate(sensors):
        way = way_by_id[sensor["osm_way_id"]]
        ids = [int(value) for value in way["nodes"]]
        geom = way["geometry"]
        lat, lon = sensor["lat"], sensor["lon"]
        cos_lat = math.cos(math.radians(lat))
        best = None
        for index, (a, b) in enumerate(zip(geom, geom[1:])):
            ax = (float(a["lon"]) - lon) * 111_320.0 * cos_lat
            ay = (float(a["lat"]) - lat) * 110_540.0
            bx = (float(b["lon"]) - lon) * 111_320.0 * cos_lat
            by = (float(b["lat"]) - lat) * 110_540.0
            dx, dy = bx - ax, by - ay
            fraction = min(1.0, max(0.0, -(ax * dx + ay * dy) / max(dx * dx + dy * dy, 1e-9)))
            snap_dist = math.hypot(ax + fraction * dx, ay + fraction * dy)
            if best is None or snap_dist < best["snap_m"]:
                raw_bearing = bearing_degrees(
                    float(a["lat"]), float(a["lon"]), float(b["lat"]), float(b["lon"]),
                )
                tags = way.get("tags", {})
                oneway = str(tags.get("oneway", "")).lower()
                if oneway == "-1":
                    road_from, road_to = ids[index + 1], ids[index]
                    travel_bearing = (raw_bearing + 180.0) % 360.0
                    lane_direction = "backward"
                else:
                    road_from, road_to = ids[index], ids[index + 1]
                    travel_bearing = raw_bearing
                    lane_direction = "forward"
                if oneway not in ("yes", "1", "true", "-1"):
                    expected = CARDINAL_BEARINGS.get(sensor["direction"])
                    if expected is not None and angular_difference(
                        (raw_bearing + 180.0) % 360.0, expected,
                    ) < angular_difference(raw_bearing, expected):
                        road_from, road_to = ids[index + 1], ids[index]
                        travel_bearing = (raw_bearing + 180.0) % 360.0
                        lane_direction = "backward"
                expected = CARDINAL_BEARINGS.get(sensor["direction"])
                alignment = angular_difference(travel_bearing, expected) if expected is not None else 0.0
                length = distance_m(a, b)
                lanes, lanes_known = lane_count_for_direction(
                    tags, str(tags.get("highway", "")), lane_direction, oneway,
                )
                best = {
                    "segment_index": index, "fraction": fraction, "snap_m": snap_dist,
                    "snap_lat": float(a["lat"]) + fraction * (float(b["lat"]) - float(a["lat"])),
                    "snap_lon": float(a["lon"]) + fraction * (float(b["lon"]) - float(a["lon"])),
                    "from_node": road_from, "to_node": road_to, "length_m": length,
                    "travel_bearing": travel_bearing, "direction_alignment_deg": alignment,
                    "lanes": lanes, "lanes_known": lanes_known,
                    "highway": str(tags.get("highway", "")),
                    "ref": str(tags.get("ref", "")),
                    "name": str(tags.get("name", "")),
                    "oneway": oneway, "branch_key": way_branch_key(tags, sensor["osm_way_id"]),
                }
        if best is None:
            raise ValueError(f"Could not project PEMS04 node {sensor['sensor_index']} onto its OSM way")
        if best["snap_m"] > args.snap_max_meters:
            raise ValueError(f"PEMS04 node {sensor['sensor_index']} has a weak OSM snap")
        sensor_node = len(node_coords) + offset
        u, v, frac, length = best["from_node"], best["to_node"], best["fraction"], best["length_m"]
        before, after = max(frac * length, 0.001), max((1 - frac) * length, 0.001)
        snap_meta = {
            "length_m": before, "way_id": sensor["osm_way_id"],
            "highway": best["highway"], "ref": best["ref"], "name": best["name"],
            "oneway": best["oneway"], "branch_key": best["branch_key"],
            "lanes": best["lanes"], "lanes_known": best["lanes_known"],
            "kind": "sensor_snap",
        }
        arcs[(u, sensor_node)] = snap_meta
        arcs[(sensor_node, v)] = {**snap_meta, "length_m": after}
        sensor_snaps[sensor["sensor_index"]] = {
            **sensor, **best, "sensor_graph_node": sensor_node,
        }

    # Branch counts aggregate continuous pieces of the same named route, avoiding
    # treating every two-way road vertex as a merge or split.
    outgoing: dict[int, dict[str, float]] = defaultdict(dict)
    outgoing_known: dict[int, dict[str, bool]] = defaultdict(dict)
    outgoing_highways: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    outgoing_refs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    incoming: dict[int, set[str]] = defaultdict(set)
    incoming_lanes: dict[int, dict[str, float]] = defaultdict(dict)
    incoming_highways: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    incoming_refs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    out_edges: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for (u, v), meta in arcs.items():
        if u not in node_coords or v not in node_coords:
            continue
        branch = meta["branch_key"]
        outgoing[u][branch] = max(outgoing[u].get(branch, 0.0), float(meta["lanes"]))
        outgoing_known[u][branch] = outgoing_known[u].get(branch, False) or bool(meta["lanes_known"])
        outgoing_highways[u][branch].add(str(meta["highway"]))
        if meta.get("ref"):
            outgoing_refs[u][branch].add(str(meta["ref"]))
        incoming[v].add(branch)
        incoming_lanes[v][branch] = max(incoming_lanes[v].get(branch, 0.0), float(meta["lanes"]))
        incoming_highways[v][branch].add(str(meta["highway"]))
        if meta.get("ref"):
            incoming_refs[v][branch].add(str(meta["ref"]))
        out_edges[u].append((v, meta))

    def is_controlled_branch(branches: dict[str, set[str]], refs: dict[str, set[str]]) -> bool:
        if len(branches) < 2:
            return False
        highway_values = {highway for values in branches.values() for highway in values}
        has_link = any(value.endswith("_link") for value in highway_values)
        has_mainline = any(not value.endswith("_link") for value in highway_values)
        distinct_route_refs = {
            ref for key, values in refs.items()
            if not key.startswith("link:") for ref in values
        }
        return (has_link and has_mainline) or len(distinct_route_refs) > 1

    split_nodes = {
        node for node, branches in outgoing.items()
        if is_controlled_branch(outgoing_highways[node], outgoing_refs[node])
    }
    merge_nodes = {
        node for node, branches in incoming.items()
        if is_controlled_branch(incoming_highways[node], incoming_refs[node])
    }

    # Convert to a directed sparse graph for routes and predecessor paths.
    all_osm_node_ids = sorted(node_coords)
    node_index = {node_id: index for index, node_id in enumerate(all_osm_node_ids)}
    sensor_index_offset = len(node_index)
    sensor_node_by_index = {
        sensor_index: sensor_index_offset + offset
        for offset, sensor_index in enumerate(sorted(sensor_snaps))
    }
    virtual_id_to_graph_index = {
        len(node_coords) + offset: sensor_index_offset + offset
        for offset, _sensor_index in enumerate(sorted(sensor_snaps))
    }
    graph_node_coordinates: dict[int, tuple[float, float]] = {
        node_index[node_id]: (lon, lat)
        for node_id, (lat, lon) in node_coords.items()
    }
    for sensor_id, graph_index in sensor_node_by_index.items():
        snap = sensor_snaps[sensor_id]
        graph_node_coordinates[graph_index] = (float(snap["snap_lon"]), float(snap["snap_lat"]))
    graph_rows, graph_cols, graph_weights = [], [], []
    graph_meta: dict[tuple[int, int], dict[str, Any]] = {}
    for (u_id, v_id), meta in arcs.items():
        u = node_index.get(u_id, virtual_id_to_graph_index.get(u_id))
        v = node_index.get(v_id, virtual_id_to_graph_index.get(v_id))
        if u is None or v is None:
            continue
        candidate = {**meta, "from_osm_node": u_id, "to_osm_node": v_id}
        old = graph_meta.get((u, v))
        if old is None or candidate["length_m"] < old["length_m"]:
            graph_meta[(u, v)] = candidate
    for (u, v), meta in graph_meta.items():
        graph_rows.append(u)
        graph_cols.append(v)
        graph_weights.append(float(meta["length_m"]))
    matrix = coo_matrix(
        (np.asarray(graph_weights, dtype=np.float64),
         (np.asarray(graph_rows, dtype=np.int32), np.asarray(graph_cols, dtype=np.int32))),
        shape=(len(node_index) + len(sensor_snaps),) * 2,
    ).tocsr()

    # Junction branch lane priors are derived from the downstream branch group.
    outgoing_lane_share: dict[tuple[int, str], tuple[float, bool]] = {}
    for node in split_nodes:
        branches = outgoing[node]
        total_known = sum(branches.values())
        all_lanes_known = all(outgoing_known[node].get(branch, False) for branch in branches)
        for branch, lanes in branches.items():
            outgoing_lane_share[(node, branch)] = (
                lanes / total_known if total_known > 0 else 1.0 / len(branches),
                total_known > 0 and all_lanes_known,
            )

    benchmark_ids = sorted(sensor_snaps)
    max_route_m = args.max_route_km * 1000.0
    selected_by_target: dict[int, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    route_counts: Counter[str] = Counter()
    print(
        f"Directed graph: {matrix.shape[0]:,} nodes, {matrix.nnz:,} arcs; "
        f"finding upstream approaches for {len(benchmark_ids)} sensors…",
        flush=True,
    )
    for source_number, source in enumerate(benchmark_ids, start=1):
        source_pos = sensor_node_by_index[source]
        distances, predecessors = dijkstra(
            matrix, directed=True, indices=source_pos,
            return_predecessors=True,
        )
        source_sensor = sensor_snaps[source]
        for target in benchmark_ids:
            if target == source:
                continue
            target_pos = sensor_node_by_index[target]
            route_distance = float(distances[target_pos])
            if not math.isfinite(route_distance) or route_distance <= 0 or route_distance > max_route_m:
                continue
            path = [target_pos]
            current = target_pos
            for _ in range(matrix.shape[0]):
                if current == source_pos:
                    break
                previous = int(predecessors[current])
                if previous < 0 or previous == current:
                    path = []
                    break
                path.append(previous)
                current = previous
            if not path or path[-1] != source_pos:
                continue
            path.reverse()
            route_geometry = []
            for graph_node in path:
                point = graph_node_coordinates.get(graph_node)
                if point is None:
                    continue
                coordinate = [round(float(point[0]), 7), round(float(point[1]), 7)]
                if not route_geometry or coordinate != route_geometry[-1]:
                    route_geometry.append(coordinate)
            route_osm_node_ids = [
                str(all_osm_node_ids[graph_node])
                for graph_node in path if graph_node < sensor_index_offset
            ]
            intermediate_sensors = [
                node for node in path[1:-1]
                if node >= sensor_index_offset
            ]
            if intermediate_sensors:
                continue

            path_edges = [
                graph_meta.get((u, v)) for u, v in zip(path, path[1:])
            ]
            path_edges = [meta for meta in path_edges if meta is not None and meta.get("kind") != "sensor_snap"]
            split_count = merge_count = 0
            final_split_share = 1.0
            final_split_known = False
            final_split_distance = float("inf")
            final_split_node = ""
            final_split_branch = ""
            final_merge_distance = float("inf")
            path_refs, path_highways = set(), set()
            split_path_nodes, merge_path_nodes = set(), set()
            walked_m = 0.0
            for u, v, meta in zip(path, path[1:], [graph_meta.get((u, v)) for u, v in zip(path, path[1:])]):
                if meta is None or meta.get("kind") == "sensor_snap":
                    continue
                osm_u = int(meta["from_osm_node"])
                osm_v = int(meta["to_osm_node"])
                if osm_u in split_nodes:
                    split_count += 1
                    split_path_nodes.add(osm_u)
                    share, known = outgoing_lane_share.get((osm_u, meta["branch_key"]), (1.0, False))
                    distance_to_target = max(route_distance - walked_m, 0.0)
                    if distance_to_target < final_split_distance:
                        final_split_distance = distance_to_target
                        final_split_share = share
                        final_split_known = known
                        final_split_node = osm_u
                        final_split_branch = meta["branch_key"]
                if osm_v in merge_nodes:
                    merge_count += 1
                    merge_path_nodes.add(osm_v)
                    final_merge_distance = min(
                        final_merge_distance,
                        max(route_distance - walked_m - float(meta["length_m"]), 0.0),
                    )
                if meta.get("ref"):
                    path_refs.add(meta["ref"])
                if meta.get("highway"):
                    path_highways.add(meta["highway"])
                walked_m += float(meta["length_m"])

            target_sensor = sensor_snaps[target]
            same_freeway = corridor_id(source_sensor["freeway"]) == corridor_id(target_sensor["freeway"])
            same_corridor = same_freeway and source_sensor["direction"] == target_sensor["direction"]
            has_connector = any(value.endswith("_link") for value in path_highways)
            branch_near_target = min(final_split_distance, final_merge_distance) <= 5_000.0
            if same_freeway and not same_corridor:
                continue
            if not same_corridor and not (has_connector and branch_near_target):
                continue

            use_lane_share = final_split_distance <= 5_000.0
            lane_share_prior = final_split_share if use_lane_share else 1.0
            lane_share_known = final_split_known if use_lane_share else False

            route_class = (
                "merge_and_split" if merge_count and split_count else
                "merge" if merge_count else
                "split" if split_count else "corridor"
            )
            approach_key = (source_sensor["freeway"], source_sensor["direction"])
            candidate = {
                "from_sensor": source,
                "to_sensor": target,
                "route_distance_m": round(route_distance, 2),
                "upstream_lanes": round(float(source_sensor["lanes"]), 2),
                "downstream_lanes": round(float(target_sensor["lanes"]), 2),
                "upstream_lanes_known": source_sensor["lanes_known"],
                "downstream_lanes_known": target_sensor["lanes_known"],
                "split_count": split_count,
                "merge_count": merge_count,
                "lane_share_prior": round(float(np.clip(lane_share_prior, 0.05, 1.0)), 5),
                "lane_share_known": lane_share_known,
                "last_split_node": final_split_node if use_lane_share else "",
                "last_split_branch": final_split_branch if use_lane_share else "",
                "last_split_distance_to_target_m": round(final_split_distance, 2)
                if use_lane_share else "",
                "merge_distance_to_target_m": round(final_merge_distance, 2)
                if math.isfinite(final_merge_distance) else "",
                "upstream_route": source_sensor["freeway"],
                "downstream_route": target_sensor["freeway"],
                "upstream_corridor": corridor_id(source_sensor["freeway"]),
                "downstream_corridor": corridor_id(target_sensor["freeway"]),
                "upstream_direction": source_sensor["direction"],
                "downstream_direction": target_sensor["direction"],
                "route_refs": ";".join(sorted(path_refs)),
                "route_osm_node_ids": ";".join(route_osm_node_ids),
                "route_geometry": json.dumps(route_geometry, separators=(",", ":")),
                "split_node_ids": ";".join(str(node_id) for node_id in sorted(split_path_nodes)),
                "merge_node_ids": ";".join(str(node_id) for node_id in sorted(merge_path_nodes)),
                "route_class": route_class,
                "same_corridor": same_corridor,
                "has_connector": has_connector,
            }
            old = selected_by_target[target].get(approach_key)
            if old is None or route_distance < old["route_distance_m"]:
                selected_by_target[target][approach_key] = candidate
            route_counts[route_class] += 1
        if source_number % 32 == 0:
            print(f"Routed upstream from {source_number}/{len(benchmark_ids)} sensors", flush=True)

    topology_edges = []
    approach_counts = Counter()
    for target, approaches in selected_by_target.items():
        ordered = sorted(
            approaches.values(),
            key=lambda row: (
                not row["same_corridor"], row["route_distance_m"], row["from_sensor"],
            ),
        )[:args.max_upstream_approaches]
        topology_edges.extend(ordered)
        approach_counts[len(ordered)] += 1
    topology_edges.sort(key=lambda row: (row["to_sensor"], row["route_distance_m"], row["from_sensor"]))
    if not topology_edges:
        raise ValueError("No directed upstream sensor relationships were found")
    edge_columns = list(topology_edges[0])
    write_csv(args.output_edges, topology_edges, edge_columns)

    node_rows = []
    for sensor in sensors:
        snap = sensor_snaps[sensor["sensor_index"]]
        way = way_by_id[sensor["osm_way_id"]]
        tags = way.get("tags", {})
        node_rows.append({
            "sensor_index": sensor["sensor_index"],
            "station_id": sensor["station_id"],
            "freeway": sensor["freeway"],
            "direction": sensor["direction"],
            "lat": sensor["lat"],
            "lon": sensor["lon"],
            "osm_way_id": sensor["osm_way_id"],
            "osm_ref": str(tags.get("ref", "")),
            "osm_highway": str(tags.get("highway", "")),
            "osm_oneway": str(tags.get("oneway", "")),
            "osm_lanes": parse_lane_value(tags.get("lanes")) or "",
            "travel_lanes": round(float(snap["lanes"]), 2),
            "lanes_known": snap["lanes_known"],
            "snap_distance_m": round(float(snap["snap_m"]), 2),
            "direction_alignment_deg": round(float(snap["direction_alignment_deg"]), 2),
            "sensor_incoming_approaches": len(selected_by_target.get(sensor["sensor_index"], {})),
            "sensor_upstream_connections": sum(
                row["from_sensor"] == sensor["sensor_index"] for row in topology_edges
            ),
        })
    write_csv(args.output_nodes, node_rows, list(node_rows[0]))

    junction_rows = []
    for node_id in sorted(split_nodes | merge_nodes):
        lat, lon = node_coords[node_id]
        ins = incoming.get(node_id, set())
        outs = outgoing.get(node_id, {})
        kind = "merge_and_split" if len(ins) > 1 and len(outs) > 1 else "merge" if len(ins) > 1 else "split"
        junction_rows.append({
            "osm_node_id": node_id,
            "lat": lat,
            "lon": lon,
            "junction_type": kind,
            "incoming_road_groups": len(ins),
            "outgoing_road_groups": len(outs),
            "incoming_lanes": round(sum(incoming_lanes.get(node_id, {}).values()), 2),
            "outgoing_lanes": round(sum(outs.values()), 2),
            "outgoing_lane_groups": json.dumps(outs, sort_keys=True),
        })
    junction_columns = [
        "osm_node_id", "lat", "lon", "junction_type", "incoming_road_groups",
        "outgoing_road_groups", "incoming_lanes", "outgoing_lanes", "outgoing_lane_groups",
    ]
    write_csv(args.output_junctions, junction_rows, junction_columns)

    lane_known = sum(bool(sensor_snaps[item["sensor_index"]]["lanes_known"]) for item in sensors)
    bearing_errors = [float(sensor_snaps[item["sensor_index"]]["direction_alignment_deg"]) for item in sensors]
    summary = {
        "benchmark_sensor_count": len(sensors),
        "osm_way_count": len(ways),
        "directed_road_arc_count": len(edge_store),
        "osm_node_count": len(node_index),
        "topology_junction_count": len(junction_rows),
        "split_junction_count": sum(row["junction_type"] in ("split", "merge_and_split") for row in junction_rows),
        "merge_junction_count": sum(row["junction_type"] in ("merge", "merge_and_split") for row in junction_rows),
        "sensor_lane_tags_present": lane_known,
        "median_sensor_snap_distance_m": float(np.median([sensor_snaps[s["sensor_index"]]["snap_m"] for s in sensors])),
        "median_direction_alignment_deg": float(np.median(bearing_errors)),
        "direction_alignment_p95_deg": float(np.percentile(bearing_errors, 95)),
        "topology_edge_count": len(topology_edges),
        "targets_with_upstream_approach": len(selected_by_target),
        "upstream_approach_count_distribution": dict(sorted(approach_counts.items())),
        "topology_class_counts": dict(Counter(row["route_class"] for row in topology_edges)),
        "max_route_km": args.max_route_km,
        "max_upstream_approaches": args.max_upstream_approaches,
        "junction_groups_are_derived_from": "OSM node IDs, directed highway ways, route refs, link ways, and lane tags",
        "flow_share_prior": "lane share of the last mapped split within 5 km of the target; 1.0 when there is no nearby split",
        "osm_source": "OpenStreetMap Overpass API; © OpenStreetMap contributors (ODbL)",
        "elapsed_seconds": round(time.time() - started, 2),
        "outputs": {
            "edges": str(args.output_edges),
            "sensor_nodes": str(args.output_nodes),
            "junctions": str(args.output_junctions),
        },
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Precomputed {len(topology_edges)} directed sensor routes for "
        f"{len(selected_by_target)}/{len(sensors)} targets; {len(junction_rows)} split/merge nodes.",
        flush=True,
    )
    print(f"Sensor lane tags: {lane_known}/{len(sensors)}; median direction alignment {np.median(bearing_errors):.1f}°")
    print(f"Output: {args.output_edges}")
    print(f"Summary: {args.output_summary}")


if __name__ == "__main__":
    main()
