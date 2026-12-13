"""Replay historical PEMS04 readings over all mapped benchmark sensors."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/pems04.npz"
GEO_DIR = ROOT / "data/geo"
COORDINATES_PATH = GEO_DIR / "coordinates_PEMS04.csv"
LOCATIONS_PATH = GEO_DIR / "pems04_sensor_locations.csv"
BENCHMARK_NODES_PATH = GEO_DIR / "pems04_benchmark_sensor_nodes.csv"
OSM_EDGES_PATH = GEO_DIR / "pems04_osm_validated_edges.csv"
SENSOR_COUNT = 266
FLOW_CHANNEL, OCCUPANCY_CHANNEL, SPEED_CHANNEL = 0, 1, 2


@st.cache_data(show_spinner="Loading PEMS04 and sensor coordinates…")
def load_demo_data() -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
]:
    with np.load(DATA_PATH, allow_pickle=False) as data:
        tensor = np.asarray(data["data"], dtype=np.float32)
    if tensor.ndim != 3 or tensor.shape[1] < 307 or tensor.shape[2] < 3:
        raise ValueError(f"Unexpected PEMS04 tensor shape: {tensor.shape}")

    with LOCATIONS_PATH.open(newline="", encoding="utf-8") as fp:
        previously_mapped = list(csv.DictReader(fp))
    location_by_index = {int(row["sensor_index"]): row for row in previously_mapped}
    with BENCHMARK_NODES_PATH.open(newline="", encoding="utf-8") as fp:
        benchmark_nodes = list(csv.DictReader(fp))
    if len(benchmark_nodes) != SENSOR_COUNT:
        raise ValueError(
            f"Expected {SENSOR_COUNT} benchmark nodes, found {len(benchmark_nodes)}."
        )

    coordinates: dict[str, dict[str, str]] = {}
    coordinates_by_location: dict[tuple[str, str], list[dict[str, str]]] = {}
    with COORDINATES_PATH.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["district"] == "PEMS04" and row["year"] == "2018":
                station_id = row["sensor_id"]
                if station_id in coordinates:
                    raise ValueError(
                        f"Duplicate 2018 coordinate rows for station {station_id}."
                    )
                coordinates[station_id] = row
                coordinates_by_location.setdefault(
                    (row["lat"], row["lon"]), []
                ).append(row)

    sensors: list[dict[str, Any]] = []
    for node in benchmark_nodes:
        sensor_index = int(node["pems04_node"])
        row = location_by_index.get(sensor_index)
        if row is None:
            raise ValueError(f"No geographic match for PEMS04 node {sensor_index}.")
        station_id = str(int(node["pems_station_id"]))
        if station_id != str(int(row["pems_station_id"])):
            raise ValueError(f"Station-ID crosswalk mismatch for PEMS04 node {sensor_index}.")
        coordinate = coordinates.get(station_id)
        if coordinate is None:
            raise ValueError(
                f"Station {station_id} has no 2018 row in {COORDINATES_PATH.name}."
            )
        sensors.append(
            {
                "sensor_index": int(row["sensor_index"]),
                "station_id": int(station_id),
                "lat": float(coordinate["lat"]),
                "lon": float(coordinate["lon"]),
                "coordinate_source": coordinate["lat_lon_source"],
                "coordinate_snapshot": coordinate["dated_snapshot"],
            }
        )
    sensors.sort(key=lambda sensor: sensor["sensor_index"])
    sensor_indexes = {sensor["sensor_index"] for sensor in sensors}
    sensors_by_station = {sensor["station_id"]: sensor for sensor in sensors}

    # Prefer a colocated pair that includes one benchmark sensor and a
    # second station that has coordinates but no column in the PEMS04 tensor.
    duplicate_pairs: list[tuple[int, int, list[dict[str, Any]]]] = []
    for (lat, lon), rows in coordinates_by_location.items():
        if len(rows) < 2:
            continue
        replay_rows = [
            row for row in rows if int(row["sensor_id"]) in sensors_by_station
        ]
        coordinate_only_rows = [
            row for row in rows if int(row["sensor_id"]) not in sensors_by_station
        ]
        if not replay_rows or not coordinate_only_rows:
            continue
        replay_row = min(replay_rows, key=lambda row: int(row["sensor_id"]))
        coordinate_only_row = min(
            coordinate_only_rows, key=lambda row: int(row["sensor_id"])
        )
        replay_sensor = sensors_by_station[int(replay_row["sensor_id"])]
        pair = [
            {
                "station_id": int(replay_row["sensor_id"]),
                "sensor_index": replay_sensor["sensor_index"],
                "lat": float(lat),
                "lon": float(lon),
                "role": "PEMS04 replay node",
                "coordinate_source": replay_row["lat_lon_source"],
                "coordinate_snapshot": replay_row["dated_snapshot"],
            },
            {
                "station_id": int(coordinate_only_row["sensor_id"]),
                "sensor_index": None,
                "lat": float(lat),
                "lon": float(lon),
                "role": "Coordinate record only · no tensor column",
                "coordinate_source": coordinate_only_row["lat_lon_source"],
                "coordinate_snapshot": coordinate_only_row["dated_snapshot"],
            },
        ]
        duplicate_pairs.append(
            (int(replay_row["sensor_id"]), int(coordinate_only_row["sensor_id"]), pair)
        )
    if not duplicate_pairs:
        raise ValueError(
            "No exact duplicate coordinate pair found with a benchmark replay sensor."
        )
    coincident_pair = min(duplicate_pairs, key=lambda candidate: candidate[:2])[2]

    with OSM_EDGES_PATH.open(newline="", encoding="utf-8") as fp:
        all_edges = list(csv.DictReader(fp))
    edges = [
        {
            "from_sensor": int(row["from"]),
            "to_sensor": int(row["to"]),
            "road_affinity": float(row["cost"]),
            "validation_status": row["validation_status"],
            "route_ratio": float(row["route_ratio"])
            if row["route_ratio"]
            else None,
        }
        for row in all_edges
        if int(row["from"]) in sensor_indexes
        and int(row["to"]) in sensor_indexes
    ]
    # CARTO tiles render the OSM roads. Shipping full-area GeoJSON would resend
    # megabytes on every live replay update.
    roads = {"type": "FeatureCollection", "features": []}
    return tensor, sensors, edges, roads, coincident_pair


def safe_value(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def flow_color(value: float | None, limit: float) -> list[int]:
    amount = 0.0 if value is None else max(0.0, min(1.0, value / max(limit, 1.0)))
    return [
        int(70 + 175 * amount),
        int(105 - 45 * amount),
        int(185 - 95 * amount),
        225,
    ]


def make_deck(
    tick: int,
    tensor: np.ndarray,
    sensors: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    roads: dict[str, Any],
    selected_sensor: int,
) -> pdk.Deck:
    indexes = [sensor["sensor_index"] for sensor in sensors]
    flows = tensor[tick, indexes, FLOW_CHANNEL]
    flow_limit = max(float(np.nanpercentile(flows, 95)), 1.0)
    by_index = {sensor["sensor_index"]: sensor for sensor in sensors}

    node_data = []
    for sensor in sensors:
        index = sensor["sensor_index"]
        flow = safe_value(tensor[tick, index, FLOW_CHANNEL])
        speed = safe_value(tensor[tick, index, SPEED_CHANNEL])
        occupancy = safe_value(tensor[tick, index, OCCUPANCY_CHANNEL])
        ratio = 0.0 if flow is None else max(0.0, min(1.0, flow / flow_limit))
        node_data.append(
            {
                "position": [sensor["lon"], sensor["lat"]],
                "sensor_index": index,
                "station_id": sensor["station_id"],
                "flow": flow,
                "speed": speed,
                "occupancy": occupancy,
                "radius": 42 + 34 * ratio,
                "fill": flow_color(flow, flow_limit),
                "stroke": [255, 255, 255, 255]
                if index == selected_sensor
                else [37, 50, 69, 255],
            }
        )

    edge_data = []
    for edge in edges:
        source = by_index[edge["from_sensor"]]
        target = by_index[edge["to_sensor"]]
        source_flow = safe_value(tensor[tick, edge["from_sensor"], FLOW_CHANNEL])
        edge_data.append(
            {
                "source_position": [source["lon"], source["lat"]],
                "target_position": [target["lon"], target["lat"]],
                "source_sensor": edge["from_sensor"],
                "target_sensor": edge["to_sensor"],
                "flow": source_flow,
                "road_affinity": edge["road_affinity"],
                "validation_status": edge["validation_status"],
                "route_ratio": edge["route_ratio"],
                "color": flow_color(source_flow, flow_limit),
            }
        )

    latitudes = [sensor["lat"] for sensor in sensors]
    longitudes = [sensor["lon"] for sensor in sensors]
    view = pdk.ViewState(
        latitude=(min(latitudes) + max(latitudes)) / 2,
        longitude=(min(longitudes) + max(longitudes)) / 2,
        zoom=8.1,
        pitch=0,
        bearing=0,
    )
    layers = [
        pdk.Layer(
            "GeoJsonLayer",
            data=roads,
            stroked=True,
            filled=False,
            get_line_color=[116, 137, 161, 190],
            get_line_width=2,
            line_width_min_pixels=1,
            pickable=False,
        ),
        pdk.Layer(
            "LineLayer",
            data=edge_data,
            get_source_position="source_position",
            get_target_position="target_position",
            get_color="color",
            get_width=2.5,
            width_min_pixels=1,
            pickable=True,
            auto_highlight=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=node_data,
            get_position="position",
            get_radius="radius",
            get_fill_color="fill",
            get_line_color="stroke",
            get_line_width=2,
            line_width_min_pixels=1,
            radius_min_pixels=6,
            radius_max_pixels=16,
            stroked=True,
            pickable=True,
            auto_highlight=True,
        ),
    ]
    return pdk.Deck(
        layers=layers,
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={
            "html": (
                "<b>PEMS node {sensor_index}</b> · station {station_id}"
                "<br/>Flow: {flow} vehicles / 5 min"
                "<br/>Speed: {speed} mph · occupancy: {occupancy}"
            ),
            "style": {"backgroundColor": "#122033", "color": "white"},
        },
    )


def make_coincident_deck(
    pair: list[dict[str, Any]], roads: dict[str, Any]
) -> pdk.Deck:
    replay_sensor, coordinate_only_sensor = pair
    lat, lon = replay_sensor["lat"], replay_sensor["lon"]
    replay_marker = {
        "position": [lon, lat],
        "station_id": replay_sensor["station_id"],
        "role": replay_sensor["role"],
        "sensor_index": replay_sensor["sensor_index"],
        "flow": replay_sensor.get("flow"),
        "exact_coordinate": f"{lat:.6f}, {lon:.6f}",
    }
    coordinate_only_marker = {
        "position": [lon, lat],
        "station_id": coordinate_only_sensor["station_id"],
        "role": coordinate_only_sensor["role"],
        "sensor_index": "—",
        "flow": "No tensor reading",
        "exact_coordinate": f"{lat:.6f}, {lon:.6f}",
    }
    layers = [
        pdk.Layer(
            "GeoJsonLayer",
            data=roads,
            stroked=True,
            filled=False,
            get_line_color=[116, 137, 161, 190],
            get_line_width=2,
            line_width_min_pixels=1,
            pickable=False,
        ),
        # The two circles are concentric symbols at the identical coordinate;
        # their radii differ only so both coincident records remain visible.
        pdk.Layer(
            "ScatterplotLayer",
            data=[coordinate_only_marker],
            get_position="position",
            get_radius=170,
            get_fill_color=[255, 177, 70, 32],
            get_line_color=[255, 177, 70, 255],
            get_line_width=5,
            line_width_min_pixels=2,
            radius_min_pixels=18,
            radius_max_pixels=40,
            stroked=True,
            pickable=True,
            auto_highlight=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=[replay_marker],
            get_position="position",
            get_radius=76,
            get_fill_color=[42, 132, 246, 230],
            get_line_color=[255, 255, 255, 255],
            get_line_width=4,
            line_width_min_pixels=2,
            radius_min_pixels=10,
            radius_max_pixels=24,
            stroked=True,
            pickable=True,
            auto_highlight=True,
        ),
    ]
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=lat, longitude=lon, zoom=15.5, pitch=0, bearing=0
        ),
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={
            "html": (
                "<b>Station {station_id}</b><br/>{role}"
                "<br/>PEMS node: {sensor_index} · Flow: {flow}"
                "<br/>Exact coordinate: {exact_coordinate}"
            ),
            "style": {"backgroundColor": "#122033", "color": "white"},
        },
    )


st.set_page_config(
    page_title="PEMS04 · Benchmark Sensor Replay",
    page_icon="🛣️",
    layout="wide",
)

try:
    tensor, sensors, edges, roads, coincident_pair = load_demo_data()
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(f"Could not load the full benchmark map: {exc}")
    st.stop()

total_ticks = tensor.shape[0]
sensor_options = {
    f"Node {sensor['sensor_index']} · PeMS {sensor['station_id']}": sensor[
        "sensor_index"
    ]
    for sensor in sensors
}

st.title("PEMS04 · Full benchmark sensor replay")
st.caption(
    f"{len(sensors)} CA-HIS benchmark sensors across the Bay Area · five-minute historical "
    "readings replayed at an accelerated pace. "
    "This is a demo stream, not current roadway telemetry."
)

with st.sidebar:
    st.subheader("Replay controls")
    autoplay = st.checkbox("Auto-play", value=True, key="autoplay")
    pace = st.slider(
        "Seconds per five-minute tick", min_value=0.5, max_value=5.0, value=1.0, step=0.5
    )
    start_at = st.number_input(
        "Jump to tick", min_value=0, max_value=total_ticks - 1, value=0, step=1
    )
    if st.button("Jump", width="stretch"):
        st.session_state.tick = int(start_at)
    if st.button("Reset replay", width="stretch"):
        st.session_state.tick = 0
        st.session_state.loop_count = 0
    selected_label = st.selectbox("Inspect sensor", list(sensor_options))
    st.markdown("---")
    st.caption(
        "Showing all benchmark-eligible sensor positions. Graph links are retained from the "
        "PEMS04 distance graph after conservative OpenStreetMap connectivity checks."
    )

if "tick" not in st.session_state:
    st.session_state.tick = 0
if "loop_count" not in st.session_state:
    st.session_state.loop_count = 0

selected_sensor = sensor_options[selected_label]
selected = next(sensor for sensor in sensors if sensor["sensor_index"] == selected_sensor)
status = st.empty()


@st.fragment(run_every=f"{pace:g}s" if autoplay else None)
def render_stream() -> None:
    tick = int(st.session_state.tick) % total_ticks
    event_time = datetime(2018, 1, 1) + timedelta(minutes=5 * tick)
    flow = safe_value(tensor[tick, selected_sensor, FLOW_CHANNEL])
    speed = safe_value(tensor[tick, selected_sensor, SPEED_CHANNEL])
    occupancy = safe_value(tensor[tick, selected_sensor, OCCUPANCY_CHANNEL])

    status.caption(
        f"Tick {tick:,} / {total_ticks - 1:,} · simulated time "
        f"{event_time:%Y-%m-%d %H:%M} · replay loop {st.session_state.loop_count}"
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected node", selected_sensor, f"PeMS {selected['station_id']}")
    col2.metric("Flow (veh / 5 min)", "—" if flow is None else f"{flow:.0f}")
    col3.metric("Speed", "—" if speed is None else f"{speed:.1f} mph")
    col4.metric("Occupancy", "—" if occupancy is None else f"{occupancy:.2f}")

    st.pydeck_chart(
        make_deck(tick, tensor, sensors, edges, roads, selected_sensor),
        key="pems04-sensor-map-v1",
        width="stretch",
        height=540,
    )

    replay_duplicate = coincident_pair[0]
    coordinate_only_duplicate = coincident_pair[1]
    replay_duplicate["flow"] = safe_value(
        tensor[tick, replay_duplicate["sensor_index"], FLOW_CHANNEL]
    )
    st.markdown("### Coincident sensor coordinates")
    st.caption(
        f"PeMS {replay_duplicate['station_id']} and PeMS "
        f"{coordinate_only_duplicate['station_id']} share the exact 2018 "
        f"coordinate ({replay_duplicate['lat']:.6f}, {replay_duplicate['lon']:.6f}). "
        "The rings are concentric display symbols; neither sensor position is shifted."
    )
    pair_col, details_col = st.columns([1.5, 1])
    with pair_col:
        st.pydeck_chart(
            make_coincident_deck(coincident_pair, roads),
            key="pems04-coincident-sensors-v1",
            width="stretch",
            height=360,
        )
    with details_col:
        st.markdown(f"**Blue center · PeMS {replay_duplicate['station_id']}**")
        st.metric(
            f"Replay node {replay_duplicate['sensor_index']} flow (veh / 5 min)",
            "—"
            if replay_duplicate["flow"] is None
            else f"{replay_duplicate['flow']:.0f}",
        )
        st.caption(
            f"Coordinate source: {replay_duplicate['coordinate_source']}"
        )
        st.divider()
        st.markdown(
            f"**Amber ring · PeMS {coordinate_only_duplicate['station_id']}**"
        )
        st.caption("Coordinate only · no PEMS04 tensor column or flow reading.")
        st.caption(
            f"Coordinate source: {coordinate_only_duplicate['coordinate_source']}"
        )

    first_tick = max(0, tick - 47)
    history = pd.DataFrame(
        {
            "Flow (vehicles / 5 min)": tensor[
                first_tick : tick + 1, selected_sensor, FLOW_CHANNEL
            ],
            "Speed (mph)": tensor[
                first_tick : tick + 1, selected_sensor, SPEED_CHANNEL
            ],
        },
        index=np.arange(first_tick, tick + 1),
    )
    flow_chart, speed_chart = st.columns(2)
    with flow_chart:
        st.markdown("**Recent flow**")
        st.line_chart(history[["Flow (vehicles / 5 min)"]], height=190)
    with speed_chart:
        st.markdown("**Recent speed**")
        st.line_chart(history[["Speed (mph)"]], height=190)

    current_rows = []
    for sensor in sensors:
        index = sensor["sensor_index"]
        current_rows.append(
            {
                "Node": index,
                "PeMS station": sensor["station_id"],
                "Flow (veh / 5 min)": safe_value(
                    tensor[tick, index, FLOW_CHANNEL]
                ),
                "Speed (mph)": safe_value(tensor[tick, index, SPEED_CHANNEL]),
                "Occupancy": safe_value(tensor[tick, index, OCCUPANCY_CHANNEL]),
            }
        )
    table = pd.DataFrame(current_rows).sort_values(
        "Flow (veh / 5 min)", ascending=False, na_position="last"
    )
    st.markdown(f"**Current readings · {len(sensors)} benchmark sensors**")
    st.dataframe(table, hide_index=True, width="stretch", height=340)

    if autoplay:
        next_tick = tick + 1
        if next_tick >= total_ticks:
            next_tick = 0
            st.session_state.loop_count += 1
            st.toast(
                f"Replay loop {st.session_state.loop_count} started · wrapped to tick 0.",
                icon="🔁",
            )
        st.session_state.tick = next_tick


render_stream()

st.caption(
    f"Coordinate source: `coordinates_PEMS04.csv` (2018), joined by PeMS station ID. "
    f"Coordinate record for this sensor: {selected['coordinate_source']} · "
    f"dated snapshot {selected['coordinate_snapshot']}. "
    "Map roads © OpenStreetMap contributors; sensor graph is the PEMS04 distance graph screened against OSM connectivity."
)
