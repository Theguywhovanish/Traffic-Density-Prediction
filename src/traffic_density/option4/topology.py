"""Load D04 junctions and their additional flow-only PeMS stations."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from traffic_density.cleaning import VerifiedTopology, load_verified_topology
from traffic_density.pems_ingest import SensorMap
from .contracts import mapping_digest


@dataclass(frozen=True)
class JunctionConfig:
    topology: VerifiedTopology
    stations: tuple[int, ...]

    def parse_mapping(self, mapping):
        """Extra stations are internal to the TXT parser, outside the STID crosswalk."""
        extras = tuple(SensorMap(len(mapping) + index, -1, station, "junction_context")
                       for index, station in enumerate(self.stations))
        return (*mapping, *extras)

    def separate_context(self, event, model_size):
        if self.stations:
            extras = event["observations"][model_size:]
            event["junction_flows"] = {str(row["station_id"]): row["flow"] for row in extras}
            event["observations"] = event["observations"][:model_size]

    def parse_context(self, event):
        rows = np.full((len(self.stations), 3), np.nan, dtype=np.float32)
        flows = event.get("junction_flows", {})
        for index, station in enumerate(self.stations):
            value = flows.get(str(station))
            if isinstance(value, (int, float)) and 0 <= value <= np.finfo(np.float32).max:
                rows[index, 0] = value
        return rows


def load_config(path, mapping):
    if not path:
        return JunctionConfig(VerifiedTopology([], ""), ())
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("mapping_hash") != mapping_digest(mapping):
        raise ValueError("Verified topology uses a different D04 crosswalk")
    stations = payload.get("context_station_ids", [])
    if (not isinstance(stations, list) or any(type(i) is not int or i <= 0 for i in stations)
            or len(set(stations)) != len(stations)
            or set(stations).intersection(row.station_id for row in mapping)):
        raise ValueError("Topology context needs unique PeMS station IDs outside the model crosswalk")
    topology = load_verified_topology(path, len(mapping) + len(stations))
    return JunctionConfig(topology, tuple(stations))
