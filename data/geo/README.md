# Geographic sensor map data

`pems04_sensor_locations.csv` contains only PEMS04 columns that were matched to
one unique LargeST District 4 sensor using the overlapping Jan–Feb 2018 flow
series. The standard PEMS04 tensor has node indexes but no original PeMS station
ID list. The matching process deliberately leaves ambiguous or weakly matched
columns unmapped; check `pems04_sensor_match_summary.json` for the withheld
indexes.

`pems04_geographic_edges.csv` is the induced sensor graph from LargeST's
precomputed road-distance adjacency. The dashboard attaches each source sensor's
latest five-minute flow count to its outgoing links as a volume proxy. PEMS04
records flow at detector nodes; it does not measure link-level volume directly.

`coordinates_PEMS04.csv` is the coordinate file supplied for the Streamlit demo.
`pems04_benchmark_sensor_nodes.csv` lists the 266 PEMS04 nodes that have a
unique station-ID match and enough CA-HIS coverage for the online benchmark.
The Streamlit demo matches those station IDs to the supplied file's 2018 rows
and displays all 266 markers across the Bay Area.

`pems04_osm_validated_edges.csv` is the PEMS04 `distance.csv` graph after an
OSM connectivity screen. The map builder snaps each benchmark sensor to nearby
OSM highway geometry, checks the route between linked sensors, and drops an
edge only when a confident snap is disconnected or its route exceeds the larger
of 2.25 times the distance-derived expectation and that expectation plus 3 km. Links outside
the mapped benchmark or with weak road snaps remain in the graph as unverified.
`pems04_osm_edge_decisions.csv` records kept and removed edges for review;
`pems04_sensor_road_matches.csv` records each sensor's nearest road.

`pems04_flow_topology_edges.csv` is a directed sensor-to-sensor route table built
from OSM way/node connectivity. Each row identifies an upstream and downstream
PEMS04 sensor, route and direction labels, route length, split/merge counts, and
the lane-share prior for the last mapped split within 5 km of the downstream
sensor. `route_geometry` is the directed route polyline as JSON `[longitude,
latitude]` coordinates; `route_osm_node_ids`, `split_node_ids`, and
`merge_node_ids` retain the underlying network identities. `lane_share_known`
marks whether OSM provided usable lane tags; unknown shares use 1.0 and should
be treated as an uncertain route prior.
`pems04_flow_topology_junctions.csv` lists directed junction groups with
incoming/outgoing road groups and lane counts; `pems04_flow_topology_nodes.csv`
contains road snaps for the 266 benchmark sensors. The summary JSON records
coverage and routing checks. Same-corridor, opposite-direction routes are
excluded from the upstream table.

The flow-conservation benchmark uses these directed routes to add upstream
flows at merges and apply lane-share priors to flows passing mapped splits. It
uses the exact 640 masked events from the earlier online comparison, strictly
past-only source lags, and a rolling 28-day net-flow residual for unobserved
ramps and network storage. This is an approximate closure model: the sensor set
does not cover every road entrance/exit, so the residual is needed and exact
physical conservation is not claimed. See
`artifacts/ca_pems04_flow_conservation/report.md` for the evaluated results.

To regenerate the directed topology after building the benchmark sensor-road
matches, run:

```powershell
python scripts/build_pems04_flow_topology.py
python scripts/benchmark_ca_pems04_flow_conservation.py `
  --input-h5 C:\data\ca_his_raw_2017.h5
```

The topology builder uses the cached `osm_roads_benchmark_topology.json` when
present; otherwise it downloads the highway ways around the benchmark sensors
from Overpass. The raw OSM cache is ignored by Git. OSM data is available under
the ODbL; attribution is included in the topology summary.

To regenerate the map graph, run `python scripts/build_pems04_benchmark_map.py`.
The script fetches the full benchmark-area highway network from Overpass when
its local cache is missing. The cache is ignored by Git. The live Streamlit map
uses CARTO's OSM-based basemap, so it does not resend a large road GeoJSON on
each replay tick.

The map coordinates and adjacency are derived from the [LargeST benchmark](https://github.com/liuxu77/LargeST) and its dataset distribution
(CC BY-NC 4.0). Use these derived files only under that non-commercial license
and cite Liu et al., *LargeST: A Benchmark Dataset for Large-Scale Traffic
Forecasting* (NeurIPS 2023). The basemap geometry in `osm_roads_subset.geojson`
comes from the [OpenStreetMap project](https://www.openstreetmap.org/copyright)
and is available under the ODbL; attribution is included in the rendered map.

To regenerate the mapping and map, download the `sensors.zip` and 2018
`data.h5` files from the
[Torch Spatiotemporal LargeST mirror](https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/tree/main/large_st),
install `requirements-map.txt`, then run from the repository root:

```powershell
python scripts/build_pems04_geospatial_map.py `
  --large-st-data C:\data\large_st\2018\data.h5 `
  --large-st-sensors C:\data\large_st\sensors.zip
```

The 2018 HDF5 file is about 1.2 GB. It is used only during regeneration and is
not copied into this repository.

To run the historical full benchmark stream in Streamlit, install
`requirements-streamlit.txt` and run `streamlit run
apps/streamlit_sensor_demo.py` from the repository root. The replay advances
through PEMS04 in five-minute samples and loops at the end.
