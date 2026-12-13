# District 4 station-to-sensor crosswalk

`data/geo/d04_station_sensor_crosswalk.csv` combines the existing PEMS04-to-LargeST
correlation candidates with station IDs found in the downloaded D04 TXT files. The
audit does not promote forced assignments to verified matches.

Regenerate the historical correlation candidates if needed, then refresh the feed
audit as the crawler downloads more files:

```powershell
python scripts/build_pems04_crosswalk.py
python scripts/audit_d04_station_sensor_map.py
```

The audit script reads the candidate file at
`data/geo/pems04_large_st_match_candidates.csv` and the D04 archive without
modifying either. It writes the crosswalk CSV and an audit JSON summary to
`data/geo/`. If the candidate generator leaves multiple sensors with the same
best station ID, the audit flags those collisions in the CSV rather than treating
them as a usable one-to-one map.

## Current audit

At the audit snapshot used for the 269-sensor subset, the latest local D04 file
was `5minagg_20261213055500.txt` and the archive had 333 files. The candidate
table had 307 unique sensor-to-station pairs:

- 248 are preserved high-correlation historical candidates; 218 of those station
  IDs occur in the crawled archive and latest file.
- 59 are forced one-to-one assignments with weaker or ambiguous evidence; 51
  occur in the archive and latest file.
- 38 candidate station IDs do not occur in any of the 333 crawled files.

The current model requires all 307 sensor readings. Therefore, the 218 high
confidence pairs present in the latest file are not yet a complete production
mapping. The 51 forced assignments need independent review before use; the 30
high-correlation IDs absent from this archive also need investigation. A station
ID appearing in the feed confirms that the ID namespace matches, but does not by
itself confirm that the correlation-based sensor assignment is correct.

`mapping_evidence` values in the CSV:

- `high_confidence_historical_candidate`: preserved match from the aligned 2018
  flow-series correlation work; still a candidate pending independent validation.
- `forced_provisional_assignment`: assigned only to complete a one-to-one map;
  do not treat as confirmed.

The crawler TXT archive remains unchanged. This file is an audit artifact and is
not yet loaded by the Kafka producer or predictor.
