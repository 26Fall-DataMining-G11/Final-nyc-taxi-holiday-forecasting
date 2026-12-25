# External data (neighborhood analysis only)

Used by `src/14_neighborhoods.py`, after the 2025 test. No forecasting model uses these files.

- `restaurants_by_tract.csv`: restaurants per 2010 census tract in Manhattan (all, Chinese, Italian, and Latin =
  Latin American + Spanish + Caribbean), with the mean position of the inspection rows. Aggregated queries (distinct `camis`)
  on NYC Open Data `43nn-pn8j`, DOHMH Restaurant Inspection Results, read on 2026-12-25. Rows without a location or
  tract are excluded. Totals checked against the source: 12,278 / 525 / 597 / 351.
- `taxi_zones_manhattan.geojson`: TLC taxi zone boundaries for Manhattan, taken from a public copy
  (github.com/hku-kejintao/AI-Code, `09 Graph neural networks/nyc_taxi_zones.geojson`). All 67 zone IDs and names match
  the TLC lookup; zones 104 and 105 share geometry with 103 and have no restaurants in the sample.
