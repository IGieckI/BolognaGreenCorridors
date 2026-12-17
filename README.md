# Bologna Green Corridors

Project for the Ethics in Artificial Intelligence course.

A city has a limited budget to plant trees and add shade to its streets. This project studies which
streets Bologna should choose, and who gains from that choice. It works on the real pedestrian
network and on open data about heat, vegetation, population, social fragility and access to green
space. A green corridor is a funded route that links two green areas.

The model has three phases:

1. **Corridor generation**: candidate corridors between nearby parks, found with shortest-path searches.
2. **Park graph**: the city reduced to a small graph whose nodes are parks.
3. **Selection**: corridors chosen within the budget by a greedy algorithm, checked against an exact
   integer program.

The ethical choice is in the objective function: the parameter `alpha` moves it from a utilitarian sum
(`alpha = 0`) to a prioritarian one (`alpha -> 1`). The full discussion and the results are in
`FinalReport.tex`.

## Repository structure

| Path | Content |
| --- | --- |
| `src/bgc/` | The Python package, one module per stage of the model |
| `scripts/` | Command-line pipeline, the four report stages and the corridor map check |
| `webapp/` | Interactive explorer (Flask back end, Leaflet front end) |
| `tests/` | pytest test suite |
| `data/external/` | Input datasets (TALEA, CRAF, 3-30-300 index, regional price lists) |
| `data/outputs/` | Experiment outputs: CSV files, figures and the LaTeX tables used by the report |
| `config.yaml` | Every parameter of the model |
| `FinalReport.tex`, `results_section.tex` | The report |

## Setup

Python 3.10 or newer is required.

```
pip install -e .
```

## Usage

```
python scripts/run_pipeline.py          # alpha sweep + gamma sensitivity check, CSVs in data/outputs/
python scripts/report_stage1_pool.py    # builds the graph and the corridor pool (about 40 minutes, cached)
python scripts/report_stage2_analysis.py
python scripts/report_stage3_budget_map.py
python scripts/report_stage4_gamma.py
python webapp/app.py                    # explorer on http://localhost:5050
```

On the first run the street graph and the building footprints are downloaded from OpenStreetMap and
cached under `data/`, so the first run is slow. The explorer builds its corridor pool on first start;
`python scripts/build_gamma_pools.py` pre-builds the pools for the other `gamma` values.

## Tests

```
pytest
```

## Report

The report numbers are read from `data/outputs/`, so after rerunning the report stages, recompile
`FinalReport.tex` with pdfLaTeX to update the text and the tables together.
