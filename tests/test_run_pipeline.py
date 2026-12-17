"""
Integration test for scripts/run_pipeline.py: verifies the whole pipeline
wires together correctly (real data, real graph) without runtime errors.
Restricted to a small subset of parks and a tiny theta/round grid to keep
runtime bounded -- a full 649-park run at the default config is a separate,
longer batch job (see run_pipeline.py's own __main__).
"""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_pipeline as rp  # noqa: E402

from bgc.graph import apply_improvements
from bgc.selection import budget_range
from bgc.terminals import load_green_areas


@pytest.fixture(scope="module")
def small_config(tmp_path_factory):
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    config["generation"]["theta_grid"] = [0, 2]
    config["generation"]["penalty_rounds"] = 1
    config["generation"]["k_nearest_parks"] = 3
    path = tmp_path_factory.mktemp("cfg") / "small_config.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(config, f)
    return str(path)


@pytest.fixture(scope="module")
def small_pipeline(small_config):
    G_base = rp.build_base_graph(small_config)
    G, gamma = apply_improvements(G_base, config_path=small_config)

    green_areas = load_green_areas(small_config).iloc[:15].reset_index(drop=True)
    from bgc.terminals import build_terminals

    T, area_of_terminal = build_terminals(green_areas, G, small_config)
    terminals_by_park = rp.terminals_by_park_map(area_of_terminal)

    area_metrics = rp.compute_area_metrics(small_config)
    from bgc.statareas import compute_park_quality

    q = compute_park_quality(green_areas, small_config)

    park_pairs = rp.nearest_park_pairs(green_areas, k=3)
    park_pairs = [(p, qk) for p, qk in park_pairs if p in terminals_by_park and qk in terminals_by_park]

    from bgc.corridors import generate_pool

    pool = generate_pool(G, terminals_by_park, config_path=small_config, park_pairs=park_pairs)

    return dict(G=G, gamma=gamma, green_areas=green_areas, terminals_by_park=terminals_by_park, pool=pool, **area_metrics, q=q)


def test_alpha_sweep_runs_end_to_end(small_pipeline):
    G, gamma, pool = small_pipeline["G"], small_pipeline["gamma"], small_pipeline["pool"]
    pop, macro, v, s0, q = small_pipeline["pop"], small_pipeline["macro"], small_pipeline["v"], small_pipeline["s0"], small_pipeline["q"]
    areas = [z for z in pop if pop[z] > 0 and z in s0 and z in macro and z in v]

    low, high = budget_range(pool, G)
    assert low <= high
    B = (low + high) / 2

    results = rp.alpha_sweep(pool, G, B, gamma, [0, 0.5], areas, s0, macro, v, pop, q, lam=1.0)
    assert set(results.keys()) == {0, 0.5}
    for row in results.values():
        assert row["cost"] <= B + 1e-6
        assert 0.0 <= row["gini_levels"] <= 1.0
