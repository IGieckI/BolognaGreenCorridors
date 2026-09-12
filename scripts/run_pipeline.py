"""
CLI: runs the full Bologna Green Corridors pipeline -- the alpha sweep
(Commit 21) plus a gamma sensitivity check at a fixed representative alpha
(also Commit 21, per Andrea Borghesi's feedback point 2, see PLAN.md).

Usage: python scripts/run_pipeline.py [--config config.yaml] [--output data/outputs]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bgc.baselines import do_nothing, hottest_edges_baseline, random_baseline
from bgc.corridors import generate_pool
from bgc.graph import (
    apply_improvements,
    assign_edge_ids,
    assign_statistical_areas,
    compute_costs,
    compute_gamma,
    flag_candidates,
    join_heat_vegetation,
    load_bologna_graph,
)
from bgc.metrics import free_edge_ethics_check, gini, min_max_ratio, price_of_fairness, solution_shape, total_benefit
from bgc.parkgraph import build_park_graph
from bgc.parkgraph import report as parkgraph_report
from bgc.selection import budget_range, exact_check, greedy
from bgc.statareas import compute_macro, compute_park_quality, compute_population, compute_s0, compute_vulnerability
from bgc.terminals import build_terminals, load_green_areas
from bgc.welfare import compute_b_z


def _load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def nearest_park_pairs(green_areas, k):
    """
    Restrict Phase 1 generation to each park's k nearest parks by centroid
    distance. |P| turned out to be 649 in practice (Commit 6), not the ~90
    the "|P| searches, not |P|^2" design in PreviousChatNotes.md assumed --
    all C(649,2) ~ 210,000 pairs is impractical. Corridors between very
    distant, unrelated parks would rarely be worth funding anyway (routing
    cost dominates), so this is a declared, practical scope reduction, not a
    silent one -- see config['generation']['k_nearest_parks'].
    """
    centroids = green_areas.geometry.centroid
    xs, ys = centroids.x.to_numpy(), centroids.y.to_numpy()
    ids = green_areas["park_id"].to_numpy()

    pairs = set()
    for i, pid in enumerate(ids):
        d2 = (xs - xs[i]) ** 2 + (ys - ys[i]) ** 2
        nearest_idx = np.argsort(d2)[1 : k + 1]
        for j in nearest_idx:
            pairs.add(tuple(sorted((int(pid), int(ids[j])))))
    return list(pairs)


def terminals_by_park_map(area_of_terminal):
    out = {}
    for t, pid in area_of_terminal.items():
        out.setdefault(pid, set()).add(t)
    return out


def build_base_graph(config_path="config.yaml"):
    """Everything up to (not including) apply_improvements, so gamma can be varied cheaply."""
    G = load_bologna_graph(config_path)
    G = join_heat_vegetation(G, config_path=config_path)
    G = flag_candidates(G, config_path=config_path)
    G = assign_statistical_areas(G, config_path=config_path)
    G = compute_costs(G, config_path=config_path)
    G = assign_edge_ids(G)
    return G


def compute_area_metrics(config_path="config.yaml"):
    return {
        "pop": compute_population(config_path),
        "macro": compute_macro(config_path),
        "v": compute_vulnerability(config_path),
        "s0": compute_s0(config_path),
    }


def run_at_gamma(G_base, gamma_percentile, terminals_by_park, park_pairs, config_path="config.yaml"):
    """
    Re-applies improvements/free-edge rule at a specific gamma percentile, then
    regenerates the pool.

    apply_improvements and generate_pool read their settings from a config
    *path*, so the one overridden percentile is written to a throwaway config
    file next to the real one rather than threading a config dict through every
    function in the call chain.
    """
    config = _load_config(config_path)
    config = dict(config)
    config["free_edge"] = dict(config["free_edge"])
    config["free_edge"]["gamma_percentile"] = gamma_percentile
    tmp_path = Path(config_path).with_name(f"_tmp_gamma_{gamma_percentile}.yaml")
    with open(tmp_path, "w") as f:
        yaml.safe_dump(config, f)
    try:
        G, gamma = apply_improvements(G_base, config_path=str(tmp_path))
        pool = generate_pool(G, terminals_by_park, config_path=str(tmp_path), park_pairs=park_pairs)
    finally:
        tmp_path.unlink(missing_ok=True)
    return G, gamma, pool


def alpha_sweep(pool, G, B, gamma, alphas, areas, s0, macro, v, pop, q, lam):
    results = {}
    tb0 = None
    for alpha in alphas:
        S, edge_union = greedy(pool, G, B, alpha, areas, s0, macro, v, pop, q=q, lam=lam)
        x = {e: 1 for e in edge_union}
        b = compute_b_z(G, x, pop)
        tb = total_benefit(G, x, pop)
        if alpha == 0:
            tb0 = tb

        levels = [s0.get(z, 0.0) + b.get(z, 0.0) for z in areas]
        increments = [b.get(z, 0.0) for z in areas]
        shape = solution_shape(G, S)
        ethics = free_edge_ethics_check(edge_union, G, gamma)

        results[alpha] = {
            "n_corridors": shape["n_corridors"],
            "total_length_m": shape["total_length_m"],
            "shared_edge_cost_share": shape["shared_edge_cost_share"],
            "cost": sum(G.edges[e].get("c_e", 0.0) for e in edge_union),
            "total_benefit": tb,
            "gini_levels": gini(levels),
            "gini_increments": gini(increments),
            "min_max_levels": min_max_ratio(levels),
            "min_max_increments": min_max_ratio(increments),
            "price_of_fairness": price_of_fairness(tb0, tb) if tb0 is not None else 0.0,
            "mean_free_edge_share": (sum(ethics.values()) / len(ethics)) if ethics else 0.0,
        }
    return results


def run(config_path="config.yaml", output_dir=None):
    config = _load_config(config_path)
    gen_cfg = config["generation"]
    welfare_cfg = config["welfare"]

    G_base = build_base_graph(config_path)
    G, gamma = apply_improvements(G_base, config_path=config_path)

    green_areas = load_green_areas(config_path)
    T, area_of_terminal = build_terminals(green_areas, G, config_path)
    terminals_by_park = terminals_by_park_map(area_of_terminal)

    area_metrics = compute_area_metrics(config_path)
    pop, macro, v, s0 = area_metrics["pop"], area_metrics["macro"], area_metrics["v"], area_metrics["s0"]
    q = compute_park_quality(green_areas, config_path)
    areas = [z for z in pop if pop[z] > 0 and z in s0 and z in macro and z in v]

    park_pairs = nearest_park_pairs(green_areas, gen_cfg.get("k_nearest_parks", 8))
    pool = generate_pool(G, terminals_by_park, config_path=config_path, park_pairs=park_pairs)
    park_graph_report = parkgraph_report(build_park_graph(green_areas, pool))

    low, high = budget_range(pool, G)
    B = (low + high) / 2

    alphas = welfare_cfg["alpha_sweep"]
    lam = welfare_cfg["lambda_park_term"]
    sweep_results = alpha_sweep(pool, G, B, gamma, alphas, areas, s0, macro, v, pop, q, lam)

    exact_result = None
    max_pool_for_exact = config.get("pipeline", {}).get("exact_check_max_pool", 300)
    if len(pool) <= max_pool_for_exact:
        _, exact_edges, exact_obj = exact_check(pool, G, B, gamma, areas, s0, macro, v, pop, lam=lam, q=None)
        greedy_S, greedy_edges = greedy(pool, G, B, 0.0, areas, s0, macro, v, pop, q=q, lam=lam)
        greedy_obj = sum(macro.get(G.edges[e].get("z_e"), 0.0) * G.edges[e].get("micro_e", 0.0) for e in greedy_edges)
        exact_result = {"exact_objective": exact_obj, "greedy_objective": greedy_obj}

    gamma_sensitivity = {}
    rep_alpha = config.get("pipeline", {}).get("gamma_sensitivity_alpha", 0.5)
    for pct in config["free_edge"]["gamma_sensitivity_percentiles"]:
        G_pct, gamma_pct, pool_pct = run_at_gamma(G_base, pct, terminals_by_park, park_pairs, config_path)
        S_pct, edge_union_pct = greedy(pool_pct, G_pct, B, rep_alpha, areas, s0, macro, v, pop, q=q, lam=lam)
        gamma_sensitivity[pct] = {
            "gamma_value": gamma_pct,
            "n_corridors": len(S_pct),
            "cost": sum(G_pct.edges[e].get("c_e", 0.0) for e in edge_union_pct),
        }

    baselines = {
        "do_nothing": do_nothing(),
        "random": random_baseline(pool, G, B)[1],
        "hottest_edges": hottest_edges_baseline(G, B),
    }

    output_dir = Path(output_dir or "data/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_alpha_sweep_csv(output_dir / "alpha_sweep.csv", sweep_results)
    _write_gamma_sensitivity_csv(output_dir / "gamma_sensitivity.csv", gamma, gamma_sensitivity, rep_alpha)

    return {
        "park_graph_report": park_graph_report,
        "budget_range": (low, high),
        "budget_used": B,
        "gamma": gamma,
        "alpha_sweep": sweep_results,
        "exact_check": exact_result,
        "gamma_sensitivity": gamma_sensitivity,
        "baselines": {k: len(v) for k, v in baselines.items()},
    }


def _write_alpha_sweep_csv(path, results):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        fields = list(next(iter(results.values())).keys()) if results else []
        writer.writerow(["alpha", *fields])
        for alpha, row in results.items():
            writer.writerow([alpha, *[row[k] for k in fields]])


def _write_gamma_sensitivity_csv(path, default_gamma, gamma_sensitivity, rep_alpha):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["percentile", "gamma_value", "n_corridors", "cost", "representative_alpha"])
        for pct, row in gamma_sensitivity.items():
            writer.writerow([pct, row["gamma_value"], row["n_corridors"], row["cost"], rep_alpha])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="data/outputs")
    args = parser.parse_args()

    result = run(config_path=args.config, output_dir=args.output)
    for key, value in result.items():
        print(f"{key}: {value}")
