"""
Stage 1 of the final-report experiments: build the base graph once and generate
the candidate pool, then pickle both so the analysis stage can be rerun cheaply.

Scope is reduced from config.yaml's defaults (see REPORT_GENERATION below) because
a full 649-park run at the default theta grid and penalty rounds is a multi-hour
batch job; the reduction is written into the output so the report can state it.
"""
import pickle
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bgc.corridors import generate_pool
from bgc.graph import (apply_improvements, assign_edge_ids, assign_statistical_areas,
                       compute_costs, flag_candidates, join_heat_vegetation, load_bologna_graph)
from bgc.terminals import build_terminals, load_green_areas

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import nearest_park_pairs, terminals_by_park_map

REPORT_GENERATION = {"theta_grid": [0, 2, 10], "rho_penalty": 3, "penalty_rounds": 2, "k_nearest_parks": 4}

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def main():
    out = Path("data/outputs")
    out.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(open("config.yaml"))
    config["generation"] = REPORT_GENERATION
    tmp_cfg = Path("_tmp_report_config.yaml")
    tmp_cfg.write_text(yaml.safe_dump(config))

    log("building base graph...")
    G = load_bologna_graph()
    G = join_heat_vegetation(G)
    G = flag_candidates(G)
    G = assign_statistical_areas(G)
    G = compute_costs(G)
    G = assign_edge_ids(G)
    log(f"base graph ready: {G.number_of_nodes()} nodes / {G.number_of_edges()} edges")

    G, gamma = apply_improvements(G, config_path=str(tmp_cfg))
    log(f"improvements applied, gamma={gamma:.4f}")

    green = load_green_areas()
    T, area_of_terminal = build_terminals(green, G)
    terminals_by_park = terminals_by_park_map(area_of_terminal)
    log(f"parks={len(green)} terminals={len(T)} parks_with_terminals={len(terminals_by_park)}")

    pairs = nearest_park_pairs(green, REPORT_GENERATION["k_nearest_parks"])
    log(f"park pairs to search: {len(pairs)}")

    last = [time.time()]

    def progress(theta, rnd, done, total, pool_size):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            log(f"  theta={theta} round={rnd} pair {done}/{total} pool={pool_size}")

    pool = generate_pool(G, terminals_by_park, config_path=str(tmp_cfg), park_pairs=pairs, progress_cb=progress)
    log(f"pool generated: {len(pool)} corridors")

    with open(out / "report_pool.pkl", "wb") as f:
        pickle.dump({"G": G, "gamma": gamma, "pool": pool, "green": green,
                     "terminals_by_park": terminals_by_park, "pairs": pairs,
                     "generation": REPORT_GENERATION}, f)
    tmp_cfg.unlink(missing_ok=True)
    log(f"saved data/outputs/report_pool.pkl")


if __name__ == "__main__":
    main()
