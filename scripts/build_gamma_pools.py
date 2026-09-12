"""
Pre-build the webapp's corridor pool at the gamma percentiles the sensitivity
check asks for (free_edge.gamma_sensitivity_percentiles), so the explorer can
switch gamma without regenerating anything.

gamma decides which edges are already green enough to be free, which changes
what a corridor costs, which changes where Dijkstra routes it -- so a pool is
only valid for the gamma it was generated under. There is no way to re-derive
one from another; each needs its own run.

Each pool is pickled in exactly the shape webapp/app.py::init_state writes, so
the app can load any of them through the same code path.

Usage: python scripts/build_gamma_pools.py [--config config.yaml] [--force]

One gamma at a time, freeing the previous one first: the app was already killed
once by the OS for holding a single pool resident, and these are the same size.
"""
import argparse
import gc
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import yaml

import run_pipeline as rp
from bgc.corridors import generate_pool
from bgc.graph import apply_improvements
from bgc.statareas import compute_park_quality
from bgc.terminals import build_terminals, load_green_areas

_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def cache_path_for(config, percentile):
    """The default percentile keeps the original cache name the app already loads."""
    base = Path(config["webapp"]["pool_cache"])
    if percentile == config["free_edge"]["gamma_percentile"]:
        return ROOT / base
    return ROOT / base.with_name(f"{base.stem}_g{percentile}{base.suffix}")


def gamma_config(config, percentile, dest):
    """
    apply_improvements and generate_pool read settings from a config *path*, so
    the overrides go to a throwaway file rather than through every signature in
    the chain. Mirrors run_pipeline.run_at_gamma, plus the webapp's own reduced
    generation settings.
    """
    web = config["webapp"]
    cfg = dict(config)
    cfg["free_edge"] = dict(config["free_edge"])
    cfg["free_edge"]["gamma_percentile"] = percentile
    cfg["generation"] = dict(config["generation"])
    cfg["generation"]["theta_grid"] = web["theta_grid"]
    cfg["generation"]["penalty_rounds"] = web["penalty_rounds"]
    with open(dest, "w") as f:
        yaml.safe_dump(cfg, f)
    return str(dest)


def build_one(percentile, G_base, green_areas, park_pairs, area_metrics, config, config_path, out_path):
    tmp = ROOT / f"_tmp_gamma_{percentile}.yaml"
    gamma_cfg = gamma_config(config, percentile, tmp)
    try:
        log(f"gamma p{percentile}: applying improvements...")
        G, gamma = apply_improvements(G_base, config_path=gamma_cfg)
        log(f"gamma p{percentile}: gamma = {gamma:.4f}")

        # Terminals snap to graph nodes, and the node set does not move with
        # gamma -- but build them against this G anyway so the pickle is the
        # same object graph the app would have built for itself.
        T, area_of_terminal = build_terminals(green_areas, G, config_path=gamma_cfg)
        terminals_by_park = rp.terminals_by_park_map(area_of_terminal)
        log(f"gamma p{percentile}: {len(T)} terminals across {len(terminals_by_park)} parks")

        def progress(theta, round_index, pairs_done, n_pairs, pool_size):
            if pairs_done % 100 == 0 or pairs_done == n_pairs:
                log(f"  p{percentile} theta={theta} round={round_index}: {pairs_done}/{n_pairs} pairs, pool={pool_size}")

        log(f"gamma p{percentile}: generating pool over {len(park_pairs)} park pairs...")
        pool = generate_pool(
            G, terminals_by_park, config_path=gamma_cfg, park_pairs=park_pairs, progress_cb=progress
        )
        log(f"gamma p{percentile}: pool done, {len(pool)} corridors")

        areas = [
            z
            for z in area_metrics["pop"]
            if area_metrics["pop"][z] > 0
            and z in area_metrics["s0"]
            and z in area_metrics["macro"]
            and z in area_metrics["v"]
        ]
        q = dict(zip(green_areas["park_id"], green_areas["q_p"]))

        payload = {
            "G": G,
            "gamma": gamma,
            "green_areas": green_areas,
            "terminals_by_park": terminals_by_park,
            "pool": pool,
            "q": q,
            "areas": areas,
            **area_metrics,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump(payload, f)
        log(f"gamma p{percentile}: wrote {out_path.name} ({out_path.stat().st_size / 1e6:.0f} MB)")
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    ap.add_argument(
        "--only",
        type=int,
        nargs="+",
        help="build just these percentiles (default: the sensitivity set and the config default)",
    )
    args = ap.parse_args()

    config_path = str(ROOT / args.config)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # The default percentile is built here too, so every pool the explorer can
    # switch between comes from one run of one code path. A cache left over from
    # an older version of build_terminals would otherwise make a gamma
    # comparison measure the terminal set instead of gamma.
    default = config["free_edge"]["gamma_percentile"]
    percentiles = args.only or sorted({default, *config["free_edge"]["gamma_sensitivity_percentiles"]})
    wanted = [(p, cache_path_for(config, p)) for p in percentiles]
    todo = [(p, path) for p, path in wanted if args.force or not path.exists()]
    for p, path in wanted:
        if (p, path) not in todo:
            log(f"gamma p{p}: {path.name} already exists, skipping")
    if not todo:
        log("nothing to build")
        return

    log("building base graph (shared across every gamma)...")
    G_base = rp.build_base_graph(config_path)

    web = config["webapp"]
    green_all = load_green_areas(config_path)
    q_all = compute_park_quality(green_all, config_path)
    green_all["q_p"] = green_all["park_id"].map(q_all)
    green_areas = green_all.sort_values("q_p", ascending=False).head(web["n_parks"]).reset_index(drop=True)
    green_areas["park_id"] = range(len(green_areas))
    log(f"{len(green_areas)} demo parks selected (top {web['n_parks']} by q_p)")

    park_pairs = rp.nearest_park_pairs(green_areas, web["k_nearest_parks"])
    area_metrics = rp.compute_area_metrics(config_path)
    log(f"{len(park_pairs)} park pairs, area metrics ready")

    for percentile, out_path in todo:
        build_one(percentile, G_base, green_areas, park_pairs, area_metrics, config, config_path, out_path)
        gc.collect()

    log("all gamma pools built")


if __name__ == "__main__":
    main()
