"""
Stage 4 of the final-report experiments: the gamma sensitivity check.

config.yaml sets the free-edge threshold at the 75th percentile of g_e and asks
for the result to be checked at the 60th and 90th (free_edge.gamma_sensitivity_
percentiles). gamma changes which edges are free, which changes the routing
weights, so the pool has to be regenerated per percentile -- the default-75 pool
is reused from stage 1, the other two are generated here.

The budget is held at the default-gamma working budget so the rows differ only
by the threshold.

One percentile per process, for memory rather than correctness: generating a pool
holds a Dijkstra distance map per park on top of the graph, and doing that two or
three times in one interpreter exhausts memory on a 16 GB machine. Running each
percentile separately caps the peak at one pool and makes a failed row cheap to
redo, since finished rows are cached as JSON. Usage:

    python scripts/report_stage4_gamma.py --percentile 75
    python scripts/report_stage4_gamma.py --percentile 60
    python scripts/report_stage4_gamma.py --percentile 90
    python scripts/report_stage4_gamma.py --collect
"""
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bgc.corridors import generate_pool
from bgc.graph import apply_improvements
from bgc.selection import budget_range, greedy
from bgc.statareas import compute_park_quality
from report_stage1_pool import REPORT_GENERATION
from report_stage2_analysis import evaluate
from run_pipeline import build_base_graph, compute_area_metrics

OUT = Path("data/outputs")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def row_path(percentile):
    return OUT / f"_gamma_row_{percentile}.json"


def config_at(percentile):
    """Report-scope config with the free-edge percentile overridden, as a temp file."""
    config = yaml.safe_load(open("config.yaml"))
    config["generation"] = REPORT_GENERATION
    config["free_edge"] = dict(config["free_edge"])
    config["free_edge"]["gamma_percentile"] = percentile
    path = Path(f"_tmp_gamma_{percentile}.yaml")
    path.write_text(yaml.safe_dump(config))
    return path


def area_inputs(green):
    am = compute_area_metrics()
    pop, macro, v, s0 = am["pop"], am["macro"], am["v"], am["s0"]
    q = compute_park_quality(green)
    areas = [z for z in pop if pop[z] > 0 and z in s0 and z in macro and z in v]
    return pop, macro, v, s0, q, areas


def run_one(percentile):
    """Compute one row and write it to its own JSON, then exit so memory is released."""
    config = yaml.safe_load(open("config.yaml"))
    default_pct = config["free_edge"]["gamma_percentile"]
    rep_alpha = config.get("pipeline", {}).get("gamma_sensitivity_alpha", 0.5)

    with open(OUT / "report_pool.pkl", "rb") as f:
        d = pickle.load(f)
    green, terminals_by_park, pairs = d["green"], d["terminals_by_park"], d["pairs"]
    pop, macro, v, s0, q, areas = area_inputs(green)

    # Every row is selected at the same budget: 0.5% of the default-gamma pool cost.
    _, high75 = budget_range(d["pool"], d["G"])
    B = high75 * 0.005
    log(f"budget held fixed at B={B:,.0f} (0.5% of the {default_pct}th-percentile pool)")

    t = time.time()
    if percentile == default_pct:
        G, gamma, pool = d["G"], d["gamma"], d["pool"]
        log(f"percentile {percentile}: reusing the stage-1 pool ({len(pool)} corridors)")
    else:
        # The stage-1 graph and pool are the largest things here and are not needed
        # once a fresh base graph is built, so drop them before building it.
        del d
        log("rebuilding base graph (pre-improvements)...")
        G_base = build_base_graph()
        log(f"base graph ready: {G_base.number_of_nodes()} nodes / {G_base.number_of_edges()} edges")
        cfg = config_at(percentile)
        try:
            G, gamma = apply_improvements(G_base, config_path=str(cfg))
            log(f"percentile {percentile}: gamma={gamma:.4f}, generating pool...")
            pool = generate_pool(G, terminals_by_park, config_path=str(cfg), park_pairs=pairs)
        finally:
            cfg.unlink(missing_ok=True)
        log(f"percentile {percentile}: pool generated, {len(pool)} corridors ({time.time() - t:.0f}s)")

    n_free = sum(1 for _, _, _, dd in G.edges(keys=True, data=True)
                 if dd.get("c_e") == 0.0 and dd.get("g_e") is not None)
    S, eu = greedy(pool, G, B, rep_alpha, areas, s0, macro, v, pop, q=q, lam=1.0)
    m, _ = evaluate(G, eu, S, pop, s0, areas, gamma)
    m.update({"gamma_value": gamma, "pool_size": len(pool), "free_edges_in_graph": n_free,
              "representative_alpha": rep_alpha, "budget": B, "is_default": percentile == default_pct,
              "seconds": round(time.time() - t, 1)})

    row_path(percentile).write_text(json.dumps(m, indent=2), encoding="utf-8")
    log(f"percentile {percentile}: {m['n_corridors']} corridors, cost {m['cost']:,.0f}, "
        f"TB={m['total_benefit']:.1f}, areas={m['areas_positive']}, "
        f"gini_inc={m['gini_increments']:.3f} -> {row_path(percentile).name}")


def collect():
    """Assemble the per-percentile JSONs into the CSV, table and macros."""
    config = yaml.safe_load(open("config.yaml"))
    pcts = sorted({config["free_edge"]["gamma_percentile"],
                   *config["free_edge"]["gamma_sensitivity_percentiles"]})
    missing = [p for p in pcts if not row_path(p).exists()]
    if missing:
        sys.exit(f"missing rows for percentiles {missing}; run --percentile for each first")
    rows = {p: json.loads(row_path(p).read_text()) for p in pcts}

    fields = ["gamma_value", "pool_size", "free_edges_in_graph", "n_corridors", "n_edges", "cost",
              "total_benefit", "areas_positive", "top_area_benefit_share", "gini_increments",
              "gini_levels", "mean_free_edge_share", "seconds", "representative_alpha", "budget"]
    with open(OUT / "gamma_sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["percentile", *fields])
        for p, r in rows.items():
            w.writerow([p, *[r[k] for k in fields]])
    log("wrote data/outputs/gamma_sensitivity.csv")

    def fmt(x, nd=2):
        return f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}"

    T = [r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
         r"percentile & $\gamma$ & free edges & corridors & cost & total benefit & areas "
         r"& Gini (incr.) \\", r"\midrule"]
    for p, r in rows.items():
        star = r"$^\star$" if r["is_default"] else ""
        T.append(f"{p}{star} & {fmt(r['gamma_value'],4)} & {fmt(r['free_edges_in_graph'],0)} & "
                 f"{fmt(r['n_corridors'],0)} & {fmt(r['cost'],0)} & {fmt(r['total_benefit'],1)} & "
                 f"{fmt(r['areas_positive'],0)} & {fmt(r['gini_increments'],3)} \\\\")
    T += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_gamma.tex").write_text("\n".join(T), encoding="utf-8")
    log("wrote data/outputs/tab_gamma.tex")

    lo, mid, hi = rows[pcts[0]], rows[pcts[1]], rows[pcts[-1]]
    M = ["% generated by scripts/report_stage4_gamma.py -- do not edit by hand",
         r"\newcommand{\gammaRepAlpha}{%s}" % mid["representative_alpha"],
         r"\newcommand{\gammaPctLow}{%d}" % pcts[0],
         r"\newcommand{\gammaPctMid}{%d}" % pcts[1],
         r"\newcommand{\gammaPctHigh}{%d}" % pcts[-1],
         r"\newcommand{\gammaValLow}{%.4f}" % lo["gamma_value"],
         r"\newcommand{\gammaValHigh}{%.4f}" % hi["gamma_value"],
         r"\newcommand{\gammaPool}{%s}" % f"{mid['pool_size']:,}",
         r"\newcommand{\gammaFreeLow}{%s}" % f"{lo['free_edges_in_graph']:,}",
         r"\newcommand{\gammaFreeMid}{%s}" % f"{mid['free_edges_in_graph']:,}",
         r"\newcommand{\gammaFreeHigh}{%s}" % f"{hi['free_edges_in_graph']:,}",
         r"\newcommand{\gammaTBLow}{%s}" % f"{lo['total_benefit']:,.1f}",
         r"\newcommand{\gammaTBMid}{%s}" % f"{mid['total_benefit']:,.1f}",
         r"\newcommand{\gammaTBHigh}{%s}" % f"{hi['total_benefit']:,.1f}",
         r"\newcommand{\gammaCorrLow}{%d}" % lo["n_corridors"],
         r"\newcommand{\gammaCorrMid}{%d}" % mid["n_corridors"],
         r"\newcommand{\gammaCorrHigh}{%d}" % hi["n_corridors"],
         r"\newcommand{\gammaAreasLow}{%d}" % lo["areas_positive"],
         r"\newcommand{\gammaAreasMid}{%d}" % mid["areas_positive"],
         r"\newcommand{\gammaAreasHigh}{%d}" % hi["areas_positive"],
         r"\newcommand{\gammaGiniLow}{%.3f}" % lo["gini_increments"],
         r"\newcommand{\gammaGiniMid}{%.3f}" % mid["gini_increments"],
         r"\newcommand{\gammaGiniHigh}{%.3f}" % hi["gini_increments"],
         r"\newcommand{\gammaAreasMax}{%d}" % max(r["areas_positive"] for r in rows.values()),
         r"\newcommand{\gammaAreasMin}{%d}" % min(r["areas_positive"] for r in rows.values()),
         r"\newcommand{\freeShareGammaLow}{%.1f}" % (100 * lo["mean_free_edge_share"]),
         r"\newcommand{\freeShareGammaMid}{%.1f}" % (100 * mid["mean_free_edge_share"]),
         r"\newcommand{\freeShareGammaHigh}{%.1f}" % (100 * hi["mean_free_edge_share"]),
         r"\newcommand{\gammaNonCandLow}{%.1f}" % (100 * lo["non_candidate_cost_share"]),
         r"\newcommand{\gammaNonCandMid}{%.1f}" % (100 * mid["non_candidate_cost_share"]),
         r"\newcommand{\gammaMinMaxLow}{%.2f}" % lo["min_max_levels"],
         r"\newcommand{\gammaMinMaxMid}{%.2f}" % mid["min_max_levels"]]
    Path(OUT / "gamma_macros.tex").write_text("\n".join(M), encoding="utf-8")
    log("wrote data/outputs/gamma_macros.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--percentile", type=int, help="compute the row for this percentile")
    parser.add_argument("--collect", action="store_true", help="assemble the CSV, table and macros")
    args = parser.parse_args()

    if args.collect:
        collect()
    elif args.percentile is not None:
        run_one(args.percentile)
    else:
        parser.error("pass --percentile N or --collect")
