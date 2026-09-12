"""
Stage 2 of the final-report experiments: load the pool from stage 1, run the
alpha sweep, the baselines and the exact check, and write the CSVs and figures
the report uses.
"""
import csv
import pickle
import random
import sys
import time
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bgc.baselines import do_nothing, hottest_edges_baseline, random_baseline
from bgc.metrics import (free_edge_ethics_check, gini, min_max_ratio, price_of_fairness,
                         solution_shape, total_benefit, where_the_loss_falls)
from bgc.parkgraph import build_park_graph
from bgc.parkgraph import report as parkgraph_report
from bgc.selection import budget_range, cost_of, exact_check, greedy
from bgc.statareas import compute_park_quality, compute_vulnerability
from bgc.welfare import compute_b_z
from run_pipeline import compute_area_metrics

OUT = Path("data/outputs")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def evaluate(G, edge_union, corridors, pop, s0, areas, gamma):
    """Every metric the report reports, for one plan."""
    x = {e: 1 for e in edge_union}
    b = compute_b_z(G, x, pop)
    levels = [s0.get(z, 0.0) + b.get(z, 0.0) for z in areas]
    increments = [b.get(z, 0.0) for z in areas]
    shape = solution_shape(G, corridors)
    ethics = free_edge_ethics_check(edge_union, G, gamma) if edge_union else {}
    # propose.tex funds only E_cand (m_e = 1), but nothing in Phase 1 or Phase 3
    # enforces that, so measure how much of each plan it actually costs.
    non_cand = [e for e in edge_union if G.edges[e].get("m_e") != 1]
    return {
        "n_corridors": shape["n_corridors"],
        "n_edges": len(edge_union),
        "total_length_m": shape["total_length_m"],
        "shared_edge_cost_share": shape["shared_edge_cost_share"],
        "cost": cost_of(edge_union, G),
        "total_benefit": total_benefit(G, x, pop),
        # "reached" = has a funded edge; "positive" = actually gains something. They
        # differ because a free edge is funded-but-worthless, so a plan can touch an
        # area without delivering anything there.
        "areas_reached": len(b),
        "areas_positive": sum(1 for val in b.values() if val > 0),
        "top_area_benefit_share": (max(b.values()) / sum(b.values())) if b and sum(b.values()) > 0 else 0.0,
        "gini_levels": gini(levels),
        "gini_increments": gini(increments),
        "min_max_levels": min_max_ratio(levels),
        "min_max_increments": min_max_ratio(increments),
        "mean_free_edge_share": (sum(ethics.values()) / len(ethics)) if ethics else 0.0,
        "non_candidate_edges": len(non_cand),
        "non_candidate_cost_share": (cost_of(non_cand, G) / cost_of(edge_union, G)) if edge_union and cost_of(edge_union, G) > 0 else 0.0,
    }, b


def write_csv(path, rows, key_name):
    if not rows:
        return
    fields = list(next(iter(rows.values())).keys())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([key_name, *fields])
        for k, row in rows.items():
            w.writerow([k, *[row[f] for f in fields]])
    log(f"wrote {path}")


def main():
    with open(OUT / "report_pool.pkl", "rb") as f:
        d = pickle.load(f)
    G, gamma, pool, green = d["G"], d["gamma"], d["pool"], d["green"]
    log(f"loaded pool: {len(pool)} corridors, gamma={gamma:.4f}, generation={d['generation']}")

    pg = parkgraph_report(build_park_graph(green, pool))
    log(f"park graph: {pg}")

    am = compute_area_metrics()
    pop, macro, v, s0 = am["pop"], am["macro"], am["v"], am["s0"]
    q = compute_park_quality(green)
    areas = [z for z in pop if pop[z] > 0 and z in s0 and z in macro and z in v]
    log(f"statistical areas usable for welfare: {len(areas)}/{len(pop)}")

    low, high = budget_range(pool, G)
    log(f"budget range: cheapest corridor={low:.1f}, whole pool={high:.1f}")

    # How many corridors would survive if m_e were actually enforced? A corridor
    # is out if it needs work on an excluded edge; crossing a free one costs nothing.
    def needs_work(e):
        g_e = G.edges[e].get("g_e")
        return not (g_e is not None and g_e == g_e and g_e >= gamma)

    clean = [c for c in pool if not any(G.edges[e].get("m_e") != 1 and needs_work(e) for e in c.edges)]
    log(f"corridors surviving strict m_e enforcement: {len(clean)}/{len(pool)} "
        f"({len(clean) / len(pool):.1%})")
    with open(OUT / "m_e_feasibility.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pool_size", "corridors_clean_under_m_e", "share"])
        w.writerow([len(pool), len(clean), len(clean) / len(pool) if pool else 0.0])

    # Budget sweep at alpha = 0: picks a working B, and is a result in itself.
    budget_rows = {}
    chosen_B = None
    for frac in [0.005, 0.01, 0.02, 0.05]:
        B = high * frac
        t = time.time()
        S, eu = greedy(pool, G, B, 0.0, areas, s0, macro, v, pop, q=q, lam=1.0)
        m, _ = evaluate(G, eu, S, pop, s0, areas, gamma)
        m["budget"] = B
        m["seconds"] = round(time.time() - t, 1)
        budget_rows[frac] = m
        log(f"  B={frac:.1%} of pool ({B:.0f}) -> {m['n_corridors']} corridors, cost {m['cost']:.0f}, {m['seconds']}s")
        if chosen_B is None and 10 <= m["n_corridors"] <= 120:
            chosen_B = B
    if chosen_B is None:
        chosen_B = high * 0.01
    write_csv(OUT / "budget_sweep.csv", budget_rows, "pool_cost_fraction")
    log(f"chosen B for the alpha sweep: {chosen_B:.0f}")

    # Alpha sweep.
    alphas = [0, 0.25, 0.5, 0.75, 0.9]
    alpha_rows, b_by_alpha, edges_by_alpha = {}, {}, {}
    tb0 = None
    for alpha in alphas:
        t = time.time()
        S, eu = greedy(pool, G, chosen_B, alpha, areas, s0, macro, v, pop, q=q, lam=1.0)
        edges_by_alpha[alpha] = eu
        m, b = evaluate(G, eu, S, pop, s0, areas, gamma)
        if alpha == 0:
            tb0 = m["total_benefit"]
        m["price_of_fairness"] = price_of_fairness(tb0, m["total_benefit"])
        m["seconds"] = round(time.time() - t, 1)
        alpha_rows[alpha] = m
        b_by_alpha[alpha] = b
        log(f"  alpha={alpha}: {m['n_corridors']} corridors, TB={m['total_benefit']:.1f}, "
            f"gini_inc={m['gini_increments']:.3f}, PoF={m['price_of_fairness']:.3f}, {m['seconds']}s")
    write_csv(OUT / "alpha_sweep.csv", alpha_rows, "alpha")

    with open(OUT / "b_by_alpha.pkl", "wb") as f:
        pickle.dump({"b_by_alpha": b_by_alpha, "areas": areas, "s0": s0, "pop": pop,
                     "macro": macro, "v": v, "B": chosen_B, "budget_range": (low, high),
                     "park_graph": pg}, f)

    # Baselines, scored with exactly the same metrics as the greedy plans.
    base_rows = {"do_nothing": evaluate(G, do_nothing(), [], pop, s0, areas, gamma)[0]}
    rnd_S, rnd_eu = random_baseline(pool, G, chosen_B)
    base_rows["random_corridors"] = evaluate(G, rnd_eu, rnd_S, pop, s0, areas, gamma)[0]
    base_rows["hottest_edges"] = evaluate(G, hottest_edges_baseline(G, chosen_B), [], pop, s0, areas, gamma)[0]
    base_rows["greedy_alpha_0"] = alpha_rows[0]
    base_rows["greedy_alpha_0.9"] = alpha_rows[0.9]
    for k, m in base_rows.items():
        log(f"  baseline {k}: TB={m['total_benefit']:.1f} cost={m['cost']:.0f} "
            f"gini_inc={m['gini_increments']:.3f} areas={m['areas_positive']}")
    write_csv(OUT / "baselines.csv", base_rows, "plan")

    # Exact MIP check on a sub-sampled pool small enough for CBC.
    sub = random.Random(0).sample(pool, min(250, len(pool)))
    _, sub_high = budget_range(sub, G)
    B_sub = sub_high * 0.05
    t = time.time()
    _, _, ex_obj = exact_check(sub, G, B_sub, gamma, areas, s0, macro, v, pop, lam=1.0, q=None)
    _, g_eu = greedy(sub, G, B_sub, 0.0, areas, s0, macro, v, pop, q=None, lam=1.0)
    g_obj = sum(macro.get(G.edges[e].get("z_e"), 0.0) * G.edges[e].get("micro_e", 0.0) for e in g_eu)
    gap = (ex_obj - g_obj) / ex_obj if ex_obj else 0.0
    log(f"exact check on {len(sub)} corridors, B={B_sub:.0f}: exact={ex_obj:.2f} "
        f"greedy={g_obj:.2f} gap={gap:.2%} ({time.time() - t:.0f}s)")
    with open(OUT / "exact_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pool_size", "budget", "exact_objective", "greedy_objective", "relative_gap"])
        w.writerow([len(sub), B_sub, ex_obj, g_obj, gap])
    exact = {"pool": len(sub), "budget": B_sub, "exact_obj": ex_obj, "greedy_obj": g_obj, "gap": gap}

    # propose.tex promises a check on the 31 areas with no CRAF fragility score:
    # they take the middle vulnerability level, so what happens if they take the
    # lowest or the highest instead? v_z never touches the routing weights, so
    # this reselects on the same pool rather than regenerating one.
    base_cfg = yaml.safe_load(open("config.yaml"))
    levels = base_cfg["welfare"]["vulnerability_levels"]
    vuln_rows = {}
    for i, fallback in enumerate(["low", "middle", "high"]):
        cfg = dict(base_cfg)
        cfg["welfare"] = dict(base_cfg["welfare"])
        cfg["welfare"]["vulnerability_missing_fallback"] = fallback
        tmp = Path(f"_tmp_vuln_{fallback}.yaml")
        tmp.write_text(yaml.safe_dump(cfg))
        try:
            v_alt = compute_vulnerability(str(tmp))
        finally:
            tmp.unlink(missing_ok=True)
        S_v, eu_v = greedy(pool, G, chosen_B, 0.5, areas, s0, macro, v_alt, pop, q=q, lam=1.0)
        m_v, _ = evaluate(G, eu_v, S_v, pop, s0, areas, gamma)
        m_v["fallback_level"] = levels[i]
        vuln_rows[fallback] = m_v
        log(f"  vulnerability fallback={fallback} (v={levels[i]}): {m_v['n_corridors']} corridors, "
            f"TB={m_v['total_benefit']:.1f}, areas={m_v['areas_positive']}, "
            f"gini_inc={m_v['gini_increments']:.3f}")
    write_csv(OUT / "vulnerability_sensitivity.csv", vuln_rows, "missing_fallback")

    n_excluded = sum(1 for _, _, _, dd in G.edges(keys=True, data=True) if dd.get("m_e") != 1)
    gstats = {"n_edges": G.number_of_edges(), "n_excluded": n_excluded,
              "n_nodes": G.number_of_nodes(), "n_parks": len(green), "n_pairs": len(d["pairs"])}

    make_figures(alpha_rows, budget_rows, base_rows, b_by_alpha)
    plot_plans(G, edges_by_alpha)
    emit_tables(alpha_rows, budget_rows, base_rows, len(pool), len(clean), chosen_B, low, high, gamma, pg,
                d["generation"], len(areas), exact, gstats, b_by_alpha, vuln_rows)
    log("stage 2 done")


def _f(x, nd=2):
    if x is None:
        return "---"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}"


def emit_tables(alpha_rows, budget_rows, base_rows, n_pool, n_clean, B, low, high, gamma, pg,
                gen, n_areas, exact, gstats, b_by_alpha, vuln_rows):
    """LaTeX tables straight from the numbers, so the report cannot drift from the data."""
    L = []
    L.append("% generated by scripts/report_stage2_analysis.py -- do not edit by hand")
    L.append(r"\newcommand{\genTheta}{%s}" % ", ".join(str(t) for t in gen["theta_grid"]))
    L.append(r"\newcommand{\genRounds}{%d}" % gen["penalty_rounds"])
    L.append(r"\newcommand{\genK}{%d}" % gen["k_nearest_parks"])
    L.append(r"\newcommand{\genRho}{%d}" % gen["rho_penalty"])
    L.append(r"\newcommand{\poolSize}{%s}" % f"{n_pool:,}")
    L.append(r"\newcommand{\poolClean}{%s}" % f"{n_clean:,}")
    L.append(r"\newcommand{\poolCleanPct}{%s}" % f"{100 * n_clean / n_pool:.1f}")
    L.append(r"\newcommand{\gammaVal}{%.4f}" % gamma)
    L.append(r"\newcommand{\budgetUsed}{%s}" % f"{B:,.0f}")
    L.append(r"\newcommand{\budgetLow}{%s}" % f"{low:,.0f}")
    L.append(r"\newcommand{\budgetHigh}{%s}" % f"{high:,.0f}")
    L.append(r"\newcommand{\nParksH}{%s}" % f"{pg['n_parks']:,}")
    L.append(r"\newcommand{\nCompH}{%s}" % f"{pg['n_components']:,}")
    L.append(r"\newcommand{\nAreasUsable}{%d}" % n_areas)

    # Every number the Results prose quotes, emitted as a macro so the narrative
    # cannot drift from the CSVs the way hand-transcribed figures do.
    alphas = sorted(alpha_rows)
    a0, aH = alpha_rows[alphas[0]], alpha_rows[alphas[-1]]
    fracs = sorted(budget_rows)
    bLo, bHi = budget_rows[fracs[0]], budget_rows[fracs[-1]]
    dn, rnd, hot = base_rows["do_nothing"], base_rows["random_corridors"], base_rows["hottest_edges"]

    def mac(name, value):
        L.append(r"\newcommand{\%s}{%s}" % (name, value))

    mac("alphaHigh", f"{alphas[-1]:g}")
    mac("aZeroCorridors", f"{a0['n_corridors']:,}")
    mac("aZeroEdges", f"{a0['n_edges']:,}")
    mac("aZeroCost", f"{a0['cost']:,.0f}")
    mac("aZeroTB", f"{a0['total_benefit']:,.1f}")
    mac("aHighCorridors", f"{aH['n_corridors']:,}")
    mac("aHighEdges", f"{aH['n_edges']:,}")
    mac("aHighCost", f"{aH['cost']:,.0f}")
    mac("aHighTB", f"{aH['total_benefit']:,.1f}")
    mac("nDistinctPlans", f"{len({(r['n_edges'], round(r['total_benefit'], 6)) for r in alpha_rows.values()})}")
    mac("pofPct", f"{100 * aH['price_of_fairness']:.1f}")
    mac("giniIncZero", f"{a0['gini_increments']:.3f}")
    mac("giniIncHigh", f"{aH['gini_increments']:.3f}")
    mac("giniLevZero", f"{a0['gini_levels']:.4f}")
    mac("giniLevHigh", f"{aH['gini_levels']:.4f}")
    mac("minMaxLevZero", f"{a0['min_max_levels']:.2f}")
    mac("minMaxLevHigh", f"{aH['min_max_levels']:.2f}")
    mac("areasServed", f"{a0['areas_positive']}")
    mac("topShareZero", f"{100 * a0['top_area_benefit_share']:.1f}")
    mac("topShareHigh", f"{100 * aH['top_area_benefit_share']:.1f}")
    mac("sharedCostMin", f"{100 * min(r['shared_edge_cost_share'] for r in alpha_rows.values()):.0f}")
    mac("sharedCostMax", f"{100 * max(r['shared_edge_cost_share'] for r in alpha_rows.values()):.0f}")
    mac("freeShareAZero", f"{100 * a0['mean_free_edge_share']:.1f}")
    mac("freeShareAHigh", f"{100 * aH['mean_free_edge_share']:.1f}")
    mac("nonCandSharePct", f"{100 * a0['non_candidate_cost_share']:.0f}")

    # Who paid for the fairer plan (metrics.where_the_loss_falls).
    delta = where_the_loss_falls(b_by_alpha[alphas[0]], b_by_alpha[alphas[-1]])
    losers = sorted(d for d in delta.values() if d < 0)
    gainers = sorted((d for d in delta.values() if d > 0), reverse=True)
    mac("lossAreasTotal", f"{len(delta)}")
    mac("lossNumLosers", f"{len(losers)}")
    mac("lossNumGainers", f"{len(gainers)}")
    mac("lossNumUnchanged", f"{len(delta) - len(losers) - len(gainers)}")
    mac("lossWorst", f"{abs(losers[0]):.4f}" if losers else "0")
    mac("lossBest", f"{gainers[0]:.4f}" if gainers else "0")

    mac("budgetSmallB", f"{bLo['budget']:,.0f}")
    mac("budgetSmallCost", f"{bLo['cost']:,.0f}")
    mac("budgetSmallTB", f"{bLo['total_benefit']:,.0f}")
    mac("budgetLargeB", f"{bHi['budget']:,.0f}")
    mac("budgetLargeCost", f"{bHi['cost']:,.0f}")
    mac("budgetLargeTB", f"{bHi['total_benefit']:,.0f}")
    mac("budgetFactor", f"{bHi['budget'] / bLo['budget']:.0f}")
    mac("benefitFactor", f"{bHi['total_benefit'] / bLo['total_benefit']:.2f}")
    mac("budgetGiniLow", f"{bLo['gini_increments']:.3f}")
    mac("budgetGiniHigh", f"{bHi['gini_increments']:.3f}")
    mac("budgetAreasLow", f"{bLo['areas_positive']}")
    mac("budgetAreasHigh", f"{bHi['areas_positive']}")
    mac("budgetTopLow", f"{100 * bLo['top_area_benefit_share']:.1f}")
    mac("budgetTopHigh", f"{100 * bHi['top_area_benefit_share']:.1f}")
    mac("freeShareMin", f"{100 * min(r['mean_free_edge_share'] for r in budget_rows.values()):.1f}")
    mac("freeShareMax", f"{100 * max(r['mean_free_edge_share'] for r in budget_rows.values()):.1f}")

    mac("doNothingGiniLev", f"{dn['gini_levels']:.4f}")
    mac("doNothingMinMax", f"{dn['min_max_levels']:.2f}")
    mac("randTB", f"{rnd['total_benefit']:,.1f}")
    mac("randCorridors", f"{rnd['n_corridors']:,}")
    mac("randAreas", f"{rnd['areas_positive']}")
    mac("heatTB", f"{hot['total_benefit']:,.1f}")
    mac("heatEdges", f"{hot['n_edges']:,}")
    mac("heatAreas", f"{hot['areas_positive']}")
    mac("heatReached", f"{hot['areas_reached']}")
    mac("heatTopShare", f"{100 * hot['top_area_benefit_share']:.1f}")
    mac("heatGiniInc", f"{hot['gini_increments']:.3f}")
    mac("heatGiniLev", f"{hot['gini_levels']:.4f}")
    mac("heatFreeShare", f"{100 * hot['mean_free_edge_share']:.1f}")
    mac("greedyOverRandomPct", f"{100 * (a0['total_benefit'] / rnd['total_benefit'] - 1):.0f}")
    mac("greedyOverHeatPct", f"{100 * (a0['total_benefit'] / hot['total_benefit'] - 1):.0f}")
    mac("heatBelowGreedyPct", f"{100 * (1 - hot['total_benefit'] / a0['total_benefit']):.0f}")

    mac("exactPool", f"{exact['pool']:,}")
    mac("exactBudget", f"{exact['budget']:,.0f}")
    mac("exactObj", f"{exact['exact_obj']:,.2f}")
    mac("exactGreedyObj", f"{exact['greedy_obj']:,.2f}")
    mac("exactGapPct", f"{100 * exact['gap']:.2f}")
    mac("exactCapturePct", f"{100 * (1 - exact['gap']):.1f}")
    mac("excludedSharePct", f"{100 * gstats['n_excluded'] / gstats['n_edges']:.1f}")
    mac("nEdgesGraph", f"{gstats['n_edges']:,}")
    mac("nNodesGraph", f"{gstats['n_nodes']:,}")
    mac("nParks", f"{gstats['n_parks']:,}")
    mac("nParkPairs", f"{gstats['n_pairs']:,}")
    mac("areasAtZero", f"{n_areas - a0['areas_positive']}")

    vLo, vMid, vHi = vuln_rows["low"], vuln_rows["middle"], vuln_rows["high"]
    mac("vulnTBLow", f"{vLo['total_benefit']:,.1f}")
    mac("vulnTBMid", f"{vMid['total_benefit']:,.1f}")
    mac("vulnTBHigh", f"{vHi['total_benefit']:,.1f}")
    mac("vulnAreasMid", f"{vMid['areas_positive']}")
    mac("vulnDistinct", f"{len({(r['n_edges'], round(r['total_benefit'], 6)) for r in vuln_rows.values()})}")
    mac("vulnSpreadPct", f"{100 * (max(r['total_benefit'] for r in vuln_rows.values()) / min(r['total_benefit'] for r in vuln_rows.values()) - 1):.1f}")

    Path(OUT / "report_macros.tex").write_text("\n".join(L), encoding="utf-8")

    # vulnerability fallback table
    Vt = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"level for the 31 & $v_z$ & corridors & cost & total benefit & Gini (incr.) \\",
          r"\midrule"]
    vnames = {"low": "lowest", "middle": r"middle$^\star$", "high": "highest"}
    for k, r in vuln_rows.items():
        Vt.append(f"{vnames[k]} & {_f(r['fallback_level'],2)} & {_f(r['n_corridors'],0)} & "
                  f"{_f(r['cost'],0)} & {_f(r['total_benefit'],1)} & {_f(r['gini_increments'],3)} \\\\")
    Vt += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_vuln.tex").write_text("\n".join(Vt), encoding="utf-8")

    # alpha sweep table
    A = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"$\alpha$ & corridors & cost & total benefit & Gini (incr.) & Gini (levels) & PoF \\", r"\midrule"]
    for a, r in alpha_rows.items():
        A.append(f"{a} & {_f(r['n_corridors'],0)} & {_f(r['cost'],0)} & {_f(r['total_benefit'],1)} & "
                 f"{_f(r['gini_increments'],3)} & {_f(r['gini_levels'],3)} & {_f(r['price_of_fairness'],3)} \\\\")
    A += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_alpha.tex").write_text("\n".join(A), encoding="utf-8")

    # shape table
    S = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"$\alpha$ & edges & length (km) & shared cost & areas served & free-edge share \\", r"\midrule"]
    for a, r in alpha_rows.items():
        S.append(f"{a} & {_f(r['n_edges'],0)} & {_f(r['total_length_m']/1000,1)} & "
                 f"{_f(100*r['shared_edge_cost_share'],1)}\\% & {_f(r['areas_positive'],0)} & "
                 f"{_f(100*r['mean_free_edge_share'],1)}\\% \\\\")
    S += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_shape.tex").write_text("\n".join(S), encoding="utf-8")

    # baselines table
    names = {"do_nothing": "do nothing", "random_corridors": "random corridors",
             "hottest_edges": "hottest edges", "greedy_alpha_0": r"greedy $\alpha=0$",
             "greedy_alpha_0.9": r"greedy $\alpha=0.9$"}
    Bt = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"plan & corridors & cost & total benefit & areas served & Gini (incr.) \\", r"\midrule"]
    for k, r in base_rows.items():
        Bt.append(f"{names.get(k,k)} & {_f(r['n_corridors'],0)} & {_f(r['cost'],0)} & "
                  f"{_f(r['total_benefit'],1)} & {_f(r['areas_positive'],0)} & {_f(r['gini_increments'],3)} \\\\")
    Bt += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_baselines.tex").write_text("\n".join(Bt), encoding="utf-8")

    # non-candidate spend table
    Nt = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
          r"$\alpha$ & non-candidate edges funded & share of plan cost \\", r"\midrule"]
    for a, r in alpha_rows.items():
        Nt.append(f"{a} & {_f(r['non_candidate_edges'],0)} & {_f(100*r['non_candidate_cost_share'],1)}\\% \\\\")
    Nt += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_noncand.tex").write_text("\n".join(Nt), encoding="utf-8")

    # budget sweep table
    Bs = [r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
          r"budget (\% of pool) & $B$ & corridors & cost & total benefit \\", r"\midrule"]
    for fr, r in budget_rows.items():
        Bs.append(f"{100*fr:.1f}\\% & {_f(r['budget'],0)} & {_f(r['n_corridors'],0)} & "
                  f"{_f(r['cost'],0)} & {_f(r['total_benefit'],1)} \\\\")
    Bs += [r"\bottomrule", r"\end{tabular}"]
    Path(OUT / "tab_budget.tex").write_text("\n".join(Bs), encoding="utf-8")
    log("latex tables written")


def plot_plans(G, edges_by_alpha):
    """The alpha = 0 plan and the alpha = 0.9 plan, drawn on the real network."""
    import osmnx as ox

    edges = ox.graph_to_gdfs(G, nodes=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))
    for ax, alpha in zip(axes, [0, max(edges_by_alpha)]):
        edges.plot(ax=ax, color="#d8d8d8", linewidth=0.25)
        keys = [e for e in edges_by_alpha[alpha] if e in edges.index]
        if keys:
            edges.loc[keys].plot(ax=ax, color="#d1495b", linewidth=1.9)
        ax.set_title(f"alpha = {alpha}   ({len(edges_by_alpha[alpha])} funded edges)", fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(OUT / "fig_plans_map.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    log("plan maps written")


def make_figures(alpha_rows, budget_rows, base_rows, b_by_alpha):
    alphas = list(alpha_rows.keys())
    plt.rcParams.update({"figure.dpi": 130, "font.size": 8})

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
    ax[0, 0].plot(alphas, [alpha_rows[a]["total_benefit"] for a in alphas], "o-", color="#2f6f4f")
    ax[0, 0].set_title("Total benefit")
    ax[0, 1].plot(alphas, [alpha_rows[a]["gini_increments"] for a in alphas], "o-", label="increments")
    ax[0, 1].plot(alphas, [alpha_rows[a]["gini_levels"] for a in alphas], "s--", label="levels")
    ax[0, 1].set_title("Gini")
    ax[0, 1].legend()
    ax[1, 0].plot(alphas, [alpha_rows[a]["price_of_fairness"] for a in alphas], "o-", color="#b4462f")
    ax[1, 0].set_title("Price of fairness")
    ax[1, 1].plot(alphas, [alpha_rows[a]["areas_positive"] for a in alphas], "o-", color="#3d5a80")
    ax[1, 1].set_title("Statistical areas receiving benefit")
    for a in ax.ravel():
        a.set_xlabel("alpha")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_alpha_sweep.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    vals = sorted(where_the_loss_falls(b_by_alpha[0], b_by_alpha[max(alphas)]).values())
    ax.bar(range(len(vals)), vals, color=["#b4462f" if x < 0 else "#2f6f4f" for x in vals])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"Change in per-area benefit, alpha 0 to {max(alphas)}")
    ax.set_xlabel("statistical areas, sorted by change")
    ax.set_ylabel("change in b_z")
    fig.tight_layout()
    fig.savefig(OUT / "fig_where_loss_falls.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    names = [k for k in base_rows if k != "do_nothing"]
    ax[0].bar(range(len(names)), [base_rows[n]["total_benefit"] for n in names], color="#2f6f4f")
    ax[0].set_title("Total benefit")
    ax[1].bar(range(len(names)), [base_rows[n]["gini_increments"] for n in names], color="#b4462f")
    ax[1].set_title("Gini of increments")
    for a in ax:
        a.set_xticks(range(len(names)))
        a.set_xticklabels(names, rotation=20, ha="right")
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_baselines.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    fr = list(budget_rows.keys())
    ax.plot([f * 100 for f in fr], [budget_rows[f]["total_benefit"] for f in fr], "o-", color="#3d5a80")
    ax.set_xlabel("budget, % of whole-pool cost")
    ax.set_ylabel("total benefit")
    ax.set_title("Benefit vs budget (alpha = 0)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget_sweep.png")
    plt.close(fig)
    log("figures written")


if __name__ == "__main__":
    main()
