"""
Flask backend for the Bologna Green Corridors interactive explorer.

Serves the processed street graph, green areas and terminals as GeoJSON, and
exposes a /api/solve endpoint that runs the same greedy selection and
baselines as the CLI pipeline (scripts/run_pipeline.py) against an
interactive-speed demo corridor pool (see config['webapp'] -- a curated
subset of parks, not the full research-grade run).
"""
import gc
import pickle
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

_T0 = time.time()


def log(msg):
    """Timestamped startup line -- the imports and the pool cache below take long
    enough that a silent terminal looks like a hang."""
    print(f"[{time.time() - _T0:6.1f}s] {msg}", flush=True)


log("importing geospatial stack (osmnx/geopandas/shapely/sklearn)...")

import yaml
from flask import Flask, jsonify, request, send_from_directory

import geopandas as gpd
import osmnx as ox

import run_pipeline as rp
from bgc.baselines import do_nothing, hottest_edges_baseline, random_baseline
from bgc.corridors import generate_pool
from bgc.graph import _crosses_any, apply_improvements, load_buildings
from bgc.metrics import (
    free_edge_ethics_check,
    gini,
    min_max_ratio,
    price_of_fairness,
    solution_shape,
    total_benefit,
    where_the_loss_falls,
)
from bgc.parkgraph import build_park_graph
from bgc.parkgraph import report as parkgraph_report
from bgc.selection import budget_range, exact_check, greedy
from bgc.statareas import compute_park_quality
from bgc.terminals import build_terminals, load_green_areas
from bgc.welfare import compute_b_z

log("imports done")

STATE = {}
STATE_LOCK = threading.Lock()


def pool_cache_path(config, percentile):
    """
    Where the pool for one gamma percentile lives. The config default keeps the
    original filename, so an existing cache is still found; the sensitivity
    percentiles get a suffixed sibling (see scripts/build_gamma_pools.py).
    """
    base = Path(config["webapp"]["pool_cache"])
    if percentile == config["free_edge"]["gamma_percentile"]:
        return ROOT / base
    return ROOT / base.with_name(f"{base.stem}_g{percentile}{base.suffix}")


def available_gammas(config):
    """
    Which gamma percentiles can actually be served, i.e. have a built pool. A
    pool is only valid for the gamma it was generated under -- gamma decides
    which edges are free, which changes routing -- so there is no fallback.
    """
    default = config["free_edge"]["gamma_percentile"]
    wanted = [default] + [p for p in config["free_edge"]["gamma_sensitivity_percentiles"] if p != default]
    return [p for p in sorted(wanted) if pool_cache_path(config, p).exists()]


def _clean(v):
    """NaN/None-safe float for JSON."""
    if v is None:
        return None
    try:
        if v != v:  # NaN
            return None
    except TypeError:
        return v
    return v


def load_exclusion_sets(G, config):
    """
    Which edges cross a large square, and which cross a building footprint.

    flag_candidates folds both rules into a single m_e, so the two sets are
    re-derived here to be toggled independently. The spatial joins take a
    couple of minutes (the building layer is 18 MB), so the result is cached
    next to the pool.
    """
    cache_path = ROOT / config["webapp"]["exclusions_cache"]
    if cache_path.exists():
        log(f"loading exclusion sets from {cache_path.name}...")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    log("building exclusion sets (spatial joins, this takes a couple of minutes)...")
    excl = config["exclusions"]
    edges = ox.graph_to_gdfs(G, nodes=False)

    squares = gpd.read_file(config["paths"]["aree_stradali"]).to_crs(edges.crs)
    squares = squares[
        (squares["descrizion"] == excl["square_description"])
        & (squares["area_ogg"] > excl["square_area_threshold_m2"])
    ]
    in_square = _crosses_any(edges, squares)
    in_building = _crosses_any(edges, load_buildings().to_crs(edges.crs))

    sets = {
        "square": {key for key, hit in zip(edges.index, in_square) if hit},
        "building": {key for key, hit in zip(edges.index, in_building) if hit},
    }
    with open(cache_path, "wb") as f:
        pickle.dump(sets, f)
    log(f"exclusion sets: {len(sets['square'])} square edges, {len(sets['building'])} building edges")
    return sets


def eligible_pool(include_squares, include_buildings):
    """
    The corridors that may be funded under the current toggles.

    A corridor is out if it needs WORK on an edge whose rule is switched off;
    edges that are already green are free, so crossing one of those costs
    nothing and blocks nothing.
    """
    excluded = STATE["excluded"]
    blocked = set()
    if not include_squares:
        blocked |= excluded["square"]
    if not include_buildings:
        blocked |= excluded["building"]
    if not blocked:
        return STATE["pool"]

    G, gamma = STATE["G"], STATE["gamma"]

    def needs_work(e):
        g_e = G.edges[e].get("g_e")
        return not (g_e is not None and g_e == g_e and g_e >= gamma)

    return [c for c in STATE["pool"] if not any(e in blocked and needs_work(e) for e in c.edges)]


def init_state(config_path="config.yaml", percentile=None):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    web_cfg = config["webapp"]

    if percentile is None:
        percentile = config["free_edge"]["gamma_percentile"]
    cache_path = pool_cache_path(config, percentile)
    if cache_path.exists():
        log(f"loading cached pool from {cache_path.name} ({cache_path.stat().st_size / 1e6:.0f} MB)...")
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        # Drop the outgoing pool before the new one lands: two are far too much
        # to hold at once (the process has already been OOM-killed holding one).
        excluded = STATE.get("excluded")
        STATE.clear()
        gc.collect()
        STATE.update(cached)
        STATE["config"] = config
        STATE["gamma_percentile"] = percentile
        # Edge keys come from the same base graph at every gamma, so the square
        # and building sets are gamma-independent and survive a pool swap.
        STATE["excluded"] = excluded if excluded is not None else load_exclusion_sets(STATE["G"], config)
        log(
            f"cache loaded (gamma p{percentile}): {STATE['G'].number_of_edges()} edges, "
            f"{len(STATE['pool'])} corridors, {len(STATE['green_areas'])} parks, "
            f"{len(STATE['areas'])} statistical areas"
        )
        return STATE

    log("init_state: building base graph...")
    G_base = rp.build_base_graph(config_path)
    log("init_state: applying improvements/free-edge rule...")
    G, gamma = apply_improvements(G_base, config_path=config_path)

    green_areas_all = load_green_areas(config_path)
    q_all = compute_park_quality(green_areas_all, config_path)
    green_areas_all["q_p"] = green_areas_all["park_id"].map(q_all)
    green_areas = green_areas_all.sort_values("q_p", ascending=False).head(web_cfg["n_parks"]).reset_index(drop=True)
    green_areas["park_id"] = range(len(green_areas))  # re-index to a compact, contiguous id space
    q = dict(zip(green_areas["park_id"], green_areas["q_p"]))

    log(f"init_state: {len(green_areas)} demo parks selected, snapping terminals...")
    T, area_of_terminal = build_terminals(green_areas, G, config_path)
    terminals_by_park = rp.terminals_by_park_map(area_of_terminal)
    log(f"init_state: {len(T)} terminals across {len(terminals_by_park)} parks")

    area_metrics = rp.compute_area_metrics(config_path)

    park_pairs = rp.nearest_park_pairs(green_areas, web_cfg["k_nearest_parks"])
    gen_config_path = cache_path.with_suffix(".gen_config.yaml")
    gen_config = dict(config)
    gen_config["generation"] = dict(config["generation"])
    gen_config["generation"]["theta_grid"] = web_cfg["theta_grid"]
    gen_config["generation"]["penalty_rounds"] = web_cfg["penalty_rounds"]
    with open(gen_config_path, "w") as f:
        yaml.safe_dump(gen_config, f)

    def progress(theta, round_index, pairs_done, n_pairs, pool_size):
        if pairs_done % 50 == 0 or pairs_done == n_pairs:
            log(f"  theta={theta} round={round_index}: {pairs_done}/{n_pairs} pairs, pool so far={pool_size}")

    log(f"init_state: generating pool over {len(park_pairs)} park pairs, thetas={web_cfg['theta_grid']}, rounds={web_cfg['penalty_rounds']}...")
    pool = generate_pool(
        G, terminals_by_park, config_path=str(gen_config_path), park_pairs=park_pairs, progress_cb=progress
    )
    gen_config_path.unlink(missing_ok=True)
    log(f"init_state: pool generation done, {len(pool)} corridors")

    areas = [z for z in area_metrics["pop"] if area_metrics["pop"][z] > 0 and z in area_metrics["s0"] and z in area_metrics["macro"] and z in area_metrics["v"]]

    STATE.update(
        {
            "G": G,
            "gamma": gamma,
            "green_areas": green_areas,
            "terminals_by_park": terminals_by_park,
            "pool": pool,
            "q": q,
            "areas": areas,
            **area_metrics,
        }
    )
    STATE["config"] = config
    STATE["gamma_percentile"] = percentile
    STATE["excluded"] = load_exclusion_sets(G, config)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({k: v for k, v in STATE.items() if k not in ("config", "excluded")}, f)

    return STATE


app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"), static_url_path="")


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/meta")
def meta():
    low, high = budget_range(STATE["pool"], STATE["G"])
    return jsonify(
        {
            "gamma": STATE["gamma"],
            "budget_low": low,
            "budget_high": high,
            "n_parks": len(STATE["green_areas"]),
            "n_corridors": len(STATE["pool"]),
            "alpha_sweep": STATE["config"]["welfare"]["alpha_sweep"],
            "lambda_default": STATE["config"]["welfare"]["lambda_park_term"],
            "gamma_percentile": STATE["gamma_percentile"],
            "gammas_available": available_gammas(STATE["config"]),
            "exact_check_max_pool": STATE["config"]["pipeline"]["exact_check_max_pool"],
        }
    )


@app.route("/api/gamma", methods=["POST"])
def set_gamma():
    """
    Swap the whole pool for the one built at another gamma percentile.

    Not a parameter of the solve: gamma decides which edges are free, which
    changes what a corridor costs and therefore where it was routed, so each
    percentile has its own pre-generated pool (scripts/build_gamma_pools.py).
    """
    body = request.get_json(force=True) or {}
    percentile = int(body.get("percentile", STATE["gamma_percentile"]))
    if percentile == STATE["gamma_percentile"]:
        return jsonify({"gamma_percentile": percentile, "gamma": STATE["gamma"], "changed": False})
    if percentile not in available_gammas(STATE["config"]):
        return jsonify({"error": f"no pool built for percentile {percentile}"}), 404

    with STATE_LOCK:
        init_state(percentile=percentile)
    low, high = budget_range(STATE["pool"], STATE["G"])
    return jsonify(
        {
            "gamma_percentile": percentile,
            "gamma": STATE["gamma"],
            "n_corridors": len(STATE["pool"]),
            "budget_low": low,
            "budget_high": high,
            "changed": True,
        }
    )


@app.route("/api/parkgraph")
def parkgraph():
    """
    The park graph H: parks as nodes, candidate corridors as edges. Its
    connected components answer whether the pool could join the city's parks
    into one network at all, before any budget is applied.
    """
    H = build_park_graph(STATE["green_areas"], STATE["pool"])
    return jsonify(parkgraph_report(H))


@app.route("/api/edges")
def edges():
    G, gamma = STATE["G"], STATE["gamma"]
    square_edges, building_edges = STATE["excluded"]["square"], STATE["excluded"]["building"]
    log(f"/api/edges: serialising {G.number_of_edges()} edges...")
    features = []
    for u, v, k, d in G.edges(keys=True, data=True):
        geom = d.get("geometry")
        if geom is not None:
            coords = [[round(x, 6), round(y, 6)] for x, y in geom.coords]
        else:
            coords = [[G.nodes[u]["x"], G.nodes[u]["y"]], [G.nodes[v]["x"], G.nodes[v]["y"]]]
        g_e = d.get("g_e")
        is_free = bool(g_e is not None and g_e == g_e and g_e >= gamma)
        # An edge can cross both; buildings win the label, and the solve uses
        # the real sets anyway, so the label only decides which colour it draws in.
        if (u, v, k) in building_edges:
            excluded_by = "building"
        elif (u, v, k) in square_edges:
            excluded_by = "square"
        else:
            excluded_by = None
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": f"{u}_{v}_{k}",
                    "m_e": int(d.get("m_e", 0) or 0),
                    "c_e": round(d.get("c_e", 0.0) or 0.0, 2),
                    "micro_e": round(d.get("micro_e", 0.0) or 0.0, 3),
                    "g_e": _clean(g_e),
                    "free": is_free,
                    "excluded_by": excluded_by,
                    "highway": d.get("highway") if isinstance(d.get("highway"), str) else str(d.get("highway")),
                },
                "geometry": {"type": "LineString", "coordinates": coords},
            }
        )
    log(f"/api/edges: {len(features)} features ready")
    return jsonify({"type": "FeatureCollection", "features": features})


@app.route("/api/nodes")
def nodes():
    """Bare [x, y] pairs rather than GeoJSON -- 24k points, and the client only needs dots."""
    G = STATE["G"]
    return jsonify([[round(d["x"], 6), round(d["y"], 6)] for _, d in G.nodes(data=True)])


@app.route("/api/parks")
def parks():
    ga = STATE["green_areas"]
    features = []
    for _, row in ga.iterrows():
        geom = row.geometry.simplify(0.00005)
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        coords = [[[[round(x, 6), round(y, 6)] for x, y in poly.exterior.coords]] for poly in polys]
        features.append(
            {
                "type": "Feature",
                "properties": {"park_id": int(row.park_id), "nome": row.nome, "q_p": round(float(row.q_p), 3)},
                "geometry": {"type": "MultiPolygon", "coordinates": coords},
            }
        )
    return jsonify({"type": "FeatureCollection", "features": features})


@app.route("/api/terminals")
def terminals():
    G = STATE["G"]
    features = []
    for node, park_id in [(t, pid) for pid, ts in STATE["terminals_by_park"].items() for t in ts]:
        if node not in G.nodes:
            continue
        n = G.nodes[node]
        features.append(
            {
                "type": "Feature",
                "properties": {"park_id": int(park_id)},
                "geometry": {"type": "Point", "coordinates": [n["x"], n["y"]]},
            }
        )
    return jsonify({"type": "FeatureCollection", "features": features})


# In-memory async job store. Greedy on the real demo pool can take anywhere
# from a couple seconds to a couple minutes depending on the budget (see
# selection.py::greedy's docstring -- this is the real cost of "recompute
# every round", not something a lazy/CELF shortcut can safely skip here), so
# /api/solve starts the work in a background thread and returns immediately;
# the client polls /api/solve/status/<job_id> for progress and, eventually,
# the result. This is what makes the GUI itself feel instant even when the
# underlying solve is not.
JOBS = {}
JOBS_LOCK = threading.Lock()


def _set_job(job_id, **fields):
    with JOBS_LOCK:
        JOBS[job_id].update(fields)


def _run_solve_job(job_id, mode, alpha, budget, lam, include_squares, include_buildings):
    try:
        G, gamma = STATE["G"], STATE["gamma"]
        pool = eligible_pool(include_squares, include_buildings)
        log(f"solve {mode}: {len(pool)}/{len(STATE['pool'])} corridors eligible under the exclusion toggles")
        pop, macro, v, s0, q, areas = STATE["pop"], STATE["macro"], STATE["v"], STATE["s0"], STATE["q"], STATE["areas"]

        def progress(round_index, n_selected, current_cost, B):
            _set_job(
                job_id,
                progress={"round": round_index, "n_selected": n_selected, "cost": current_cost, "budget": B},
            )

        if mode == "do_nothing":
            S, edge_union = [], do_nothing()
        elif mode == "random":
            S, edge_union = random_baseline(pool, G, budget)
        elif mode == "hottest":
            S, edge_union = [], hottest_edges_baseline(G, budget)
        else:
            S, edge_union = greedy(pool, G, budget, alpha, areas, s0, macro, v, pop, q=q, lam=lam, progress_cb=progress)

        x = {e: 1 for e in edge_union}
        b = compute_b_z(G, x, pop)
        tb = total_benefit(G, x, pop)
        shape = (
            solution_shape(G, S)
            if S
            else {
                "n_corridors": 0,
                "total_length_m": sum(G.edges[e].get("length", 0.0) for e in edge_union),
                "shared_edge_cost_share": 0.0,
            }
        )
        ethics = free_edge_ethics_check(edge_union, G, gamma)
        levels = [s0.get(z, 0.0) + b.get(z, 0.0) for z in areas]
        increments = [b.get(z, 0.0) for z in areas]

        result = {
            "n_pool": len(pool),
            "n_pool_total": len(STATE["pool"]),
            "edge_ids": [f"{u}_{v}_{k}" for (u, v, k) in edge_union],
            "reached_parks": sorted({int(c.p) for c in S} | {int(c.q) for c in S}),
            "metrics": {
                "cost": sum(G.edges[e].get("c_e", 0.0) for e in edge_union),
                "total_benefit": tb,
                "n_corridors": shape["n_corridors"],
                "total_length_m": shape["total_length_m"],
                "shared_edge_cost_share": shape["shared_edge_cost_share"],
                "gini_levels": gini(levels),
                "gini_increments": gini(increments),
                "min_max_levels": min_max_ratio(levels),
                "mean_free_edge_share": (sum(ethics.values()) / len(ethics)) if ethics else 0.0,
            },
        }
        _set_job(job_id, status="done", result=result)
    except Exception as exc:  # noqa: BLE001 -- surface any failure to the polling client instead of losing it in a dead thread
        _set_job(job_id, status="error", error=str(exc))


@app.route("/api/solve", methods=["POST"])
def solve():
    body = request.get_json(force=True) or {}
    alpha = float(body.get("alpha", 0.0))
    budget = float(body.get("budget", 0.0))
    lam = float(body.get("lambda", STATE["config"]["welfare"]["lambda_park_term"]))
    mode = body.get("mode", "greedy")
    include_squares = bool(body.get("include_squares", True))
    include_buildings = bool(body.get("include_buildings", True))

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "progress": {}, "result": None, "started": time.time()}

    thread = threading.Thread(
        target=_run_solve_job,
        args=(job_id, mode, alpha, budget, lam, include_squares, include_buildings),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id}), 202


def _linear_objective(edge_union, G, macro):
    """
    Sum of macro(z_e) * micro(e) over funded edges -- the objective
    selection.exact_check maximises. Greedy maximises W_alpha instead, so this
    is the only quantity on which the two can be compared like for like.
    """
    return sum(
        macro.get(G.edges[e].get("z_e"), 0.0) * G.edges[e].get("micro_e", 0.0) for e in edge_union
    )


def _run_sweep_job(job_id, budget, lam, include_squares, include_buildings):
    """
    Solve at every alpha in welfare.alpha_sweep, then report what fairness cost
    and who it moved the money to.
    """
    try:
        G = STATE["G"]
        pool = eligible_pool(include_squares, include_buildings)
        pop, macro, v, s0, q, areas = (
            STATE["pop"], STATE["macro"], STATE["v"], STATE["s0"], STATE["q"], STATE["areas"]
        )
        alphas = list(STATE["config"]["welfare"]["alpha_sweep"])
        rows = []
        b_by_alpha = {}

        for i, alpha in enumerate(alphas):
            _set_job(job_id, progress={"step": i + 1, "n_steps": len(alphas), "alpha": alpha})
            S, edge_union = greedy(pool, G, budget, alpha, areas, s0, macro, v, pop, q=q, lam=lam)
            x = {e: 1 for e in edge_union}
            b = compute_b_z(G, x, pop)
            b_by_alpha[alpha] = b
            levels = [s0.get(z, 0.0) + b.get(z, 0.0) for z in areas]
            rows.append(
                {
                    "alpha": alpha,
                    "cost": sum(G.edges[e].get("c_e", 0.0) for e in edge_union),
                    "total_benefit": total_benefit(G, x, pop),
                    "n_corridors": len(S),
                    "n_edges": len(edge_union),
                    "gini_levels": gini(levels),
                    "gini_increments": gini([b.get(z, 0.0) for z in areas]),
                    "min_max_levels": min_max_ratio(levels),
                    "edge_ids": [f"{u}_{v}_{k}" for (u, v, k) in edge_union],
                }
            )

        # Price of fairness is always measured against the alpha = 0 plan.
        tb_0 = rows[0]["total_benefit"]
        for row in rows:
            row["price_of_fairness"] = price_of_fairness(tb_0, row["total_benefit"])

        # Who paid for it: per-area change in b_z from the efficient plan to the
        # fairest one solved. Positive means better off under the fairer plan.
        shift = where_the_loss_falls(b_by_alpha[alphas[0]], b_by_alpha[alphas[-1]])
        ranked = sorted(shift.items(), key=lambda kv: kv[1], reverse=True)
        movers = [{"area": str(z), "delta_b": d} for z, d in ranked if abs(d) > 1e-12]

        _set_job(
            job_id,
            status="done",
            result={
                "alphas": alphas,
                "rows": rows,
                "compared": [alphas[0], alphas[-1]],
                "gainers": movers[:5],
                "losers": movers[-5:][::-1],
                "n_moved": len(movers),
                "n_pool": len(pool),
                "n_pool_total": len(STATE["pool"]),
            },
        )
    except Exception as exc:  # noqa: BLE001
        _set_job(job_id, status="error", error=str(exc))


def _run_exact_job(job_id, budget, lam, n_top, include_squares, include_buildings):
    """
    Solve a restricted sub-problem exactly with CBC and measure how far greedy
    falls short on it.

    CBC cannot take the whole pool (pipeline.exact_check_max_pool), so the
    sub-problem is the n_top corridors with the best standalone benefit per
    euro. The answer is therefore about THIS SUBSET, not the full pool.
    """
    try:
        G, gamma = STATE["G"], STATE["gamma"]
        pop, macro, v, s0, q, areas = (
            STATE["pop"], STATE["macro"], STATE["v"], STATE["s0"], STATE["q"], STATE["areas"]
        )
        pool = eligible_pool(include_squares, include_buildings)

        def standalone(c):
            gain = _linear_objective(c.edges, G, macro)
            return gain / c.cost if c.cost > 0 else float("inf")

        _set_job(job_id, progress={"phase": "ranking", "n_pool": len(pool)})
        subset = sorted(pool, key=standalone, reverse=True)[:n_top]

        # Greedy at alpha = 0: pure efficiency is the closest it comes to the
        # linear objective CBC maximises, so the gap measures search quality
        # rather than two different objectives disagreeing.
        _set_job(job_id, progress={"phase": "greedy", "n_subset": len(subset)})
        S_g, edges_g = greedy(subset, G, budget, 0.0, areas, s0, macro, v, pop, q=q, lam=lam)

        _set_job(job_id, progress={"phase": "cbc", "n_subset": len(subset)})
        S_x, edges_x, objective = exact_check(subset, G, budget, gamma, areas, s0, macro, v, pop, lam=lam, q=q)

        obj_greedy = _linear_objective(edges_g, G, macro)
        obj_exact = objective if objective is not None else _linear_objective(edges_x, G, macro)
        gap = (obj_exact - obj_greedy) / obj_exact if obj_exact else 0.0

        _set_job(
            job_id,
            status="done",
            result={
                "n_subset": len(subset),
                "n_pool": len(pool),
                "objective": "sum of macro(z) * micro(e) over funded edges",
                "greedy": {
                    "objective_value": obj_greedy,
                    "n_corridors": len(S_g),
                    "cost": sum(G.edges[e].get("c_e", 0.0) for e in edges_g),
                    "edge_ids": [f"{u}_{v}_{k}" for (u, v, k) in edges_g],
                },
                "exact": {
                    "objective_value": obj_exact,
                    "n_corridors": len(S_x),
                    "cost": sum(G.edges[e].get("c_e", 0.0) for e in edges_x),
                    "edge_ids": [f"{u}_{v}_{k}" for (u, v, k) in edges_x],
                },
                "gap": gap,
            },
        )
    except Exception as exc:  # noqa: BLE001
        _set_job(job_id, status="error", error=str(exc))


def _start_job(target, args):
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "progress": {}, "result": None, "started": time.time()}
    threading.Thread(target=target, args=(job_id, *args), daemon=True).start()
    return job_id


@app.route("/api/sweep", methods=["POST"])
def sweep():
    body = request.get_json(force=True) or {}
    job_id = _start_job(
        _run_sweep_job,
        (
            float(body.get("budget", 0.0)),
            float(body.get("lambda", STATE["config"]["welfare"]["lambda_park_term"])),
            bool(body.get("include_squares", True)),
            bool(body.get("include_buildings", True)),
        ),
    )
    return jsonify({"job_id": job_id}), 202


@app.route("/api/exact", methods=["POST"])
def exact():
    body = request.get_json(force=True) or {}
    cap = STATE["config"]["pipeline"]["exact_check_max_pool"]
    n_top = max(10, min(int(body.get("n_top", cap)), cap))
    job_id = _start_job(
        _run_exact_job,
        (
            float(body.get("budget", 0.0)),
            float(body.get("lambda", STATE["config"]["welfare"]["lambda_park_term"])),
            n_top,
            bool(body.get("include_squares", True)),
            bool(body.get("include_buildings", True)),
        ),
    )
    return jsonify({"job_id": job_id}), 202


@app.route("/api/solve/status/<job_id>")
def solve_status(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"status": "not_found"}), 404
    return jsonify({k: v for k, v in job.items() if k != "started"})


if __name__ == "__main__":
    log("init_state: starting...")
    init_state()
    log("init_state: done -- serving on http://127.0.0.1:5050")
    # use_reloader=False: the reloader spawns a child worker process that
    # outlives a plain kill of the parent PID, leaving orphaned copies of
    # this (memory-heavy) process running -- not worth it for a local demo.
    # threaded=True: solves run in a background thread (see JOBS above) while
    # the client polls for status, so the server must handle both at once.
    app.run(debug=True, port=5050, use_reloader=False, threaded=True)
