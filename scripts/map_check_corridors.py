"""
Commit 13's mandated manual checkpoint: plot a handful of real generated
corridors on the actual street network and save a PNG for visual
sanity-checking, before trusting anything built on top of Phase 1.

Usage: python scripts/map_check_corridors.py
"""
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this script only saves a PNG, no display/Tk needed
import matplotlib.pyplot as plt
import osmnx as ox

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bgc.corridors import build_corridor, park_distances
from bgc.graph import apply_improvements, assign_edge_ids, assign_statistical_areas, compute_costs, flag_candidates, join_heat_vegetation, load_bologna_graph
from bgc.terminals import build_terminals, load_green_areas


def main():
    G = load_bologna_graph()
    G = join_heat_vegetation(G)
    G = flag_candidates(G)
    G = assign_statistical_areas(G)
    G = compute_costs(G)
    G, gamma = apply_improvements(G)
    G = assign_edge_ids(G)

    green_areas = load_green_areas()
    T, area_of_terminal = build_terminals(green_areas, G)
    terminals_by_park = {}
    for t, pid in area_of_terminal.items():
        terminals_by_park.setdefault(pid, set()).add(t)

    rng = random.Random(7)
    parks = list(terminals_by_park.keys())
    pairs = set()
    while len(pairs) < 10:
        p, q = rng.sample(parks, 2)
        pairs.add((min(p, q), max(p, q)))

    theta = 3
    dist = park_distances(G, terminals_by_park, theta)

    routes = []
    labels = []
    for p, q in pairs:
        if p not in dist or q not in dist:
            continue
        corridor = build_corridor(G, dist, terminals_by_park, p, q, theta)
        if corridor is None or not corridor.edges:
            continue
        node_path = [corridor.edges[0][0]] + [e[1] for e in corridor.edges]
        routes.append(node_path)
        p_name = green_areas.loc[green_areas["park_id"] == p, "nome"].iloc[0]
        q_name = green_areas.loc[green_areas["park_id"] == q, "nome"].iloc[0]
        labels.append(f"{p_name} <-> {q_name} (cost={corridor.cost:.0f}, {len(corridor.edges)} edges)")

    print(f"Generated {len(routes)} corridors:")
    for label in labels:
        print(" -", label)

    fig, ax = ox.plot_graph_routes(
        G,
        routes,
        route_colors=plt.cm.tab10.colors[: len(routes)],
        route_linewidth=3,
        node_size=0,
        bgcolor="white",
        edge_color="#cccccc",
        edge_linewidth=0.4,
        show=False,
        close=False,
    )
    ax.set_title(f"10 sample Phase-1 corridors (theta={theta})", fontsize=10)
    out_path = Path(__file__).resolve().parents[1] / "data" / "outputs" / "map_check_corridors.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
