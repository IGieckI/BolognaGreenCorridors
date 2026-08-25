"""
Baseline plans
"""
import random
from bgc.selection import cost_of


def do_nothing():
    """
    The empty plan (no edges improved)
    """
    return set()


def random_baseline(pool, G, B, seed=0):
    """
    Random corridors from C, added in random order until the budget is exhausted.
    """
    rng = random.Random(seed)
    order = list(pool)
    rng.shuffle(order)

    edge_union = set()
    selected = []
    for corridor in order:
        new_edges = edge_union | set(corridor.edges)
        if cost_of(new_edges, G) <= B:
            edge_union = new_edges
            selected.append(corridor)
    return selected, edge_union


def hottest_edges_baseline(G, B, candidate_key="m_e", heat_key="h_e", cost_key="c_e"):
    """
    Spend the whole budget on the hottest candidate edges (not assembled from corridors, so it is not connected in general)
    """
    candidates = [
        (u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if d.get(candidate_key) == 1 and d.get(heat_key) is not None
    ]
    candidates.sort(key=lambda e: G.edges[e].get(heat_key, 0.0), reverse=True)

    edge_union = set()
    spent = 0.0
    for e in candidates:
        c = G.edges[e].get(cost_key, 0.0)
        if spent + c <= B:
            edge_union.add(e)
            spent += c
    return edge_union
