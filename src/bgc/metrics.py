"""
Metrics that describe a finished plan and compare two of them
"""
from collections import Counter, defaultdict
from bgc.welfare import compute_b_z


def total_benefit(G, x, pop):
    """
    Total benefit: Sum_z pop_z * b_z(x)
    Note: pop_z cancels the division inside b_z, so this is the plain sum of micro(e)
    """
    b = compute_b_z(G, x, pop)
    return sum(pop[z] * b_z for z, b_z in b.items())


def gini(values):
    """
    Calculate Gini coefficient, 0 = every area equal, towards 1 = one area takes it all.
    """
    values = sorted(v for v in values if v is not None)
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    
    weighted_sum = sum(i * v for i, v in enumerate(values, start=1))
    return (2 * weighted_sum) / (n * total) - (n + 1) / n


def min_max_ratio(values):
    """
    How many times better off the best-served area is than the worst
    """
    values = [v for v in values if v is not None]
    if not values:
        return None
    if min(values) == 0:
        return None
    return max(values) / min(values)


def price_of_fairness(tb_0, tb_alpha):
    """
    The share of total benefit given up by solving at alpha > 0 instead of pure efficiency
    """
    if tb_0 == 0:
        return 0.0
    return (tb_0 - tb_alpha) / tb_0


def where_the_loss_falls(b_alpha_0, b_alpha):
    """
    Per-area change in b_z from the alpha = 0 plan to an alpha > 0 one,
    price_of_fairness says how much was given up, this says who paid.
    Positive = better off under the fairer plan
    """
    # Union, because either plan can reach an area the other never touches
    areas = set(b_alpha_0) | set(b_alpha)
    return {z: b_alpha.get(z, 0.0) - b_alpha_0.get(z, 0.0) for z in areas}


def solution_shape(G, selected_corridors):
    """
    The plan's shape: how many corridors, how many metres of street, and how
    much of the money went on segments serving more than one corridor.
    """
    edge_union = {e for c in selected_corridors for e in c.edges}
    total_length = sum(G.edges[e].get("length", 0.0) for e in edge_union)

    # A shared segment is paid for once, so a high share here means corridors
    # are reusing spines instead of running side by side.
    counts = Counter(e for c in selected_corridors for e in c.edges)
    shared_edges = {e for e, n in counts.items() if n > 1}
    shared_cost = sum(G.edges[e].get("c_e", 0.0) for e in shared_edges)
    total_cost = sum(G.edges[e].get("c_e", 0.0) for e in edge_union)

    return {
        "n_corridors": len(selected_corridors),
        "total_length_m": total_length,
        "shared_edge_cost_share": (shared_cost / total_cost) if total_cost > 0 else 0.0,
    }


def free_edge_ethics_check(edge_union, G, gamma, z_key="z_e", g_key="g_e"):
    """
    Per area, the share of the plan's edges there that were already green
    (g_e >= gamma) and so cost nothing. Counts edges, not cost or length.
    """
    # Free edges are free where greenery already is, which pulls a plan towards
    # the areas needing it least: a high share in well-served areas means the
    # free-edge rule is quietly regressive.
    totals = defaultdict(lambda: [0, 0])  # z -> [n_free, n_total]
    for e in edge_union:
        d = G.edges[e]
        z, g_e = d.get(z_key), d.get(g_key)
        totals[z][1] += 1
        if g_e is not None and g_e >= gamma:
            totals[z][0] += 1
    return {z: (n_free / n_total if n_total else 0.0) for z, (n_free, n_total) in totals.items()}
