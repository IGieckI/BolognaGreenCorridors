"""
Phase 3 with budgeted greedy corridor selection, and the exact MIP check
"""
import pulp
from bgc.welfare import W_alpha, compute_b_z


def cost_of(edge_union, G):
    """
    The total cost of a set of edges, as reported by the graph G
    """
    return sum(G.edges[e].get("c_e", 0.0) for e in edge_union)


def welfare_of(edge_union, G, alpha, areas, s0, macro, v, pop, reached_parks=(), q=None, lam=1.0):
    """
    The welfare of a set of edges, as reported by the graph G
    """
    x = {e: 1 for e in edge_union}
    b = compute_b_z(G, x, pop)
    u_p = {p: 1 for p in reached_parks}
    return W_alpha(alpha, areas, s0, macro, b, v, pop, q, u_p, lam)


def budget_range(pool, G):
    """
    Calculate the useful range of B (the cheapest single link, up to the total cost of every candidate)
    """
    if not pool:
        return 0.0, 0.0
    low = min(c.cost for c in pool)
    all_edges = {e for c in pool for e in c.edges}
    high = cost_of(all_edges, G)
    return low, high


def greedy(pool, G, B, alpha, areas, s0, macro, v, pop, q=None, lam=1.0, progress_cb=None):
    """
    Budgeted greedy selection, at each round, fund the corridor with the best marginal welfare per marginal cost, until
    the budget finish
    """
    S = []
    edge_union = set()
    reached = set()
    remaining = list(pool)

    current_cost = 0.0
    b = {}
    w_before = W_alpha(alpha, areas, s0, macro, b, v, pop, q, {}, lam)
    round_index = 0

    while remaining:
        # Every candidate is re-scored every round as sharing edges 
        # with the funded set changes a corridor's marginal cost
        best, best_ratio = None, float("-inf")

        for corridor in remaining:
            # Price only what this corridor would add
            new_only = [e for e in corridor.edges if e not in edge_union]
            delta_cost = sum(G.edges[e].get("c_e", 0.0) for e in new_only)
            if current_cost + delta_cost > B:
                continue

            incremental_micro = {}
            for e in new_only:
                z = G.edges[e].get("z_e")
                if z is not None:
                    incremental_micro[z] = incremental_micro.get(z, 0.0) + G.edges[e].get("micro_e", 0.0)

            new_b = dict(b)
            for z, inc in incremental_micro.items():
                if pop.get(z, 0) > 0:
                    new_b[z] = new_b.get(z, 0.0) + inc / pop[z]

            new_reached = reached | {corridor.p, corridor.q}
            w_after = W_alpha(alpha, areas, s0, macro, new_b, v, pop, q, {p: 1 for p in new_reached}, lam)
            delta_w = w_after - w_before

            # Taking a corridor whose edges are all free or already paid for
            # if it helps at all, never otherwise.
            if delta_cost <= 0:
                ratio = float("inf") if delta_w > 0 else float("-inf")
            else:
                ratio = delta_w / delta_cost

            if ratio > best_ratio:
                best_ratio = ratio
                best = {
                    "corridor": corridor,
                    "new_edges": new_only,
                    "delta_cost": delta_cost,
                    "b": new_b,
                    "reached": new_reached,
                    "welfare": w_after,
                }

        if best is None:
            break

        S.append(best["corridor"])
        edge_union.update(best["new_edges"])
        reached = best["reached"]
        current_cost += best["delta_cost"]
        b = best["b"]
        w_before = best["welfare"]
        remaining.remove(best["corridor"])
        round_index += 1

        # A large pool can run for minutes, so the caller gets an update
        if progress_cb is not None:
            progress_cb(round_index, len(S), current_cost, B)

    return S, edge_union


def exact_check(pool, G, B, gamma, areas, s0, macro, v, pop, lam=1.0, q=None):
    """
    Same problem as greedy but solved exactly through PuLP + CBC
    """
    edges = sorted({e for c in pool for e in c.edges})
    if not edges:
        return [], set(), 0.0

    macro_by_edge = {e: macro.get(G.edges[e].get("z_e"), 0.0) for e in edges}
    micro_by_edge = {e: G.edges[e].get("micro_e", 0.0) for e in edges}
    cost_by_edge = {e: G.edges[e].get("c_e", 0.0) for e in edges}

    prob = pulp.LpProblem("corridor_selection", pulp.LpMaximize)
    z = {i: pulp.LpVariable(f"z_{i}", cat="Binary") for i in range(len(pool))}
    x = {e: pulp.LpVariable(f"x_{e}", cat="Binary") for e in edges}

    # Maximise the benefit of the funded edges.
    prob += pulp.lpSum(macro_by_edge[e] * micro_by_edge[e] * x[e] for e in edges)

    # Funding a corridor turns on every edge of it that still needs work
    for i, corridor in enumerate(pool):
        for e in corridor.edges:
            g_e = G.edges[e].get("g_e")
            needs_work = g_e is None or g_e < gamma
            if needs_work:
                prob += x[e] >= z[i], f"c1_{i}_{e}"

    # No edge may be funded unless some funded corridor uses it, so the
    # solver cannot buy scattered edges that form no corridor.
    for e in edges:
        covering = [z[i] for i, c in enumerate(pool) if e in c.edges]
        prob += x[e] <= pulp.lpSum(covering), f"c2_{e}"

    prob += pulp.lpSum(cost_by_edge[e] * x[e] for e in edges) <= B

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    selected = [pool[i] for i in z if pulp.value(z[i]) > 0.5]
    edge_union = {e for e in edges if pulp.value(x[e]) > 0.5}
    objective_value = pulp.value(prob.objective)
    return selected, edge_union, objective_value
