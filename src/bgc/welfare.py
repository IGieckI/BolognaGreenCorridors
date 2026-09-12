"""
The welfare function, built up in steps: b_z -> y_z -> U_alpha -> W_alpha
"""


def compute_b_z(G, x, pop, z_key="z_e", micro_key="micro_e"):
    """
    Benefit per resident of area z: (1/pop_z) * sum of micro(e) over the edges
    of z that x funds (x maps an edge key (u, v, k) to 0/1)
    """
    totals = {}
    for e, funded in x.items():
        if not funded:
            continue
        z = G.edges[e].get(z_key)
        if z is None:
            continue
        totals[z] = totals.get(z, 0.0) + G.edges[e].get(micro_key, 0.0)
        
    # Areas with nobody living in them are dropped (benefit per resident is undefined there)
    return {z: total / pop[z] for z, total in totals.items() if pop.get(z, 0) > 0}


def y_z(s0_z, macro_z, b_z, v_z):
    """
    How well off area z ends up, relative to how much it needs
    """
    return (s0_z + macro_z * b_z) / v_z


def U_alpha(y, alpha):
    """
    What an area's level is worth, with diminishing returns (at alpha = 0 every
    unit counts the same wherever it lands, and the closer alpha gets to 1 the
    less an extra unit is worth to an area that already has plenty)
    """
    # Outside [0, 1) the shape breaks: at 1 every level is worth the same, and
    # past 1 more service is worth less, which is the opposite of the model
    if not (0 <= alpha < 1):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    return max(y, 0.0) ** (1 - alpha)


def W_alpha(alpha, areas, s0, macro, b, v, pop, q=None, u_p=None, lam=1.0):
    """
    The whole welfare function (every area's utility, weighted by who lives there, plus a bonus for each park a corridor reaches)
    """
    total = 0.0
    # An area counts for as many people as live in it, and the more vulnerable it is the more its utility weighs
    for z in areas:
        pop_z = pop.get(z, 0)
        if pop_z <= 0:
            continue
        v_z = v.get(z, 1.0)
        level = y_z(s0.get(z, 0.0), macro.get(z, 0.0), b.get(z, 0.0), v_z)
        total += pop_z * v_z * U_alpha(level, alpha)

    # u_p is 1 for a park at the end of a funded corridor, so only those parks
    # are worth summing: running over every park instead multiplies the unreached
    # ones by 0, which turns a single missing q_p into a NaN for the whole plan
    if q and u_p:
        total += lam * sum(q.get(p, 0.0) * reached for p, reached in u_p.items())

    return total
