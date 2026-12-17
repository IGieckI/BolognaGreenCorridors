import networkx as nx
import pytest

from bgc.corridors import Corridor
from bgc.selection import exact_check, greedy


def _mna_toy():
    """
    Reconstructs the M-N/N-A/M-A worked example of the model.
    At alpha=0, W_alpha is linear (see welfare.py), so
    a corridor's welfare contribution is additive over its not-yet-paid edges:
    macro_z * micro_e per edge, with macro_z=1 for a single dummy area "Z".

    Engineered so shared edges carry cost but zero micro (a paid-for connector
    with no separate ecological benefit) -- this reproduces every number in
    the notes exactly: M-N (cost 60, welfare 90, ratio 1.50), N-A (55, 70,
    1.27), M-A (70, 75, 1.07); after M-N is funded, N-A's marginal cost drops
    to 40 (ratio 1.75) and M-A's drops to 60 (no longer fits in budget 100-60=40).
    """
    G = nx.MultiGraph()
    G.add_edge("m1", "m2", key=0, c_e=15.0, micro_e=0.0, z_e="Z", g_e=0.0)  # shared M-N / N-A
    G.add_edge("m3", "m4", key=0, c_e=10.0, micro_e=0.0, z_e="Z", g_e=0.0)  # shared M-N / M-A
    G.add_edge("m5", "m6", key=0, c_e=35.0, micro_e=90.0, z_e="Z", g_e=0.0)  # M-N exclusive
    G.add_edge("n1", "n2", key=0, c_e=40.0, micro_e=70.0, z_e="Z", g_e=0.0)  # N-A exclusive
    G.add_edge("a1", "a2", key=0, c_e=60.0, micro_e=75.0, z_e="Z", g_e=0.0)  # M-A exclusive

    pool = [
        Corridor(p="M", q="N", edges=[("m1", "m2", 0), ("m3", "m4", 0), ("m5", "m6", 0)], cost=60.0, theta=0),
        Corridor(p="N", q="A", edges=[("m1", "m2", 0), ("n1", "n2", 0)], cost=55.0, theta=0),
        Corridor(p="M", q="A", edges=[("m3", "m4", 0), ("a1", "a2", 0)], cost=70.0, theta=0),
    ]
    common = dict(areas=["Z"], s0={"Z": 0.0}, macro={"Z": 1.0}, v={"Z": 1.0}, pop={"Z": 1.0})
    return G, pool, common


def test_greedy_recomputes_ratios_every_round():
    G, pool, common = _mna_toy()
    S, edge_union = greedy(pool, G, B=100.0, alpha=0.0, **common)

    assert [c.p + "-" + c.q for c in S] == ["M-N", "N-A"]
    assert sum(G.edges[e]["c_e"] for e in edge_union) == pytest.approx(100.0)


def test_exact_check_reports_gap_when_greedy_is_suboptimal():
    """
    Classic 0/1-knapsack greedy failure, adapted to independent (non-sharing)
    corridors: A (cost 10, welfare 60, ratio 6), B (cost 20, welfare 100,
    ratio 5), C (cost 30, welfare 120, ratio 4). Budget 50. Greedy takes A
    then B (cost 30, welfare 160) -- C no longer fits. The optimal combination
    is B+C (cost 50, welfare 220), which greedy never considers because A's
    higher ratio gets it picked first.
    """
    G = nx.MultiGraph()
    G.add_edge("a1", "a2", key=0, c_e=10.0, micro_e=60.0, z_e="Z", g_e=0.0)
    G.add_edge("b1", "b2", key=0, c_e=20.0, micro_e=100.0, z_e="Z", g_e=0.0)
    G.add_edge("c1", "c2", key=0, c_e=30.0, micro_e=120.0, z_e="Z", g_e=0.0)
    pool = [
        Corridor(p="A1", q="A2", edges=[("a1", "a2", 0)], cost=10.0, theta=0),
        Corridor(p="B1", q="B2", edges=[("b1", "b2", 0)], cost=20.0, theta=0),
        Corridor(p="C1", q="C2", edges=[("c1", "c2", 0)], cost=30.0, theta=0),
    ]
    common = dict(areas=["Z"], s0={"Z": 0.0}, macro={"Z": 1.0}, v={"Z": 1.0}, pop={"Z": 1.0})

    S_greedy, edge_union_greedy = greedy(pool, G, B=50.0, alpha=0.0, **common)
    greedy_welfare = sum(G.edges[e]["micro_e"] for e in edge_union_greedy)

    S_exact, edge_union_exact, obj = exact_check(pool, G, B=50.0, gamma=1.0, **common)

    assert greedy_welfare == pytest.approx(160.0)  # A + B
    assert obj == pytest.approx(220.0)  # B + C, the true optimum
    assert obj > greedy_welfare
