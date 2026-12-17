import networkx as nx
import pytest

from bgc.welfare import W_alpha, compute_b_z, y_z


def test_compute_b_z_hand_worked_example():
    """A tiny hand-built graph where b_z can be checked by hand."""
    G = nx.MultiGraph()
    G.add_edge("a", "b", key=0, z_e=1, micro_e=10.0)
    G.add_edge("b", "c", key=0, z_e=1, micro_e=6.0)
    G.add_edge("c", "d", key=0, z_e=2, micro_e=100.0)  # not funded
    pop = {1: 100, 2: 50}

    x = {("a", "b", 0): 1, ("b", "c", 0): 1, ("c", "d", 0): 0}
    b = compute_b_z(G, x, pop)

    assert b[1] == pytest.approx((10.0 + 6.0) / 100)
    assert 2 not in b  # nothing funded in area 2 -> no contribution


def test_W_alpha_two_area_worked_example():
    """
    Worked example. Two areas, pop
    1000 each, v_z=1, macro=1. X well served (s0=8), Y poorly served (s0=2).
    Plan "help X" gives b_X=1.5; plan "help Y" gives b_Y=1.0. The winner
    should flip from X to Y between alpha=0.25 and alpha=0.5.
    """
    areas = ["X", "Y"]
    s0 = {"X": 8, "Y": 2}
    macro = {"X": 1, "Y": 1}
    v = {"X": 1, "Y": 1}
    pop = {"X": 1, "Y": 1}  # table values are pop-independent; use 1 to match table directly

    help_x = {"X": 1.5, "Y": 0.0}
    help_y = {"X": 0.0, "Y": 1.0}

    expected = {
        0: (11.50, 11.00),
        0.25: (7.09, 7.04),
        0.5: (4.50, 4.56),
        0.9: (2.32, 2.35),
    }

    winners = {}
    for alpha, (exp_x, exp_y) in expected.items():
        w_x = W_alpha(alpha, areas, s0, macro, help_x, v, pop)
        w_y = W_alpha(alpha, areas, s0, macro, help_y, v, pop)
        assert w_x == pytest.approx(exp_x, abs=0.01)
        assert w_y == pytest.approx(exp_y, abs=0.01)
        winners[alpha] = "X" if w_x > w_y else "Y"

    assert winners[0] == "X"
    assert winners[0.25] == "X"
    assert winners[0.5] == "Y"
    assert winners[0.9] == "Y"
