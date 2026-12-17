import networkx as nx

from bgc.corridors import generate_pool


def _line_graph(n):
    """A simple path 0-1-2-...-(n-1), each edge cost=1, micro=1, eid=(u,v,k)."""
    G = nx.MultiGraph()
    for i in range(n - 1):
        G.add_edge(i, i + 1, key=0, c_e=1.0, micro_e=1.0, eid=(i, i + 1, 0))
    return G


def test_generate_pool_connects_distinct_parks(tmp_path, monkeypatch):
    G = _line_graph(11)  # nodes 0..10
    terminals_by_park = {"P0": {0}, "P1": {5}, "P2": {10}}

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "generation:\n  theta_grid: [0, 1]\n  rho_penalty: 3\n  penalty_rounds: 2\n"
    )

    pool = generate_pool(G, terminals_by_park, config_path=str(config_path))

    assert len(pool) > 0
    for corridor in pool:
        assert corridor.p != corridor.q
        assert corridor.edges, "corridor must have at least one edge"

        # edges form a contiguous path
        nodes_in_order = [corridor.edges[0][0]] + [e[1] for e in corridor.edges]
        for (u, v, _k), (u2, v2, _k2) in zip(corridor.edges, corridor.edges[1:]):
            assert v == u2
        assert len(nodes_in_order) == len(corridor.edges) + 1
