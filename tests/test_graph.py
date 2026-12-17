def test_apply_improvements_is_idempotent_across_gammas(tmp_path):
    """
    Re-applying the rule at a higher gamma must restore the cost of edges that
    are no longer free. The rule zeroes c_e in place, so a naive implementation
    leaves the free sets unioned: an edge free at the low gamma keeps c_e = 0
    while micro_e is recomputed positive, i.e. costless benefit -- which is what
    corrupted the gamma sensitivity check in scripts/run_pipeline.py.
    """
    import networkx as nx
    import yaml

    from bgc.graph import apply_improvements

    config = yaml.safe_load(open("config.yaml"))

    def config_at(percentile):
        cfg = dict(config)
        cfg["free_edge"] = dict(config["free_edge"], gamma_percentile=percentile)
        path = tmp_path / f"gamma_{percentile}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return str(path)

    # Three edges, so the 10th and 90th percentiles of g_e straddle the middle
    # one: it is free at the low gamma (0.26) and not at the high one (0.82).
    # bare is free at neither, lush at both.
    G = nx.MultiDiGraph()
    G.add_edge(0, 1, key=0, g_e=0.2, h_e=0.5, length=100.0, c_e=100.0, m_e=1, highway="footway")
    G.add_edge(1, 2, key=0, g_e=0.5, h_e=0.5, length=100.0, c_e=100.0, m_e=1, highway="footway")
    G.add_edge(2, 3, key=0, g_e=0.9, h_e=0.5, length=100.0, c_e=100.0, m_e=1, highway="footway")
    bare, middle, lush = (0, 1, 0), (1, 2, 0), (2, 3, 0)

    _, gamma_low = apply_improvements(G, config_path=config_at(10))
    assert G.edges[middle]["c_e"] == 0.0, "the middle edge should be free at the low gamma"
    assert G.edges[lush]["c_e"] == 0.0
    assert G.edges[bare]["c_e"] == 100.0

    _, gamma_high = apply_improvements(G, config_path=config_at(90))
    assert gamma_high > gamma_low
    # The middle edge is no longer free: its cost must come back, and it must not
    # be left costless while earning benefit.
    assert G.edges[middle]["c_e"] == 100.0
    assert G.edges[middle]["micro_e"] > 0.0
    # The other two are unchanged in their status.
    assert G.edges[lush]["c_e"] == 0.0
    assert G.edges[lush]["micro_e"] == 0.0
    assert G.edges[bare]["c_e"] == 100.0
