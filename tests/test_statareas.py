from bgc.statareas import compute_vulnerability, load_statistical_areas


def test_compute_vulnerability_missing_count_and_levels():
    areas = load_statistical_areas()
    v = compute_vulnerability()
    assert len(v) == len(areas)
    levels = {0.8, 1.0, 1.25}
    assert set(v.values()) <= levels

    # 59/90 areas have real CRAF data; the other 31 fall back to the middle level.
    n_middle = sum(1 for val in v.values() if val == 1.0)
    assert n_middle >= 31
