"""
Utility functions for working with the Bologna walking network graph.
"""
from pathlib import Path
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import yaml


def _load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def _first(tag):
    """OSM tag values are sometimes a list"""
    return tag[0] if isinstance(tag, list) else tag


def _crosses_any(edges, polygons):
    """
    Checks if each edge intersects any of these polygons
    This returns for each edge one row per polygon it hits (empty row when nothing hit)
    """
    hits = gpd.sjoin(edges[["geometry"]], polygons[["geometry"]], how="left", predicate="intersects")
    crossed = hits.groupby(level=[0, 1, 2])["index_right"].apply(lambda s: s.notna().any())
    return crossed.reindex(edges.index, fill_value=False)


def load_bologna_graph(config_path="config.yaml"):
    """
    Load the Bologna walking network, downloading and caching it
    """
    config = _load_config(config_path)
    paths = config["paths"]
    cache_path = Path(paths["graph_cache"])

    if cache_path.exists():
        G = ox.load_graphml(cache_path)
    else:
        G = ox.graph_from_place(paths["osm_place"], network_type=paths["osm_network_type"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(G, cache_path)

    return ox.convert.to_undirected(G)


def load_buildings(config_path="config.yaml"):
    """
    Load OSM building footprints for Bologna, downloading and caching them.
    """
    config = _load_config(config_path)
    paths = config["paths"]
    cache_path = Path(paths["buildings_cache"])

    if cache_path.exists():
        return gpd.read_file(cache_path)

    buildings = ox.features_from_place(paths["osm_place"], tags={"building": True})
    buildings = buildings[buildings.geometry.type.isin(["Polygon", "MultiPolygon"])]
    buildings = buildings[["geometry"]].reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    buildings.to_file(cache_path, driver="GeoJSON")
    return buildings


def join_heat_vegetation(G, grid_path=None, config_path="config.yaml"):
    """
    Join TALEA UHEI/NDVI grid values onto edges as h_e / g_e through spatial join + average join.
    """
    if grid_path is None:
        grid_path = _load_config(config_path)["paths"]["talea_grid"]

    edges = ox.graph_to_gdfs(G, nodes=False)
    grid = gpd.read_file(grid_path).to_crs(edges.crs)

    joined = gpd.sjoin(
        edges[["geometry"]],
        grid[["weighted_uhei", "weighted_ndvi", "geometry"]],
        how="left",
        predicate="intersects",
    )
    means = joined.groupby(level=[0, 1, 2])[["weighted_uhei", "weighted_ndvi"]].mean()

    n_missing = int(means["weighted_ndvi"].isna().sum())
    if n_missing:
        print(
            f"join_heat_vegetation: {n_missing}/{len(means)} edges have no TALEA grid "
            "overlap; h_e/g_e left as NaN for these edges (not filled in)."
        )

    nx.set_edge_attributes(G, means["weighted_uhei"].to_dict(), "h_e")
    nx.set_edge_attributes(G, means["weighted_ndvi"].to_dict(), "g_e")
    return G


def flag_candidates(G, config_path="config.yaml"):
    """
    Set m_e = 1 on edges we are allowed to pay for, 0 otherwise.
    Excluding highways, edges crossing large squares, (TALEA aree-stradali, matching propose.tex's >7500 sq m rule), and edges
    crossing OSM building footprints.
    """
    config = _load_config(config_path)
    excl = config["exclusions"]
    paths = config["paths"]

    edges = ox.graph_to_gdfs(G, nodes=False)

    excluded_highway = set(excl["excluded_highway_tags"])
    highway_excluded = edges["highway"].apply(
        lambda h: any(t in excluded_highway for t in (h if isinstance(h, list) else [h]))
    )

    squares = gpd.read_file(paths["aree_stradali"]).to_crs(edges.crs)
    squares = squares[
        (squares["descrizion"] == excl["square_description"])
        & (squares["area_ogg"] > excl["square_area_threshold_m2"])
    ]
    buildings = load_buildings(config_path).to_crs(edges.crs)

    m_e = ~highway_excluded & ~_crosses_any(edges, squares) & ~_crosses_any(edges, buildings)
    nx.set_edge_attributes(G, m_e.astype(int).to_dict(), "m_e")
    return G


def assign_statistical_areas(G, config_path="config.yaml"):
    """
    Set z_e = codice_area_statistica on every edge, assigns an edge to whichever statistical area holds most of
    its length (since it's easier to compute i use the midpoint of the edge to assign it to a statistical area)
    """
    config = _load_config(config_path)
    areas = gpd.read_file(config["paths"]["aree_statistiche"])

    edges = ox.graph_to_gdfs(G, nodes=False)
    areas = areas.to_crs(edges.crs)

    midpoints = gpd.GeoDataFrame(
        geometry=edges.geometry.interpolate(0.5, normalized=True), index=edges.index, crs=edges.crs
    )

    joined = gpd.sjoin(midpoints, areas[["codice_area_statistica", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]

    missing = joined["codice_area_statistica"].isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(midpoints[missing], areas[["codice_area_statistica", "geometry"]])
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        joined.loc[missing, "codice_area_statistica"] = nearest["codice_area_statistica"]

    nx.set_edge_attributes(G, joined["codice_area_statistica"].to_dict(), "z_e")
    return G


def compute_costs(G, config_path="config.yaml"):
    """
    Set c_e = unit_cost(tau_e) * length_e on every edge.
    """
    unit_costs = _load_config(config_path)["unit_costs"]
    costs = {
        (u, v, k): unit_costs.get(_first(d.get("highway")), unit_costs["default"]) * d.get("length", 0.0)
        for u, v, k, d in G.edges(keys=True, data=True)
    }
    nx.set_edge_attributes(G, costs, "c_e")
    return G


def assign_edge_ids(G):
    """
    Copy every edge's own (u, v, k) key into its data, as attribute "eid". Phase 1's penalty rounds (corridors.py) look up 
    per-edge state inside Dijkstra's weight callback, and networkx hands that callback only an edge's data, never its key,
    so the key has to travel inside the data
    """
    nx.set_edge_attributes(G, {(u, v, k): (u, v, k) for u, v, k in G.edges(keys=True)}, "eid")
    return G


def compute_gamma(G, config_path="config.yaml"):
    """
    Compute the gamma threshold as a percentile of g_e over candidate edges (percentile defined in config-driven)
    """
    percentile = _load_config(config_path)["free_edge"]["gamma_percentile"]
    values = [
        d["g_e"]
        for _, _, d in G.edges(data=True)
        if d.get("m_e") == 1 and d.get("g_e") is not None and not np.isnan(d["g_e"])
    ]
    return float(np.percentile(values, percentile))


def apply_improvements(G, config_path="config.yaml"):
    """
    Work out what every edge would look like if it were greened

    Greening raises vegetation and lowers heat by the per-type deltas (defined in config)
    An edge already green enough (g_e >= gamma) is free and gains nothing: c_e = 0, micro(e) = 0

    micro(e): the cooling actually achieved, times the length of street it is achieved on

    Edges no TALEA grid cell covers (h_e/g_e = NaN) get micro(e) = 0 and no g'_e/h'_e
    """
    config = _load_config(config_path)
    imp = config["improvement"]
    gamma = compute_gamma(G, config_path)

    delta_g_by_type = imp["delta_g_by_type"]
    delta_h_by_type = imp["delta_h_by_type"]

    g_prime, h_prime, micro = {}, {}, {}
    for u, v, k, d in G.edges(keys=True, data=True):
        key = (u, v, k)
        g_e, h_e, length = d.get("g_e"), d.get("h_e"), d.get("length", 0.0)
        has_grid_data = g_e is not None and h_e is not None and not (np.isnan(g_e) or np.isnan(h_e))

        # The free-edge rule zeroes c_e in place, so the untouched cost is kept
        # aside the first time through and the cost is rebuilt from it on every
        # call. Without this, applying the rule again at a different gamma leaves
        # an edge that is no longer free sitting at zero -- costless and, because
        # micro(e) is recomputed, benefit-bearing.
        if "c_e_base" not in d:
            d["c_e_base"] = d.get("c_e", 0.0)
        d["c_e"] = d["c_e_base"]

        if not has_grid_data:
            micro[key] = 0.0
            continue

        if g_e >= gamma:
            g_prime[key] = g_e
            h_prime[key] = h_e
            micro[key] = 0.0
            d["c_e"] = 0.0
            continue

        dg = delta_g_by_type.get(_first(d.get("highway")), delta_g_by_type["default"])
        dh = delta_h_by_type.get(_first(d.get("highway")), delta_h_by_type["default"])
        g_p = min(1.0, g_e + dg)
        h_p = max(0.0, h_e - dh)
        g_prime[key] = g_p
        h_prime[key] = h_p
        micro[key] = (h_e - h_p) * length

    nx.set_edge_attributes(G, g_prime, "g_e_prime")
    nx.set_edge_attributes(G, h_prime, "h_e_prime")
    nx.set_edge_attributes(G, micro, "micro_e")
    return G, gamma
