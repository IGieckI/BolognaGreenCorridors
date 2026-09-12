"""
Per-statistical-area quantities
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import yaml


def _load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_statistical_areas(config_path="config.yaml"):
    """
    Loads the 90 statistical-area polygons, indexed by codice_area_statistica
    """
    config = _load_config(config_path)
    return gpd.read_file(config["paths"]["aree_statistiche"])


def compute_population(config_path="config.yaml"):
    """
    Computes the population per statistical area, keyed by codice_area_statistica.
    """
    config = _load_config(config_path)
    df = pd.read_csv(config["paths"]["popolazione"])
    return dict(zip(df["Codice Area Statistica"], df["Residenti"]))


def compute_macro(config_path="config.yaml"):
    """
    Compute macro(z) = density_param * density_factor + green_param * green_factor,
    mirroring TALEA's macro_factor
    """
    config = _load_config(config_path)
    weights = config["macro"]

    areas = load_statistical_areas(config_path)
    pop = compute_population(config_path)

    # Density factor (residents per km^2, divided by the city maximum below then normalized)
    areas_m = areas.to_crs(config["metric_crs"])
    area_km2 = areas_m.geometry.area / 1e6
    density = {
        code: pop.get(code, 0) / km2
        for code, km2 in zip(areas["codice_area_statistica"], area_km2)
        if km2 > 0
    }
    max_density = max(density.values())

    # Green factor from TALEA
    grid = gpd.read_file(config["paths"]["talea_grid"]).to_crs(areas.crs)
    grid_centroids = gpd.GeoDataFrame(geometry=grid.geometry.centroid, index=grid.index, crs=grid.crs)
    grid_centroids["green_pc"] = grid["green_pc"]
    joined = gpd.sjoin(
        grid_centroids, areas[["codice_area_statistica", "geometry"]], how="inner", predicate="within"
    )
    green_pc_by_area = joined.groupby("codice_area_statistica")["green_pc"].mean().to_dict()

    # macro(z) peaks where an area is both crowded and short of green
    macro = {}
    for code in areas["codice_area_statistica"]:
        density_factor = density.get(code, 0.0) / max_density
        green_pc = green_pc_by_area.get(code, 0.0)
        green_factor = 1.0 - green_pc / 100.0
        macro[code] = weights["density_param"] * density_factor + weights["green_param"] * green_factor
    return macro


def compute_vulnerability(config_path="config.yaml"):
    """
    Compute the v_z as CRAF's fragility index, ranked into three levels
    """
    config = _load_config(config_path)
    welfare_cfg = config["welfare"]
    low, mid, high = welfare_cfg["vulnerability_levels"]
    fallback = welfare_cfg["vulnerability_missing_fallback"]
    fallback_level = {"low": low, "middle": mid, "high": high}[fallback]

    frag = gpd.read_file(config["paths"]["fragility_shapefile"])
    frag = frag.copy()
    frag["cod_area"] = frag["cod_area"].astype(int)

    # Rank fragility from lowest to highest and splitting in thirds
    ranked = frag["N_frag2"].rank(method="first")
    n = len(ranked)
    thirds = pd.cut(ranked, bins=[0, n / 3, 2 * n / 3, n], labels=[low, mid, high])
    v_by_code = dict(zip(frag["cod_area"], thirds.astype(float)))

    # Fill missing CRAF areas
    areas = load_statistical_areas(config_path)
    return {code: v_by_code.get(code, fallback_level) for code in areas["codice_area_statistica"]}


def compute_s0(config_path="config.yaml"):
    """
    Compute s0_z, the current service level from the 3-30-300 index normalized
    """
    config = _load_config(config_path)
    method = config["service_level"]["method"]

    df = pd.read_csv(config["paths"]["index_3_30_300"])
    if method == "mean_percentages":
        pct_cols = ["perc_buildings_near_3_trees", "perc_canopy_cover_30", "perc_buildings_within_300m_park"]
        s0 = df[pct_cols].mean(axis=1) / 100.0
    elif method == "conditions_met_over_3":
        s0 = df["num_conditions_met"] / 3.0
    else:
        raise ValueError(f"Unknown service_level.method: {method!r}")
    return dict(zip(df["stat_area_id"], s0))


def compute_park_quality(green_areas, config_path="config.yaml"):
    """
    Compute q_p, a weighted combination of raw area_Ha and NDVI
    """
    config = _load_config(config_path)
    weights = config["park_quality"]

    area = green_areas["area_Ha"].astype(float)
    ndvi = green_areas["NDVI"].astype(float)
    # Since Hectares and NDVI are on different scales I min-max normalize
    area_norm = (area - area.min()) / (area.max() - area.min())
    ndvi_norm = (ndvi - ndvi.min()) / (ndvi.max() - ndvi.min())

    q_p = weights["weight_area"] * area_norm + weights["weight_ndvi"] * ndvi_norm
    # One park has no NDVI in the source. Leave it out rather than invent a value,
    # the same way edges with no TALEA grid data are left out
    return {p: score for p, score in zip(green_areas["park_id"], q_p) if score == score}
