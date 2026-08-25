"""
Each park is reduced to a few nearby graph nodes, called its terminals, 
this module loads the parks (P) and finds their terminals (T)
"""
import geopandas as gpd
import osmnx as ox
import pandas as pd
import yaml


def _load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_green_areas(config_path="config.yaml"):
    """
    Reads CRAF's csi.shp and merges its patch rows into the actual parks they describe.
    """
    config = _load_config(config_path)
    csi = gpd.read_file(config["paths"]["csi_shapefile"])
    grouped = csi.dissolve(by=["nome", "ubicazione"], aggfunc={"area_Ha": "sum", "NDVI": "mean"})
    grouped = grouped.reset_index()
    grouped["park_id"] = range(len(grouped))
    return grouped


def build_terminals(green_areas, G, config_path="config.yaml"):
    """
    Builds each park's terminals (graph nodes closest to its boundary)
    """
    config = _load_config(config_path)
    simplify_tol_m = config.get("terminals", {}).get("boundary_simplify_m", 15)

    edges = ox.graph_to_gdfs(G, nodes=False)
    graph_crs = edges.crs
    ga = green_areas.to_crs(graph_crs)

    xs, ys, park_ids = [], [], []
    for park_id, geom in zip(ga["park_id"], ga.geometry):
        boundary = geom.convex_hull.simplify(simplify_tol_m).exterior
        for x, y in boundary.coords:
            xs.append(x)
            ys.append(y)
            park_ids.append(park_id)

    nearest = ox.distance.nearest_nodes(G, xs, ys)
    df = pd.DataFrame({"node": nearest, "park_id": park_ids}).drop_duplicates(subset="node")

    T = set(df["node"])
    area_of_terminal = dict(zip(df["node"], df["park_id"]))
    return T, area_of_terminal
