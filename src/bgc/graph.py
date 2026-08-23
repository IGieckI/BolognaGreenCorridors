"""
Utility functions for working with the Bologna walking network graph.
"""
from pathlib import Path
import osmnx as ox
import yaml

def load_bologna_graph(config_path="config.yaml"):
    """
    Load the Bologna walking network, downloading and caching it.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    paths = config["paths"]
    cache_path = Path(paths["graph_cache"])

    if cache_path.exists():
        return ox.load_graphml(cache_path)

    G = ox.graph_from_place(paths["osm_place"], network_type=paths["osm_network_type"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, cache_path)
    return G
