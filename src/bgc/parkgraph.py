"""
Phase 2, building the park graph
"""
import networkx as nx


def build_park_graph(green_areas, pool):
    """
    Build the park graph H = (P, C), where parks are nodes and candidate corridors are edges
    """
    H = nx.MultiGraph()
    H.add_nodes_from(green_areas["park_id"])
    
    # Because several corridors can join the same two parks, each edge carries its Corridors for later lookup
    for i, corridor in enumerate(pool):
        H.add_edge(corridor.p, corridor.q, key=i, corridor=corridor)
    return H


def report(H):
    """
    Connected components and edge count, reported for the park graph H
    """
    return {
        "n_parks": H.number_of_nodes(),
        "n_corridors": H.number_of_edges(),
        "n_components": nx.number_connected_components(H),
    }
