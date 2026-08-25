"""
Phase 1, candidate corridor generation via multi-source Dijkstra
"""
from dataclasses import dataclass
import networkx as nx
import yaml


def _load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


@dataclass
class Corridor:
    # park_id
    p: object
    # park_id
    q: object
    # de-duplicated [(u, v, k), ..]
    edges: list
    cost: float
    # the theta value used to generate this corridor
    theta: float


def _weight_fn(theta, penalty=None, cost_key="c_e", micro_key="micro_e"):
    """
    w_e(theta) = max(0, c_e - theta*micro(e)), times a per-edge penalty multiplier
    """
    penalty = penalty or {}
    def w(u, v, d):
        base = max(0.0, d.get(cost_key, 0.0) - theta * d.get(micro_key, 0.0))
        return base * penalty.get(d.get("eid"), 1.0)
    return w


def park_distances(G, terminals_by_park, theta, penalty=None):
    """
    One multi-source Dijkstra per park.
    Returns distances {park_id: dist}, not shortest paths.
    """
    w = _weight_fn(theta, penalty)
    result = {}
    for park_id, terms in terminals_by_park.items():
        sources = [t for t in terms if t in G]
        if not sources:
            continue
        result[park_id] = nx.multi_source_dijkstra_path_length(G, sources, weight=w)
    return result


def _meeting_node(dist_p, dist_q):
    """
    The node where the two parks searches meet (the one reachable from both at the smallest combined distance)
    """
    common = set(dist_p) & set(dist_q)
    if not common:
        return None
    return min(common, key=lambda v: dist_p[v] + dist_q[v])


def _path_to_terminal(G, terminals_by_park, park_id, target, theta, penalty=None):
    """
    The shortest path from a park's terminals to a given node.
    Retuns None if the node is unreachable from any of the park's terminals otherwise the list of nodes of the path.
    """
    sources = [t for t in terminals_by_park[park_id] if t in G]
    _, path = nx.multi_source_dijkstra(G, sources, target=target, weight=_weight_fn(theta, penalty))
    return path


def _node_path_between(G, dist, terminals_by_park, p, q, theta, penalty=None):
    """
    The path between two parks, constructed from their shortest paths to the meeting node.
    """
    v_star = _meeting_node(dist[p], dist[q])
    if v_star is None:
        return None
    path_p = _path_to_terminal(G, terminals_by_park, p, v_star, theta, penalty)
    path_q = _path_to_terminal(G, terminals_by_park, q, v_star, theta, penalty)
    return path_p + list(reversed(path_q))[1:]


def _path_to_edges(G, node_path, theta, penalty=None):
    """
    Re-derive which parallel edge Dijkstra actually used between each pair of
    consecutive nodes (between u and v it took whichever parallel edge the same weight function scores lowest)
    """
    w = _weight_fn(theta, penalty)
    return [
        (u, v, min(G[u][v], key=lambda k: w(u, v, G[u][v][k])))
        for u, v in zip(node_path, node_path[1:])
    ]


def build_corridor(G, dist, terminals_by_park, p, q, theta, penalty=None):
    """
    Extract the corridor between two distinct parks p and q, or None if unreachable
    """
    if p == q:
        return None
    node_path = _node_path_between(G, dist, terminals_by_park, p, q, theta, penalty)
    if node_path is None or len(node_path) < 2:
        return None
    edges = _path_to_edges(G, node_path, theta, penalty)
    unique_edges = list(dict.fromkeys(edges))  # drop repeats, keep first-visit order
    cost = sum(G.edges[e].get("c_e", 0.0) for e in unique_edges)
    return Corridor(p=p, q=q, edges=unique_edges, cost=cost, theta=theta)


def generate_pool(G, terminals_by_park, config_path="config.yaml", park_pairs=None, progress_cb=None):
    """
    Build the candidate pool C: one corridor per park pair, per theta, per penalty round.

    A round runs one Dijkstra per park, takes a corridor for every reachable pair, then multiplies the weight of every 
    edge it used by rho, so the next round is pushed onto alternative routes instead of repeating itself.
    """
    config = _load_config(config_path)
    gen = config["generation"]
    thetas = gen["theta_grid"]
    rho = gen["rho_penalty"]
    rounds = gen["penalty_rounds"]

    parks = list(terminals_by_park.keys())
    if park_pairs is None:
        park_pairs = [(parks[i], parks[j]) for i in range(len(parks)) for j in range(i + 1, len(parks))]

    pool = []
    for theta in thetas:
        penalty = {}
        for round_index in range(rounds):
            dist = park_distances(G, terminals_by_park, theta, penalty)
            round_corridors = []
            for i, (p, q) in enumerate(park_pairs):
                if p not in dist or q not in dist:
                    continue
                corridor = build_corridor(G, dist, terminals_by_park, p, q, theta, penalty)
                if corridor is not None and corridor.edges:
                    round_corridors.append(corridor)
                if progress_cb is not None:
                    progress_cb(theta, round_index, i + 1, len(park_pairs), len(pool) + len(round_corridors))

            if not round_corridors:
                break
            pool.extend(round_corridors)

            for corridor in round_corridors:
                for e in corridor.edges:
                    eid = G.edges[e].get("eid", e)
                    penalty[eid] = penalty.get(eid, 1.0) * rho

    return pool
