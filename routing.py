"""
Route planning and optimization using NetworkX and Dijkstra's algorithm.

Rules enforced:
- Blocked roads are strictly excluded from the graph.
- Weather risk zones increase edge travel cost and travel time.
- If no path exists in the graph, feasible=False is returned; a route is never invented.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx


WEATHER_TIME_MULTIPLIER: Dict[str, float] = {
    "Low": 1.0,
    "Moderate": 1.25,
    "High": 1.65,
    "Critical": 2.30,
}

RISK_RANK: Dict[str, int] = {
    "Low": 1,
    "Moderate": 2,
    "High": 3,
    "Critical": 4,
}


def _node_risk_map(
    nodes: List[Dict[str, Any]],
    weather_zones: List[Dict[str, Any]],
) -> Dict[str, str]:
    """Determine highest active weather risk affecting each node."""
    risk_by_node: Dict[str, str] = {n["id"]: "Low" for n in nodes}
    zone_by_name = {z["zone"]: z for z in weather_zones if z.get("active", False)}

    for node in nodes:
        zone_info = zone_by_name.get(node.get("zone", ""))
        if zone_info:
            risk_by_node[node["id"]] = zone_info.get("risk_level", "Low")

    for z in weather_zones:
        if z.get("active", False) and z.get("center_node") in risk_by_node:
            cur = risk_by_node[z["center_node"]]
            new_r = z.get("risk_level", "Low")
            if RISK_RANK.get(new_r, 1) > RISK_RANK.get(cur, 1):
                risk_by_node[z["center_node"]] = new_r

    return risk_by_node


def build_road_graph(
    nodes: List[Dict[str, Any]],
    roads: List[Dict[str, Any]],
    weather_zones: List[Dict[str, Any]],
) -> nx.Graph:
    """
    Build a NetworkX graph of currently passable roads.
    Blocked roads are omitted so Dijkstra can never select them.
    """
    graph = nx.Graph()
    node_risks = _node_risk_map(nodes, weather_zones)

    for node in nodes:
        graph.add_node(
            node["id"],
            name=node["name"],
            type=node["type"],
            lat=node["lat"],
            lon=node["lon"],
            weather_risk=node_risks.get(node["id"], "Low"),
        )

    for road in roads:
        if road.get("blocked", False):
            continue

        u = road["from_node"]
        v = road["to_node"]
        road_risk = road.get("flood_risk", "Low")
        u_risk = node_risks.get(u, "Low")
        v_risk = node_risks.get(v, "Low")

        # Worst risk along the road segment determines travel penalty
        effective_risk = max(
            [road_risk, u_risk, v_risk],
            key=lambda r: RISK_RANK.get(r, 1),
        )
        multiplier = WEATHER_TIME_MULTIPLIER.get(effective_risk, 1.0)
        weighted_time = round(road["base_time_min"] * multiplier, 2)

        graph.add_edge(
            u,
            v,
            road_id=road["id"],
            road_name=road["name"],
            distance_km=road["distance_km"],
            base_time_min=road["base_time_min"],
            weighted_time_min=weighted_time,
            effective_risk=effective_risk,
        )

    return graph


def calculate_shortest_route(
    nodes: List[Dict[str, Any]],
    roads: List[Dict[str, Any]],
    weather_zones: List[Dict[str, Any]],
    start_node: str,
    end_node: str,
) -> Dict[str, Any]:
    """
    Calculate the lowest-cost feasible route using Dijkstra's algorithm.
    Returns feasible=False if no path exists.
    """
    if start_node == end_node:
        return {
            "feasible": True,
            "path_nodes": [start_node],
            "road_ids": [],
            "road_names": [],
            "distance_km": 0.0,
            "eta_minutes": 0.0,
            "max_risk": "Low",
            "reason": "Vehicle is already at destination.",
        }

    graph = build_road_graph(nodes, roads, weather_zones)
    if start_node not in graph or end_node not in graph:
        return {
            "feasible": False,
            "path_nodes": [],
            "road_ids": [],
            "road_names": [],
            "distance_km": 0.0,
            "eta_minutes": 0.0,
            "max_risk": "Critical",
            "reason": f"Invalid route endpoints: {start_node} -> {end_node}.",
        }

    try:
        path = nx.dijkstra_path(graph, source=start_node, target=end_node, weight="weighted_time_min")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {
            "feasible": False,
            "path_nodes": [],
            "road_ids": [],
            "road_names": [],
            "distance_km": 0.0,
            "eta_minutes": 0.0,
            "max_risk": "Critical",
            "reason": (
                f"No feasible passable route exists from {start_node} to {end_node} "
                "due to blocked/flooded roads."
            ),
        }

    total_distance = 0.0
    total_eta = 0.0
    road_ids: List[str] = []
    road_names: List[str] = []
    max_risk = "Low"

    for idx in range(len(path) - 1):
        edge = graph[path[idx]][path[idx + 1]]
        total_distance += float(edge["distance_km"])
        total_eta += float(edge["weighted_time_min"])
        road_ids.append(edge["road_id"])
        road_names.append(edge["road_name"])
        if RISK_RANK.get(edge["effective_risk"], 1) > RISK_RANK.get(max_risk, 1):
            max_risk = edge["effective_risk"]

    return {
        "feasible": True,
        "path_nodes": path,
        "road_ids": road_ids,
        "road_names": road_names,
        "distance_km": round(total_distance, 2),
        "eta_minutes": round(total_eta, 1),
        "max_risk": max_risk,
        "reason": f"Dijkstra optimal route via {' -> '.join(path)} ({total_distance:.1f} km, ~{total_eta:.0f} min).",
    }


def find_alternative_routes(
    nodes: List[Dict[str, Any]],
    roads: List[Dict[str, Any]],
    weather_zones: List[Dict[str, Any]],
    start_node: str,
    end_node: str,
    max_routes: int = 3,
) -> List[Dict[str, Any]]:
    """Find up to max_routes simple feasible paths ordered by weighted travel time."""
    graph = build_road_graph(nodes, roads, weather_zones)
    if start_node not in graph or end_node not in graph:
        return []

    routes: List[Dict[str, Any]] = []
    try:
        generator = nx.shortest_simple_paths(
            graph, source=start_node, target=end_node, weight="weighted_time_min"
        )
        for path in generator:
            total_distance = 0.0
            total_eta = 0.0
            road_ids: List[str] = []
            max_risk = "Low"
            for idx in range(len(path) - 1):
                edge = graph[path[idx]][path[idx + 1]]
                total_distance += float(edge["distance_km"])
                total_eta += float(edge["weighted_time_min"])
                road_ids.append(edge["road_id"])
                if RISK_RANK.get(edge["effective_risk"], 1) > RISK_RANK.get(max_risk, 1):
                    max_risk = edge["effective_risk"]
            routes.append(
                {
                    "path_nodes": path,
                    "road_ids": road_ids,
                    "distance_km": round(total_distance, 2),
                    "eta_minutes": round(total_eta, 1),
                    "max_risk": max_risk,
                }
            )
            if len(routes) >= max_routes:
                break
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []

    return routes


def route_uses_blocked_road(route_road_ids: List[str], roads: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Check if any road ID in an active route is currently marked blocked."""
    road_map = {r["id"]: r for r in roads}
    for rid in route_road_ids:
        road = road_map.get(rid)
        if road and road.get("blocked", False):
            return road
    return None


def interpolate_vehicle_position(
    nodes_by_id: Dict[str, Dict[str, Any]],
    path_nodes: List[str],
    progress: float,
) -> Tuple[float, float, str, str]:
    """
    Compute (lat, lon, current_node, next_node) for a vehicle along path_nodes
    at progress in [0.0, 1.0].
    """
    if not path_nodes:
        return 17.3850, 78.4867, "", ""
    if len(path_nodes) == 1 or progress <= 0.0:
        n = nodes_by_id[path_nodes[0]]
        nxt = path_nodes[1] if len(path_nodes) > 1 else path_nodes[0]
        return n["lat"], n["lon"], path_nodes[0], nxt
    if progress >= 1.0:
        n = nodes_by_id[path_nodes[-1]]
        return n["lat"], n["lon"], path_nodes[-1], path_nodes[-1]

    segments = len(path_nodes) - 1
    scaled = progress * segments
    seg_idx = min(int(scaled), segments - 1)
    frac = scaled - seg_idx

    u = path_nodes[seg_idx]
    v = path_nodes[seg_idx + 1]
    nu = nodes_by_id[u]
    nv = nodes_by_id[v]
    lat = nu["lat"] + (nv["lat"] - nu["lat"]) * frac
    lon = nu["lon"] + (nv["lon"] - nu["lon"]) * frac

    # Nearest completed/anchor node for clean mid-route rerouting
    anchor_node = u if frac < 0.5 else v
    return round(lat, 6), round(lon, 6), anchor_node, v
