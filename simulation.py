"""
Disaster simulation engine, self-healing scenario triggers, and computed analytics
for RescueSwarm AI.

All metrics are derived directly from live application state—never hardcoded.
"""

from __future__ import annotations

from typing import Any, Dict, List

from agents import SwarmCoordinatorAgent, log_agent_event
from utils import SUPPLY_TYPES, load_initial_data, total_supply_units


def create_initial_state(allow_live_weather: bool = True) -> Dict[str, Any]:
    """
    Create a reproducible baseline Hyderabad flood simulation state and run
    initial multi-agent coordination on the preloaded hospital/shelter orders.
    """
    raw = load_initial_data()
    state: Dict[str, Any] = {
        "metadata": raw["metadata"],
        "nodes": raw["nodes"],
        "roads": raw["roads"],
        "warehouses": raw["warehouses"],
        "vehicles": raw["vehicles"],
        "weather_zones": raw["weather_zones"],
        "weather_feed": {},
        "orders": [],
        "agent_logs": [],
        "active_agents": set(),
        "recent_comms": [],
        "sim_tick": 0,
        "allow_live_weather": allow_live_weather,
        "metrics": {
            "disruptions_detected": 0,
            "replanned_missions": 0,
            "breakdowns_recovered": 0,
            "shortages_recovered": 0,
            "static_blocked_delays": 0,
        },
    }

    coordinator = SwarmCoordinatorAgent()
    coordinator.weather_agent.assess_weather(state, allow_live=allow_live_weather)

    # Process initial preloaded emergency orders through the full 7-agent workflow
    for req in raw.get("initial_orders", []):
        coordinator.process_emergency_request(
            state,
            order_id=req["id"],
            requester=req["requester"],
            target_node=req["target_node"],
            disaster_type=req["disaster_type"],
            supplies=req["supplies"],
            medical_urgency_hint=req.get("medical_urgency_hint", 75),
            waiting_minutes=req.get("waiting_minutes", 15),
            notes=req.get("notes", ""),
            auto_dispatch=True,
        )

    return state


def trigger_flood(state: Dict[str, Any]) -> str:
    """Escalate simulated monsoon flooding in Central Musi Basin & Old City."""
    coordinator = SwarmCoordinatorAgent()
    state["active_agents"] = set()
    state["recent_comms"] = []

    coordinator.weather_agent.trigger_disaster_zone(
        state,
        disaster_type="Severe Flood",
        zone_name="Central Musi Basin",
        rainfall_mm_hr=78.0,
        wind_kmph=48.0,
        risk_level="Critical",
    )
    coordinator.weather_agent.trigger_disaster_zone(
        state,
        disaster_type="Urban Flooding",
        zone_name="Old City Zone",
        rainfall_mm_hr=56.0,
        wind_kmph=38.0,
        risk_level="High",
    )
    state["metrics"]["disruptions_detected"] += 1
    log_agent_event(
        state,
        "Coordinator",
        "Flood escalation received from Weather Agent. Re-evaluating active route risk multipliers.",
        target_agent="Route Agent",
        severity="warning",
    )
    return "Severe Flood triggered in Central Musi Basin (Critical) and Old City Zone (High)."


def trigger_cyclone(state: Dict[str, Any]) -> str:
    """Simulate cyclonic storm surge across East and South corridors."""
    coordinator = SwarmCoordinatorAgent()
    state["active_agents"] = set()
    state["recent_comms"] = []

    coordinator.weather_agent.trigger_disaster_zone(
        state,
        disaster_type="Cyclone",
        zone_name="East Musi Corridor",
        rainfall_mm_hr=84.0,
        wind_kmph=92.0,
        risk_level="Critical",
    )
    coordinator.weather_agent.trigger_disaster_zone(
        state,
        disaster_type="Cyclone",
        zone_name="Lakefront Zone",
        rainfall_mm_hr=64.0,
        wind_kmph=78.0,
        risk_level="High",
    )
    state["metrics"]["disruptions_detected"] += 1
    log_agent_event(
        state,
        "Coordinator",
        "Cyclone alert active across East Musi & Lakefront zones. Safety Agent monitoring high-wind corridors.",
        target_agent="Safety Agent",
        severity="critical",
    )
    return "Cyclone warning activated across East Musi Corridor (92 km/h) and Lakefront Zone (78 km/h)."


def block_main_road(state: Dict[str, Any]) -> str:
    """
    Scenario A: Block the primary demonstration causeway (R02: S01 <-> H01)
    and autonomously reroute all impacted missions.
    If R02 is already blocked, block the next open active route segment.
    """
    coordinator = SwarmCoordinatorAgent()
    target_road = next((r for r in state["roads"] if r["id"] == "R02" and not r["blocked"]), None)
    if not target_road:
        # Find an unblocked road currently used by an In Transit mission
        active_road_ids = []
        for o in state["orders"]:
            if o["status"] == "In Transit":
                active_road_ids.extend(o.get("route_road_ids", []))
        target_road = next(
            (r for r in state["roads"] if r["id"] in active_road_ids and not r["blocked"]),
            None,
        )
    if not target_road:
        target_road = next((r for r in state["roads"] if not r["blocked"]), None)

    if not target_road:
        return "All roads in the simulated network are currently blocked."

    affected = coordinator.handle_road_closure(state, target_road["id"])
    if affected:
        return (
            f"Blocked {target_road['name']} ({target_road['from_node']} <-> {target_road['to_node']}). "
            f"Autonomously replanned {len(affected)} mission(s): {', '.join(affected)}."
        )
    return f"Blocked {target_road['name']} ({target_road['from_node']} <-> {target_road['to_node']}) and updated routing graph."


def simulate_vehicle_breakdown(state: Dict[str, Any]) -> str:
    """Scenario B: Simulate a mechanical breakdown and autonomous replacement dispatch."""
    coordinator = SwarmCoordinatorAgent()
    res = coordinator.handle_vehicle_breakdown(state)
    if not res.get("handled"):
        return res.get("reason", "No vehicle available for breakdown test.")
    if res.get("reassigned"):
        return (
            f"Vehicle {res['vehicle_id']} broke down; cargo autonomously transferred to "
            f"{res['replacement_id']} for mission {res['order_id']}."
        )
    if res.get("order_id"):
        return f"Vehicle {res['vehicle_id']} broke down; {res['order_id']} paused pending replacement."
    return f"Vehicle {res['vehicle_id']} marked as Breakdown."


def generate_medical_emergency(state: Dict[str, Any]) -> str:
    """Scenario D: Generate a sudden critical hospital medical request."""
    coordinator = SwarmCoordinatorAgent()
    count = sum(1 for o in state["orders"] if "Sudden Trauma" in o["requester"]) + 1
    target = "H02" if count % 2 == 1 else "H01"
    loc_name = "Gandhi Medical Hospital" if target == "H02" else "Osmania General Hospital"
    zone_name = "Secunderabad Zone" if target == "H02" else "Central Musi Basin"

    # Ensure weather zone reflects the sudden flood surge driving the medical emergency
    if not any(z["zone"] == zone_name for z in state["weather_zones"]):
        state["weather_zones"].append(
            {
                "zone": zone_name,
                "center_node": target,
                "radius_m": 1800,
                "rainfall_mm_hr": 68.0,
                "wind_kmph": 44.0,
                "risk_level": "Critical",
                "disaster_type": "Flash Flood",
                "active": True,
            }
        )
    else:
        coordinator.weather_agent.trigger_disaster_zone(
            state,
            disaster_type="Flash Flood",
            zone_name=zone_name,
            rainfall_mm_hr=68.0,
            wind_kmph=44.0,
            risk_level="Critical",
        )

    res = coordinator.process_emergency_request(
        state,
        requester=f"{loc_name} Sudden Trauma Unit #{count}",
        target_node=target,
        disaster_type="Flood",
        supplies={
            "medical_kits": 75,
            "water_bottles": 120,
            "blankets": 30,
            "food_packets": 0,
            "rescue_equipment": 0,
        },
        medical_urgency_hint=100,
        waiting_minutes=5,
        notes="Sudden critical medical surge from flood-related injuries.",
    )
    order = res["order"]
    return (
        f"Sudden Medical Emergency {order['id']} ({order['priority']}, score {order['priority_score']}/100) "
        f"dispatched via {order['assigned_vehicle_id'] or 'pending'}."
    )


def simulate_warehouse_shortage(state: Dict[str, Any]) -> str:
    """Scenario C: Deplete W01 medical kits and source an urgent order from alternate depots."""
    coordinator = SwarmCoordinatorAgent()
    res = coordinator.handle_warehouse_shortage(state, warehouse_id="W01", item="medical_kits")
    order = res.get("order", {})
    return (
        f"Simulated shortage at W01 (medical kits depleted). Order {order.get('id', '')} "
        f"fulfilled from alternate warehouse(s): {', '.join(order.get('allocations_by_warehouse', {}).keys()) or 'None'}."
    )


def simulate_isolated_zone(state: Dict[str, Any]) -> str:
    """
    Demonstrate safety rule: when all roads into Madhapur Ridge Outpost (J02) are blocked,
    Route Agent refuses to invent a route and pauses the mission for human intervention.
    """
    coordinator = SwarmCoordinatorAgent()
    for rid in ("R14", "R15"):
        coordinator.handle_road_closure(state, rid)

    res = coordinator.process_emergency_request(
        state,
        requester="Madhapur Ridge Outpost (Isolated Sector)",
        target_node="J02",
        disaster_type="Landslide",
        supplies={
            "food_packets": 80,
            "water_bottles": 150,
            "medical_kits": 30,
            "blankets": 40,
            "rescue_equipment": 10,
        },
        medical_urgency_hint=70,
        waiting_minutes=20,
        notes="All access roads (R14, R15) cut off by landslide/flooding.",
    )
    order = res["order"]
    return (
        f"Isolated J02 scenario: Order {order['id']} safely set to '{order['status']}' "
        "because no feasible road path exists."
    )


def advance_simulation(state: Dict[str, Any]) -> str:
    """Advance all in-transit vehicles one simulation step."""
    coordinator = SwarmCoordinatorAgent()
    res = coordinator.advance_simulation_step(state)
    parts = [f"Simulation Tick #{res['tick']} completed."]
    if res["rerouted"]:
        parts.append(f"Auto-rerouted: {', '.join(res['rerouted'])}.")
    if res["delivered"]:
        parts.append(f"Delivered: {', '.join(res['delivered'])}.")
    return " ".join(parts)


def compute_dashboard_metrics(state: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all Command Center and Analytics KPIs directly from current state."""
    orders = state.get("orders", [])
    warehouses = state.get("warehouses", [])
    vehicles = state.get("vehicles", [])
    roads = state.get("roads", [])
    weather_zones = state.get("weather_zones", [])
    nodes = state.get("nodes", [])

    active_disasters = sum(1 for z in weather_zones if z.get("active", False))
    affected_population = sum(
        int(n.get("population_affected", 0))
        for n in nodes
        if any(z.get("active") and z["zone"] == n.get("zone") for z in weather_zones)
    )
    critical_requests = sum(
        1 for o in orders if o["priority"] == "Critical" and o["status"] != "Delivered"
    )
    available_warehouses = sum(
        1
        for wh in warehouses
        if any(wh["inventory"][k] - wh["reserved"][k] > 0 for k in SUPPLY_TYPES)
    )
    available_vehicles = sum(1 for v in vehicles if v["status"] == "Available")
    active_missions = sum(
        1 for o in orders if o["status"] in ("In Transit", "Approved", "Dispatched", "Replanning")
    )
    completed_deliveries = sum(1 for o in orders if o["status"] == "Delivered")
    pending_critical = sum(
        1 for o in orders if o["priority"] == "Critical" and o["status"] not in ("Delivered", "In Transit")
    )
    replanned_missions = int(state.get("metrics", {}).get("replanned_missions", 0))
    disruptions_detected = int(state.get("metrics", {}).get("disruptions_detected", 0))
    blocked_roads = sum(1 for r in roads if r.get("blocked", False))

    total_requested = sum(total_supply_units(o["requested_supplies"]) for o in orders)
    total_allocated = sum(total_supply_units(o["allocated_supplies"]) for o in orders)
    total_delivered = sum(
        total_supply_units(o["allocated_supplies"]) for o in orders if o["status"] == "Delivered"
    )
    fulfillment_pct = round((total_allocated / total_requested) * 100.0, 1) if total_requested > 0 else 100.0

    busy_vehicles = sum(1 for v in vehicles if v["status"] in ("Assigned", "In Transit"))
    vehicle_utilization_pct = round((busy_vehicles / len(vehicles)) * 100.0, 1) if vehicles else 0.0

    etas = [o["eta_minutes"] for o in orders if o["eta_minutes"] > 0]
    avg_eta_min = round(sum(etas) / len(etas), 1) if etas else 0.0

    return {
        "active_disasters": active_disasters,
        "affected_population": affected_population,
        "critical_requests": critical_requests,
        "pending_critical": pending_critical,
        "available_warehouses": available_warehouses,
        "available_vehicles": available_vehicles,
        "active_missions": active_missions,
        "completed_deliveries": completed_deliveries,
        "replanned_missions": replanned_missions,
        "disruptions_detected": disruptions_detected,
        "blocked_roads": blocked_roads,
        "supplies_delivered": total_delivered,
        "supplies_allocated": total_allocated,
        "total_requests": len(orders),
        "fulfillment_pct": fulfillment_pct,
        "vehicle_utilization_pct": vehicle_utilization_pct,
        "avg_eta_min": avg_eta_min,
    }


def compute_static_vs_swarm_comparison(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Compare Traditional Static Logistics vs RescueSwarm AI on the exact same
    simulated orders and road closures currently present in state.
    - Static Logistics: uses fixed pre-planned routes (fails/stalls when a road on its route is blocked,
      cannot reassign broken-down vehicles or source from alternate warehouses automatically).
    - RescueSwarm AI: dynamically recalculates Dijkstra routes, transfers cargo on breakdown,
      and splits stock across alternate warehouses.
    """
    orders = state.get("orders", [])
    blocked_road_ids = {r["id"] for r in state.get("roads", []) if r.get("blocked", False)}
    breakdown_count = int(state.get("metrics", {}).get("breakdowns_recovered", 0))
    shortage_count = int(state.get("metrics", {}).get("shortages_recovered", 0))

    swarm_completable = sum(
        1 for o in orders if o["status"] in ("Delivered", "In Transit", "Approved")
    )
    # In static logistics, orders hit by blocked roads, breakdowns, or single-warehouse shortages stall
    static_stalled_by_roads = sum(
        1
        for o in orders
        if o.get("replanned_count", 0) > 0 or any(rid in blocked_road_ids for rid in o.get("route_road_ids", []))
    )
    static_stalled = min(len(orders), static_stalled_by_roads + breakdown_count + shortage_count)
    static_completable = max(0, swarm_completable - static_stalled)

    swarm_etas = [o["eta_minutes"] for o in orders if o["eta_minutes"] > 0]
    swarm_avg_eta = round(sum(swarm_etas) / len(swarm_etas), 1) if swarm_etas else 0.0

    # Under static manual coordination, each blocked-road/breakdown stall adds manual dispatch overhead (+45 min simulated penalty)
    static_penalty_min = static_stalled * 45.0
    static_avg_eta = (
        round((sum(swarm_etas) + static_penalty_min) / len(swarm_etas), 1)
        if swarm_etas
        else 0.0
    )

    return [
        {
            "metric": "Missions Operational / Completed",
            "Traditional Static Logistics": static_completable,
            "RescueSwarm AI": swarm_completable,
        },
        {
            "metric": "Missions Stalled by Disruptions",
            "Traditional Static Logistics": static_stalled,
            "RescueSwarm AI": sum(1 for o in orders if o["status"] in ("Blocked", "Pending Replacement")),
        },
        {
            "metric": "Avg Delivery ETA (Simulated Min)",
            "Traditional Static Logistics": static_avg_eta,
            "RescueSwarm AI": swarm_avg_eta,
        },
        {
            "metric": "Autonomous Recoveries Executed",
            "Traditional Static Logistics": 0,
            "RescueSwarm AI": int(state.get("metrics", {}).get("replanned_missions", 0))
            + shortage_count,
        },
    ]
