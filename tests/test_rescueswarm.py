"""
Automated pytest suite for RescueSwarm AI core logic:
- Priority scoring weights & explainability
- Dijkstra routing & blocked-road exclusion
- Unreachable node safety pause (never invents routes)
- Complete emergency-to-delivery workflow & inventory deduction
- Self-healing Scenario A (road block rerouting)
- Self-healing Scenario B (vehicle breakdown cargo transfer)
- Self-healing Scenario C (warehouse shortage alternate sourcing)
- Duplicate request prevention & natural language extractor
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import SwarmCoordinatorAgent
from routing import calculate_shortest_route, route_uses_blocked_road
from simulation import (
    advance_simulation,
    block_main_road,
    compute_dashboard_metrics,
    create_initial_state,
    generate_medical_emergency,
    simulate_isolated_zone,
    simulate_vehicle_breakdown,
    simulate_warehouse_shortage,
)
from utils import compute_24h_prediction, parse_emergency_request_nl, total_supply_units


def test_initial_state_and_workflow_execution():
    state = create_initial_state(allow_live_weather=False)
    assert len(state["nodes"]) == 10
    assert len(state["roads"]) == 15
    assert len(state["warehouses"]) == 3
    assert len(state["vehicles"]) == 5
    assert len(state["orders"]) == 2
    assert len(state["agent_logs"]) >= 6

    ord1 = next(o for o in state["orders"] if o["id"] == "ORD-1001")
    assert ord1["priority"] == "Critical"
    assert ord1["priority_score"] >= 80
    assert ord1["assigned_warehouse_id"] == "W01"
    assert ord1["assigned_vehicle_id"] is not None
    assert ord1["status"] == "In Transit"
    assert ord1["route_nodes"][0] == "W01"
    assert ord1["route_nodes"][-1] == "H01"


def test_priority_scoring_explainability_and_wait_boost():
    state = create_initial_state(allow_live_weather=False)
    coord = SwarmCoordinatorAgent()

    low_wait = coord.demand_agent.calculate_priority(
        state, "S02", "Flood", {"food_packets": 50}, medical_urgency_hint=30, waiting_minutes=0
    )
    high_wait = coord.demand_agent.calculate_priority(
        state, "S02", "Flood", {"food_packets": 50}, medical_urgency_hint=30, waiting_minutes=40
    )
    assert high_wait["priority_score"] > low_wait["priority_score"]
    assert "Medical" in low_wait["explanation"]


def test_dijkstra_avoids_blocked_road_and_handles_unreachable_node():
    state = create_initial_state(allow_live_weather=False)
    # Initially W01 -> H01 uses R01 + R02
    r_init = calculate_shortest_route(
        state["nodes"], state["roads"], state["weather_zones"], "W01", "H01"
    )
    assert r_init["feasible"] is True
    assert "R02" in r_init["road_ids"]

    # Block R02 -> Dijkstra must avoid R02
    for road in state["roads"]:
        if road["id"] == "R02":
            road["blocked"] = True
    r_alt = calculate_shortest_route(
        state["nodes"], state["roads"], state["weather_zones"], "W01", "H01"
    )
    assert r_alt["feasible"] is True
    assert "R02" not in r_alt["road_ids"]
    assert route_uses_blocked_road(r_alt["road_ids"], state["roads"]) is None

    # Block both roads into J02 (R14, R15) -> must return feasible=False
    for road in state["roads"]:
        if road["id"] in ("R14", "R15"):
            road["blocked"] = True
    r_none = calculate_shortest_route(
        state["nodes"], state["roads"], state["weather_zones"], "W02", "J02"
    )
    assert r_none["feasible"] is False
    assert r_none["path_nodes"] == []


def test_self_healing_road_block_and_full_delivery():
    state = create_initial_state(allow_live_weather=False)
    msg = block_main_road(state)
    assert "Blocked" in msg

    ord1 = next(o for o in state["orders"] if o["id"] == "ORD-1001")
    assert ord1["replanned_count"] >= 1
    assert "R02" not in ord1["route_road_ids"]
    assert ord1["status"] == "In Transit"

    # Advance simulation until ORD-1001 is delivered
    for _ in range(5):
        advance_simulation(state)
        if ord1["status"] == "Delivered":
            break

    assert ord1["status"] == "Delivered"
    # Verify inventory deducted and never negative
    for wh in state["warehouses"]:
        for k, qty in wh["inventory"].items():
            assert qty >= 0
            assert wh["reserved"][k] >= 0
            assert wh["inventory"][k] >= wh["reserved"][k]

    metrics = compute_dashboard_metrics(state)
    assert metrics["completed_deliveries"] >= 1
    assert metrics["replanned_missions"] >= 1
    assert metrics["supplies_delivered"] >= 350


def test_self_healing_vehicle_breakdown():
    state = create_initial_state(allow_live_weather=False)
    ord1 = next(o for o in state["orders"] if o["id"] == "ORD-1001")
    old_vid = ord1["assigned_vehicle_id"]

    msg = simulate_vehicle_breakdown(state)
    assert "broke down" in msg.lower()
    old_v = next(v for v in state["vehicles"] if v["id"] == old_vid)
    assert old_v["status"] == "Breakdown"
    assert ord1["assigned_vehicle_id"] != old_vid
    assert ord1["status"] == "In Transit"


def test_self_healing_warehouse_shortage():
    state = create_initial_state(allow_live_weather=False)
    msg = simulate_warehouse_shortage(state)
    assert "shortage" in msg.lower()
    w01 = next(w for w in state["warehouses"] if w["id"] == "W01")
    assert w01["inventory"]["medical_kits"] == w01["reserved"]["medical_kits"]
    latest = state["orders"][-1]
    assert "W01" not in latest["allocations_by_warehouse"] or latest["allocations_by_warehouse"].get("W01", {}).get("medical_kits", 0) == 0


def test_isolated_zone_pauses_mission_safely():
    state = create_initial_state(allow_live_weather=False)
    msg = simulate_isolated_zone(state)
    assert "Blocked" in msg
    latest = state["orders"][-1]
    assert latest["status"] == "Blocked"
    assert latest["route_nodes"] == []


def test_sudden_medical_emergency_and_duplicate_prevention():
    state = create_initial_state(allow_live_weather=False)
    generate_medical_emergency(state)
    latest = state["orders"][-1]
    assert latest["priority"] == "Critical"

    # Duplicate check
    coord = SwarmCoordinatorAgent()
    dup_res = coord.process_emergency_request(
        state,
        requester=latest["requester"],
        target_node=latest["target_node"],
        disaster_type=latest["disaster_type"],
        supplies=latest["requested_supplies"],
    )
    assert dup_res["duplicate"] is True


def test_nl_request_parser_and_24h_prediction():
    state = create_initial_state(allow_live_weather=False)
    text = (
        "Heavy flooding near Hyderabad. A hospital urgently needs 100 medical kits, "
        "200 water bottles and 50 blankets. The main road is blocked."
    )
    parsed = parse_emergency_request_nl(text, state["nodes"])
    assert parsed["disaster_type"] == "Flood"
    assert parsed["supplies"]["medical_kits"] == 100
    assert parsed["supplies"]["water_bottles"] == 200
    assert parsed["supplies"]["blankets"] == 50
    assert parsed["road_blocked_reported"] is True
    assert parsed["suggested_priority"] == "Critical"

    pred = compute_24h_prediction(500, 100.0, "High", state["warehouses"])
    assert total_supply_units(pred["estimated_demand"]) > 0
    assert pred["estimated_demand"]["water_bottles"] > 0
