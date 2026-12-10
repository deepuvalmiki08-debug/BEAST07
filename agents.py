"""
Multi-Agent AI Architecture for RescueSwarm AI.

Implements 7 specialized collaborative agents operating over shared application state:
1. WeatherIntelligenceAgent — monitors Open-Meteo / simulated weather & disaster zones
2. EmergencyDemandAgent — scores and prioritizes emergency requests (explainable 5-factor formula)
3. SupplyManagementAgent — manages warehouse stock, reservations, and alternate-warehouse fallback
4. VehicleTrackingFleetAgent — assigns vehicles, tracks simulated motion, handles breakdowns
5. IntelligentRoutePlanningAgent — runs Dijkstra shortest-path routing avoiding blocked roads
6. RiskAndSafetyAgent — validates route safety and requests human approval for high-risk missions
7. SwarmCoordinatorAgent — central orchestrator driving autonomous workflows and self-healing recovery
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from routing import (
    RISK_RANK,
    calculate_shortest_route,
    find_alternative_routes,
    interpolate_vehicle_position,
    route_uses_blocked_road,
)
from utils import (
    SUPPLY_LABELS,
    SUPPLY_TYPES,
    fetch_open_meteo_weather,
    get_priority_band,
    now_timestamp,
    sanitize_supplies,
    total_supply_units,
)


def log_agent_event(
    state: Dict[str, Any],
    agent: str,
    message: str,
    target_agent: str = "Coordinator",
    severity: str = "info",
) -> None:
    """Append a real timestamped agent activity record and highlight active agent link."""
    entry = {
        "time": now_timestamp(),
        "agent": agent,
        "target_agent": target_agent,
        "message": message,
        "severity": severity,
    }
    state.setdefault("agent_logs", []).insert(0, entry)
    # Keep recent 200 log entries for snappy UI rendering
    if len(state["agent_logs"]) > 200:
        state["agent_logs"] = state["agent_logs"][:200]

    state.setdefault("active_agents", set())
    if isinstance(state["active_agents"], list):
        state["active_agents"] = set(state["active_agents"])
    state["active_agents"].add(agent)
    if target_agent:
        state["active_agents"].add(target_agent)

    state.setdefault("recent_comms", []).append((agent, target_agent, severity))
    if len(state["recent_comms"]) > 16:
        state["recent_comms"] = state["recent_comms"][-16:]


class WeatherIntelligenceAgent:
    """Monitors weather feeds and active disaster zones across Hyderabad."""

    name = "Weather Agent"

    def assess_weather(self, state: Dict[str, Any], allow_live: bool = True) -> Dict[str, Any]:
        feed = fetch_open_meteo_weather(allow_live=allow_live)
        state["weather_feed"] = feed

        active_zones = [z for z in state["weather_zones"] if z.get("active", False)]
        highest_risk = "Low"
        for z in active_zones:
            if RISK_RANK.get(z["risk_level"], 1) > RISK_RANK.get(highest_risk, 1):
                highest_risk = z["risk_level"]

        # Escalate if live or simulated rainfall exceeds heavy threshold
        if feed["precipitation_mm_hr"] >= 60 and RISK_RANK.get(highest_risk, 1) < RISK_RANK["Critical"]:
            highest_risk = "Critical"
        elif feed["precipitation_mm_hr"] >= 35 and RISK_RANK.get(highest_risk, 1) < RISK_RANK["High"]:
            highest_risk = "High"

        log_agent_event(
            state,
            self.name,
            f"{feed['summary']}. Regional risk classified as {highest_risk} across {len(active_zones)} active zone(s).",
            target_agent="Coordinator",
            severity="warning" if highest_risk in ("High", "Critical") else "info",
        )
        return {"highest_risk": highest_risk, "active_zones": len(active_zones), "feed": feed}

    def trigger_disaster_zone(
        self,
        state: Dict[str, Any],
        disaster_type: str,
        zone_name: str,
        rainfall_mm_hr: float,
        wind_kmph: float,
        risk_level: str,
    ) -> None:
        """Activate or escalate a simulated disaster zone and update affected road risk."""
        target_zone = None
        for z in state["weather_zones"]:
            if z["zone"] == zone_name:
                target_zone = z
                break

        if target_zone:
            target_zone["active"] = True
            target_zone["disaster_type"] = disaster_type
            target_zone["rainfall_mm_hr"] = rainfall_mm_hr
            target_zone["wind_kmph"] = wind_kmph
            target_zone["risk_level"] = risk_level

        # Escalate flood_risk on roads touching nodes inside this zone
        zone_node_ids = {n["id"] for n in state["nodes"] if n.get("zone") == zone_name}
        for road in state["roads"]:
            if road["from_node"] in zone_node_ids or road["to_node"] in zone_node_ids:
                if RISK_RANK.get(risk_level, 1) > RISK_RANK.get(road.get("flood_risk", "Low"), 1):
                    road["flood_risk"] = risk_level

        log_agent_event(
            state,
            self.name,
            f"{disaster_type} alert in {zone_name}: {rainfall_mm_hr:.0f} mm/hr rain, {wind_kmph:.0f} km/h wind -> Risk: {risk_level}.",
            target_agent="Coordinator",
            severity="critical" if risk_level == "Critical" else "warning",
        )


class EmergencyDemandAgent:
    """Evaluates emergency requests using an explainable 5-factor priority score."""

    name = "Demand Agent"

    def calculate_priority(
        self,
        state: Dict[str, Any],
        target_node_id: str,
        disaster_type: str,
        supplies: Dict[str, int],
        medical_urgency_hint: int = 60,
        waiting_minutes: int = 10,
    ) -> Dict[str, Any]:
        """
        Compute explainable operational priority score (0-100):
        - Medical urgency: 35%
        - Disaster severity: 25%
        - Population vulnerability: 20%
        - Supply shortage: 10%
        - Waiting time: 10%
        Note: Operational priority score only, not validated clinical medical triage.
        """
        node = next((n for n in state["nodes"] if n["id"] == target_node_id), None)
        zone_name = node.get("zone", "") if node else ""

        # 1. Medical urgency (0-100)
        med_kits = supplies.get("medical_kits", 0)
        base_med = max(0, min(100, int(medical_urgency_hint)))
        if node and node["type"] == "hospital":
            base_med = max(base_med, 85)
        elif med_kits >= 50:
            base_med = max(base_med, 75)
        medical_factor = float(base_med)

        # 2. Disaster severity (0-100)
        zone = next((z for z in state["weather_zones"] if z["zone"] == zone_name and z.get("active")), None)
        risk_to_score = {"Critical": 100.0, "High": 82.0, "Moderate": 58.0, "Low": 30.0}
        severity_factor = risk_to_score.get(zone["risk_level"], 50.0) if zone else 45.0
        if disaster_type in ("Earthquake", "Cyclone") and severity_factor < 80.0:
            severity_factor = min(100.0, severity_factor + 15.0)

        # 3. Population vulnerability (0-100)
        if node:
            vuln = float(node.get("vulnerability", 0.5)) * 100.0
            pop_bonus = min(15.0, float(node.get("population_affected", 0)) / 100.0)
            vulnerability_factor = min(100.0, vuln * 0.85 + pop_bonus)
            if node["type"] == "hospital":
                vulnerability_factor = max(vulnerability_factor, 96.0)
        else:
            vulnerability_factor = 50.0

        # 4. Supply shortage pressure (0-100)
        shortage_ratios: List[float] = []
        for item, qty in supplies.items():
            if qty <= 0:
                continue
            total_avail = sum(
                max(0, wh["inventory"][item] - wh["reserved"][item])
                for wh in state["warehouses"]
            )
            if total_avail == 0:
                shortage_ratios.append(100.0)
            else:
                # Higher demand relative to network-wide stock increases pressure
                ratio = min(100.0, (qty / total_avail) * 350.0)
                shortage_ratios.append(ratio)
        shortage_factor = sum(shortage_ratios) / len(shortage_ratios) if shortage_ratios else 20.0

        # 5. Waiting time (0-100): ensures remote/smaller shelters rise in priority over time
        waiting_factor = min(100.0, max(0.0, float(waiting_minutes) * 2.5))

        weighted_score = (
            medical_factor * 0.35
            + severity_factor * 0.25
            + vulnerability_factor * 0.20
            + shortage_factor * 0.10
            + waiting_factor * 0.10
        )
        final_score = round(min(100.0, max(0.0, weighted_score)), 1)
        band = get_priority_band(final_score)

        breakdown = {
            "medical_urgency": round(medical_factor, 1),
            "disaster_severity": round(severity_factor, 1),
            "population_vulnerability": round(vulnerability_factor, 1),
            "supply_shortage": round(shortage_factor, 1),
            "waiting_time": round(waiting_factor, 1),
        }
        explanation = (
            f"Score {final_score}/100 ({band}): "
            f"Medical {breakdown['medical_urgency']}x35% + "
            f"Severity {breakdown['disaster_severity']}x25% + "
            f"Vulnerability {breakdown['population_vulnerability']}x20% + "
            f"Shortage {breakdown['supply_shortage']}x10% + "
            f"Wait {breakdown['waiting_time']}x10%."
        )
        return {
            "priority_score": final_score,
            "priority": band,
            "breakdown": breakdown,
            "explanation": explanation,
        }


class SupplyManagementAgent:
    """Manages warehouse inventory, reservations, and alternate-warehouse fallback."""

    name = "Supply Agent"

    def available_stock(self, warehouse: Dict[str, Any], item: str) -> int:
        return max(0, int(warehouse["inventory"].get(item, 0)) - int(warehouse["reserved"].get(item, 0)))

    def select_and_reserve(
        self,
        state: Dict[str, Any],
        target_node_id: str,
        requested: Dict[str, int],
        exclude_warehouses: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Select the best warehouse based on feasible route distance + inventory availability.
        Supports fallback to alternative warehouses or partial fulfillment if stock is low.
        Never produces negative inventory.
        """
        excluded = set(exclude_warehouses or [])
        cleaned_req = sanitize_supplies(requested)

        # Rank candidate warehouses by feasible route ETA to target
        candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        for wh in state["warehouses"]:
            if wh["id"] in excluded:
                continue
            route = calculate_shortest_route(
                state["nodes"], state["roads"], state["weather_zones"], wh["node_id"], target_node_id
            )
            eta_rank = route["eta_minutes"] if route["feasible"] else 9999.0
            candidates.append((eta_rank, wh, route))

        candidates.sort(key=lambda x: x[0])

        # 1. Try single warehouse that can 100% fulfill the order and has a feasible route
        for eta_rank, wh, route in candidates:
            if not route["feasible"]:
                continue
            if all(self.available_stock(wh, k) >= qty for k, qty in cleaned_req.items()):
                for k, qty in cleaned_req.items():
                    wh["reserved"][k] += qty
                log_agent_event(
                    state,
                    self.name,
                    f"Reserved 100% of supplies ({total_supply_units(cleaned_req)} units) from {wh['id']} ({wh['name']}).",
                    target_agent="Fleet Agent",
                    severity="info",
                )
                return {
                    "success": True,
                    "partial": False,
                    "primary_warehouse_id": wh["id"],
                    "allocations": {wh["id"]: dict(cleaned_req)},
                    "allocated_totals": dict(cleaned_req),
                    "unfulfilled": {k: 0 for k in SUPPLY_TYPES},
                }

        # 2. Fallback: combine available stock across reachable warehouses (or any warehouse if checking stock)
        allocations: Dict[str, Dict[str, int]] = {}
        allocated_totals = {k: 0 for k in SUPPLY_TYPES}
        remaining = dict(cleaned_req)
        primary_wh: Optional[str] = None

        for _, wh, route in candidates:
            if not route["feasible"]:
                continue
            wh_alloc = {k: 0 for k in SUPPLY_TYPES}
            took_any = False
            for k in SUPPLY_TYPES:
                need = remaining[k]
                if need <= 0:
                    continue
                avail = self.available_stock(wh, k)
                take = min(need, avail)
                if take > 0:
                    wh["reserved"][k] += take
                    wh_alloc[k] = take
                    allocated_totals[k] += take
                    remaining[k] -= take
                    took_any = True
            if took_any:
                allocations[wh["id"]] = wh_alloc
                if primary_wh is None:
                    primary_wh = wh["id"]

        total_alloc = total_supply_units(allocated_totals)
        total_req = total_supply_units(cleaned_req)
        is_partial = total_alloc < total_req

        if total_alloc == 0:
            log_agent_event(
                state,
                self.name,
                f"Supply shortage: no reachable warehouse holds requested items for {target_node_id}.",
                target_agent="Coordinator",
                severity="critical",
            )
            return {
                "success": False,
                "partial": False,
                "primary_warehouse_id": None,
                "allocations": {},
                "allocated_totals": allocated_totals,
                "unfulfilled": remaining,
            }

        wh_summary = ", ".join(allocations.keys())
        status_note = "Partial fulfillment" if is_partial else "Multi-warehouse fulfillment"
        log_agent_event(
            state,
            self.name,
            f"{status_note}: reserved {total_alloc}/{total_req} units across [{wh_summary}].",
            target_agent="Fleet Agent",
            severity="warning" if is_partial else "info",
        )
        return {
            "success": True,
            "partial": is_partial,
            "primary_warehouse_id": primary_wh,
            "allocations": allocations,
            "allocated_totals": allocated_totals,
            "unfulfilled": remaining,
        }

    def release_reservations(self, state: Dict[str, Any], allocations: Dict[str, Dict[str, int]]) -> None:
        """Release reserved supplies back to available inventory (e.g., cancelled mission)."""
        wh_map = {w["id"]: w for w in state["warehouses"]}
        for wh_id, items in allocations.items():
            wh = wh_map.get(wh_id)
            if not wh:
                continue
            for k, qty in items.items():
                wh["reserved"][k] = max(0, wh["reserved"][k] - int(qty))

    def finalize_delivery_deduction(self, state: Dict[str, Any], allocations: Dict[str, Dict[str, int]]) -> None:
        """Deduct delivered quantities from both inventory and reserved pools."""
        wh_map = {w["id"]: w for w in state["warehouses"]}
        for wh_id, items in allocations.items():
            wh = wh_map.get(wh_id)
            if not wh:
                continue
            for k, qty in items.items():
                q = int(qty)
                wh["reserved"][k] = max(0, wh["reserved"][k] - q)
                wh["inventory"][k] = max(0, wh["inventory"][k] - q)


class VehicleTrackingFleetAgent:
    """Monitors fleet vehicles, assigns capacity-matched vehicles, and handles breakdowns."""

    name = "Fleet Agent"

    def assign_vehicle(
        self,
        state: Dict[str, Any],
        warehouse_node_id: str,
        required_units: int,
        prefer_medical: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Select an available vehicle with sufficient capacity without conflicting assignments."""
        eligible = [
            v
            for v in state["vehicles"]
            if v["status"] == "Available"
            and v["assigned_order_id"] is None
            and v["max_capacity"] >= required_units
        ]
        if not eligible:
            log_agent_event(
                state,
                self.name,
                f"No available vehicle with >= {required_units} unit capacity found.",
                target_agent="Coordinator",
                severity="critical",
            )
            return None

        def vehicle_score(v: Dict[str, Any]) -> Tuple[int, float, int]:
            # Prefer vehicle already at the warehouse, then medical ambulance if critical, then tightest capacity fit
            at_wh = 0 if v["current_node"] == warehouse_node_id else 1
            med_pref = 0 if (prefer_medical and v["type"] == "Ambulance") else 1
            route = calculate_shortest_route(
                state["nodes"], state["roads"], state["weather_zones"], v["current_node"], warehouse_node_id
            )
            dist_penalty = route["eta_minutes"] if route["feasible"] else 9999.0
            return (at_wh, dist_penalty + med_pref * 2.0, v["max_capacity"])

        eligible.sort(key=vehicle_score)
        chosen = eligible[0]
        chosen["status"] = "Assigned"
        chosen["available_capacity"] = max(0, chosen["max_capacity"] - required_units)

        log_agent_event(
            state,
            self.name,
            f"Assigned {chosen['id']} ({chosen['name']}, cap {chosen['max_capacity']}) for {required_units} supply units.",
            target_agent="Route Agent",
            severity="info",
        )
        return chosen

    def release_vehicle(self, state: Dict[str, Any], vehicle_id: Optional[str], destination_node: Optional[str] = None) -> None:
        if not vehicle_id:
            return
        nodes_by_id = {n["id"]: n for n in state["nodes"]}
        for v in state["vehicles"]:
            if v["id"] == vehicle_id:
                v["status"] = "Available"
                v["assigned_order_id"] = None
                v["available_capacity"] = v["max_capacity"]
                v["eta_minutes"] = 0
                if destination_node and destination_node in nodes_by_id:
                    v["current_node"] = destination_node
                    v["lat"] = nodes_by_id[destination_node]["lat"]
                    v["lon"] = nodes_by_id[destination_node]["lon"]
                break

    def step_transit(self, state: Dict[str, Any], order: Dict[str, Any], step_fraction: float = 0.34) -> bool:
        """
        Move an In Transit vehicle forward along its planned route.
        Returns True if the vehicle has arrived at its destination.
        """
        nodes_by_id = {n["id"]: n for n in state["nodes"]}
        path = order.get("route_nodes", [])
        if not path:
            return False

        new_progress = min(1.0, float(order.get("progress", 0.0)) + step_fraction)
        order["progress"] = round(new_progress, 3)

        lat, lon, anchor_node, _ = interpolate_vehicle_position(nodes_by_id, path, new_progress)
        remaining_eta = round(order.get("eta_minutes", 0.0) * (1.0 - new_progress), 1)

        for v in state["vehicles"]:
            if v["id"] == order.get("assigned_vehicle_id"):
                v["lat"] = lat
                v["lon"] = lon
                v["current_node"] = anchor_node
                v["eta_minutes"] = remaining_eta
                if new_progress >= 1.0:
                    v["status"] = "Delivered"
                    v["eta_minutes"] = 0
                else:
                    v["status"] = "In Transit"
                break

        return new_progress >= 1.0


class IntelligentRoutePlanningAgent:
    """Calculates feasible delivery routes via Dijkstra's algorithm."""

    name = "Route Agent"

    def plan_route(
        self,
        state: Dict[str, Any],
        start_node: str,
        end_node: str,
    ) -> Dict[str, Any]:
        route = calculate_shortest_route(
            state["nodes"], state["roads"], state["weather_zones"], start_node, end_node
        )
        alts = find_alternative_routes(
            state["nodes"], state["roads"], state["weather_zones"], start_node, end_node, max_routes=3
        )
        route["alternatives"] = alts

        if route["feasible"]:
            log_agent_event(
                state,
                self.name,
                f"Calculated optimal Dijkstra route {' -> '.join(route['path_nodes'])} ({route['distance_km']} km, ETA {route['eta_minutes']} min).",
                target_agent="Safety Agent",
                severity="info",
            )
        else:
            log_agent_event(
                state,
                self.name,
                f"Route blocked: {route['reason']}",
                target_agent="Coordinator",
                severity="critical",
            )
        return route


class RiskAndSafetyAgent:
    """Validates proposed routes against weather hazards and blocked roads."""

    name = "Safety Agent"

    def validate_route(
        self,
        state: Dict[str, Any],
        route: Dict[str, Any],
        priority: str,
    ) -> Dict[str, Any]:
        if not route.get("feasible", False):
            log_agent_event(
                state,
                self.name,
                "Safety rejection: no feasible road path exists. Mission paused for operator intervention.",
                target_agent="Coordinator",
                severity="critical",
            )
            return {
                "safe_to_auto_dispatch": False,
                "requires_human_approval": True,
                "risk_level": "Critical",
                "reason": "No passable route available; human intervention required.",
                "recommended_route": None,
            }

        max_risk = route.get("max_risk", "Low")
        safer_alt = None
        for alt in route.get("alternatives", []):
            if RISK_RANK.get(alt["max_risk"], 1) < RISK_RANK.get(max_risk, 1):
                safer_alt = alt
                break

        if max_risk == "Critical":
            msg = f"High-risk route detected (weather risk: {max_risk}). Requesting operator approval."
            if safer_alt:
                msg += f" Safer alternative available via {' -> '.join(safer_alt['path_nodes'])} ({safer_alt['max_risk']} risk)."
            log_agent_event(state, self.name, msg, target_agent="Coordinator", severity="warning")
            return {
                "safe_to_auto_dispatch": False,
                "requires_human_approval": True,
                "risk_level": max_risk,
                "reason": msg,
                "recommended_route": safer_alt,
            }

        log_agent_event(
            state,
            self.name,
            f"Route validated ({max_risk} weather exposure, 0 blocked segments). Cleared for {priority} mission.",
            target_agent="Coordinator",
            severity="info",
        )
        return {
            "safe_to_auto_dispatch": True,
            "requires_human_approval": False,
            "risk_level": max_risk,
            "reason": f"Passed safety checks ({max_risk} risk).",
            "recommended_route": None,
        }


class SwarmCoordinatorAgent:
    """Central orchestration agent coordinating all 6 specialist agents and self-healing recovery."""

    name = "Coordinator"

    def __init__(self) -> None:
        self.weather_agent = WeatherIntelligenceAgent()
        self.demand_agent = EmergencyDemandAgent()
        self.supply_agent = SupplyManagementAgent()
        self.fleet_agent = VehicleTrackingFleetAgent()
        self.route_agent = IntelligentRoutePlanningAgent()
        self.safety_agent = RiskAndSafetyAgent()

    def _next_order_id(self, state: Dict[str, Any]) -> str:
        existing_nums = []
        for o in state.get("orders", []):
            if o["id"].startswith("ORD-"):
                try:
                    existing_nums.append(int(o["id"].split("-")[1]))
                except ValueError:
                    pass
        nxt = max(existing_nums, default=1000) + 1
        return f"ORD-{nxt}"

    def _is_duplicate_active_order(
        self,
        state: Dict[str, Any],
        target_node: str,
        supplies: Dict[str, int],
        requester: str,
    ) -> Optional[Dict[str, Any]]:
        """Prevent duplicate active relief orders with identical target, requester, and supplies."""
        for o in state.get("orders", []):
            if o["status"] in ("Delivered", "Cancelled"):
                continue
            if (
                o["target_node"] == target_node
                and o["requester"].strip().lower() == requester.strip().lower()
                and o["requested_supplies"] == supplies
            ):
                return o
        return None

    def process_emergency_request(
        self,
        state: Dict[str, Any],
        requester: str,
        target_node: str,
        disaster_type: str,
        supplies: Dict[str, int],
        medical_urgency_hint: int = 65,
        waiting_minutes: int = 10,
        notes: str = "",
        order_id: Optional[str] = None,
        auto_dispatch: bool = True,
    ) -> Dict[str, Any]:
        """Run the full autonomous workflow from emergency request to route & dispatch."""
        state["active_agents"] = set()
        state["recent_comms"] = []

        cleaned_supplies = sanitize_supplies(supplies)
        total_units = total_supply_units(cleaned_supplies)
        if total_units <= 0:
            raise ValueError("At least one supply item with quantity > 0 must be requested.")

        dup = self._is_duplicate_active_order(state, target_node, cleaned_supplies, requester)
        if dup is not None:
            log_agent_event(
                state,
                self.name,
                f"Duplicate request blocked: active order {dup['id']} already covers {requester} at {target_node}.",
                target_agent="Demand Agent",
                severity="warning",
            )
            return {"duplicate": True, "order": dup}

        oid = order_id or self._next_order_id(state)
        node = next((n for n in state["nodes"] if n["id"] == target_node), None)
        loc_name = node["name"] if node else target_node

        log_agent_event(
            state,
            self.name,
            f"Received emergency request {oid} from {requester} ({loc_name}) for {total_units} supply units.",
            target_agent="Demand Agent",
            severity="info",
        )

        # Step 1: Demand prioritization
        prio = self.demand_agent.calculate_priority(
            state,
            target_node_id=target_node,
            disaster_type=disaster_type,
            supplies=cleaned_supplies,
            medical_urgency_hint=medical_urgency_hint,
            waiting_minutes=waiting_minutes,
        )
        log_agent_event(
            state,
            self.demand_agent.name,
            f"{oid} classified as {prio['priority']} ({prio['priority_score']}/100). {prio['explanation']}",
            target_agent="Supply Agent",
            severity="critical" if prio["priority"] == "Critical" else "info",
        )

        # Step 2: Supply allocation
        alloc = self.supply_agent.select_and_reserve(state, target_node, cleaned_supplies)
        allocated_units = total_supply_units(alloc["allocated_totals"])

        # Step 3: Fleet assignment
        vehicle = None
        if alloc["success"] and alloc["primary_warehouse_id"]:
            wh_node = next(
                w["node_id"] for w in state["warehouses"] if w["id"] == alloc["primary_warehouse_id"]
            )
            prefer_med = prio["priority"] == "Critical" or cleaned_supplies.get("medical_kits", 0) > 0
            vehicle = self.fleet_agent.assign_vehicle(
                state, warehouse_node_id=wh_node, required_units=allocated_units, prefer_medical=prefer_med
            )
            if vehicle:
                vehicle["assigned_order_id"] = oid

        # Step 4: Route planning
        route: Dict[str, Any] = {
            "feasible": False,
            "path_nodes": [],
            "road_ids": [],
            "road_names": [],
            "distance_km": 0.0,
            "eta_minutes": 0.0,
            "max_risk": "High",
            "alternatives": [],
            "reason": "Awaiting warehouse/vehicle assignment.",
        }
        if alloc["primary_warehouse_id"] and vehicle:
            wh_node = next(
                w["node_id"] for w in state["warehouses"] if w["id"] == alloc["primary_warehouse_id"]
            )
            route = self.route_agent.plan_route(state, wh_node, target_node)

        # Step 5: Safety validation
        safety = self.safety_agent.validate_route(state, route, prio["priority"])

        # Step 6: Determine initial order lifecycle status
        if not alloc["success"]:
            status = "Blocked"
        elif not vehicle:
            status = "Allocated"
        elif not route["feasible"]:
            status = "Blocked"
        elif safety["requires_human_approval"]:
            status = "Awaiting Approval"
        elif auto_dispatch:
            status = "In Transit"
            vehicle["status"] = "In Transit"
            vehicle["eta_minutes"] = route["eta_minutes"]
        else:
            status = "Approved"

        if alloc["partial"] and status in ("In Transit", "Approved"):
            status_note = "Partially Fulfilled - In Transit"
        else:
            status_note = status

        order = {
            "id": oid,
            "requester": requester,
            "target_node": target_node,
            "location_name": loc_name,
            "disaster_type": disaster_type,
            "requested_supplies": cleaned_supplies,
            "allocated_supplies": alloc["allocated_totals"],
            "allocations_by_warehouse": alloc["allocations"],
            "partial_fulfillment": alloc["partial"],
            "priority": prio["priority"],
            "priority_score": prio["priority_score"],
            "priority_breakdown": prio["breakdown"],
            "priority_explanation": prio["explanation"],
            "waiting_minutes": waiting_minutes,
            "assigned_warehouse_id": alloc["primary_warehouse_id"],
            "assigned_vehicle_id": vehicle["id"] if vehicle else None,
            "route_nodes": route["path_nodes"],
            "route_road_ids": route["road_ids"],
            "route_road_names": route["road_names"],
            "distance_km": route["distance_km"],
            "eta_minutes": route["eta_minutes"],
            "baseline_static_eta": route["eta_minutes"],
            "route_risk": safety["risk_level"],
            "alternatives": route.get("alternatives", []),
            "status": status,
            "status_note": status_note,
            "progress": 0.15 if status == "In Transit" else 0.0,
            "replanned_count": 0,
            "requires_human_approval": safety["requires_human_approval"],
            "safety_reason": safety["reason"],
            "notes": notes,
            "created_at": now_timestamp(),
        }

        if status == "In Transit" and vehicle:
            nodes_by_id = {n["id"]: n for n in state["nodes"]}
            lat, lon, anchor, _ = interpolate_vehicle_position(nodes_by_id, order["route_nodes"], order["progress"])
            vehicle["lat"] = lat
            vehicle["lon"] = lon
            vehicle["current_node"] = anchor

        state["orders"].append(order)

        log_agent_event(
            state,
            self.name,
            f"Order {oid} created with status '{status}' ({prio['priority']} priority, ETA {route['eta_minutes']} min).",
            target_agent="Coordinator",
            severity="info" if status == "In Transit" else "warning",
        )
        return {"duplicate": False, "order": order}

    def approve_order(self, state: Dict[str, Any], order_id: str) -> bool:
        """Operator approves an Awaiting Approval or Approved order and dispatches it."""
        order = next((o for o in state["orders"] if o["id"] == order_id), None)
        if not order:
            return False
        if not order["route_nodes"]:
            return False

        order["requires_human_approval"] = False
        order["status"] = "In Transit"
        order["status_note"] = "Operator Approved - In Transit"
        if order["progress"] == 0.0:
            order["progress"] = 0.15

        for v in state["vehicles"]:
            if v["id"] == order["assigned_vehicle_id"]:
                v["status"] = "In Transit"
                v["eta_minutes"] = order["eta_minutes"]

        log_agent_event(
            state,
            self.name,
            f"Operator approved high-risk mission {order_id}. Vehicle {order['assigned_vehicle_id']} dispatched.",
            target_agent="Fleet Agent",
            severity="info",
        )
        return True

    def pause_order(self, state: Dict[str, Any], order_id: str, reason: str = "Operator paused mission") -> bool:
        order = next((o for o in state["orders"] if o["id"] == order_id), None)
        if not order or order["status"] in ("Delivered", "Cancelled"):
            return False
        order["status"] = "Paused"
        order["status_note"] = reason
        log_agent_event(
            state,
            self.name,
            f"Mission {order_id} paused: {reason}.",
            target_agent="Fleet Agent",
            severity="warning",
        )
        return True

    def resume_order(self, state: Dict[str, Any], order_id: str) -> bool:
        order = next((o for o in state["orders"] if o["id"] == order_id), None)
        if not order or order["status"] not in ("Paused", "Blocked"):
            return False
        start_node = order["route_nodes"][0] if order["route_nodes"] else (order["assigned_warehouse_id"] or "W01")
        for v in state["vehicles"]:
            if v["id"] == order["assigned_vehicle_id"]:
                start_node = v["current_node"]
                break
        route = self.route_agent.plan_route(state, start_node, order["target_node"])
        if not route["feasible"]:
            order["status"] = "Blocked"
            order["status_note"] = route["reason"]
            return False
        order["route_nodes"] = route["path_nodes"]
        order["route_road_ids"] = route["road_ids"]
        order["route_road_names"] = route["road_names"]
        order["distance_km"] = route["distance_km"]
        order["eta_minutes"] = route["eta_minutes"]
        order["status"] = "In Transit"
        order["status_note"] = "Resumed - In Transit"
        log_agent_event(
            state,
            self.name,
            f"Mission {order_id} resumed via {' -> '.join(route['path_nodes'])}.",
            target_agent="Fleet Agent",
            severity="info",
        )
        return True

    def advance_simulation_step(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Advance all active missions by one simulation tick:
        - Check for newly blocked roads on active routes and auto-reroute (Self-Healing Scenario A)
        - Advance vehicle movement
        - Complete deliveries, deduct inventory, release vehicles
        - Increment waiting time for queued/blocked orders
        """
        state["sim_tick"] = state.get("sim_tick", 0) + 1
        state["active_agents"] = set()
        state["recent_comms"] = []

        delivered_ids: List[str] = []
        rerouted_ids: List[str] = []

        # Sort active orders by priority score descending
        active_orders = sorted(
            [o for o in state["orders"] if o["status"] == "In Transit"],
            key=lambda o: o["priority_score"],
            reverse=True,
        )

        for order in active_orders:
            # Self-healing check: did a road on this order's route become blocked?
            blocked_road = route_uses_blocked_road(order["route_road_ids"], state["roads"])
            if blocked_road:
                ok = self._reroute_order_from_current_position(state, order, blocked_road["name"])
                if ok:
                    rerouted_ids.append(order["id"])
                else:
                    continue

            arrived = self.fleet_agent.step_transit(state, order, step_fraction=0.35)
            if arrived:
                self._complete_delivery(state, order)
                delivered_ids.append(order["id"])

        # Gradually boost waiting-time priority on pending/blocked orders so remote requests aren't starved
        for order in state["orders"]:
            if order["status"] in ("Blocked", "Awaiting Approval", "Allocated", "Paused"):
                order["waiting_minutes"] = order.get("waiting_minutes", 10) + 10
                updated = self.demand_agent.calculate_priority(
                    state,
                    target_node_id=order["target_node"],
                    disaster_type=order["disaster_type"],
                    supplies=order["requested_supplies"],
                    medical_urgency_hint=order["priority_breakdown"]["medical_urgency"],
                    waiting_minutes=order["waiting_minutes"],
                )
                order["priority_score"] = updated["priority_score"]
                order["priority"] = updated["priority"]
                order["priority_breakdown"] = updated["breakdown"]
                order["priority_explanation"] = updated["explanation"]

        return {"tick": state["sim_tick"], "delivered": delivered_ids, "rerouted": rerouted_ids}

    def _complete_delivery(self, state: Dict[str, Any], order: Dict[str, Any]) -> None:
        order["status"] = "Delivered"
        order["status_note"] = "Delivered"
        order["progress"] = 1.0
        self.supply_agent.finalize_delivery_deduction(state, order["allocations_by_warehouse"])
        self.fleet_agent.release_vehicle(state, order["assigned_vehicle_id"], destination_node=order["target_node"])
        log_agent_event(
            state,
            self.name,
            f"Mission {order['id']} DELIVERED to {order['location_name']}. Inventory deducted and vehicle {order['assigned_vehicle_id']} released.",
            target_agent="Supply Agent",
            severity="info",
        )

    def _reroute_order_from_current_position(
        self,
        state: Dict[str, Any],
        order: Dict[str, Any],
        disruption_reason: str,
    ) -> bool:
        """Recalculate route from vehicle's current simulated node when a road closes."""
        vehicle = next((v for v in state["vehicles"] if v["id"] == order.get("assigned_vehicle_id")), None)
        current_node = vehicle["current_node"] if vehicle else (order["assigned_warehouse_id"] or "W01")

        order["status"] = "Replanning"
        new_route = self.route_agent.plan_route(state, current_node, order["target_node"])
        if not new_route["feasible"]:
            order["status"] = "Blocked"
            order["status_note"] = f"No feasible detour after closure of {disruption_reason}"
            if vehicle:
                vehicle["status"] = "Assigned"
            log_agent_event(
                state,
                self.name,
                f"Mission {order['id']} paused (Blocked): no passable route from {current_node} to {order['target_node']}. Operator alerted.",
                target_agent="Coordinator",
                severity="critical",
            )
            return False

        safety = self.safety_agent.validate_route(state, new_route, order["priority"])
        order["route_nodes"] = new_route["path_nodes"]
        order["route_road_ids"] = new_route["road_ids"]
        order["route_road_names"] = new_route["road_names"]
        order["distance_km"] = new_route["distance_km"]
        order["eta_minutes"] = new_route["eta_minutes"]
        order["route_risk"] = safety["risk_level"]
        order["alternatives"] = new_route.get("alternatives", [])
        order["progress"] = 0.05  # Fresh progress along new detour from current_node
        order["replanned_count"] = order.get("replanned_count", 0) + 1
        state["metrics"]["replanned_missions"] = state["metrics"].get("replanned_missions", 0) + 1

        if safety["requires_human_approval"]:
            order["status"] = "Awaiting Approval"
            order["requires_human_approval"] = True
            order["status_note"] = f"Detour requires approval ({safety['risk_level']} risk)"
        else:
            order["status"] = "In Transit"
            order["status_note"] = f"Rerouted around {disruption_reason}"
            if vehicle:
                vehicle["status"] = "In Transit"
                vehicle["eta_minutes"] = new_route["eta_minutes"]

        log_agent_event(
            state,
            self.name,
            f"SELF-HEALING REROUTE for {order['id']}: avoided {disruption_reason}. New path {' -> '.join(new_route['path_nodes'])} (ETA {new_route['eta_minutes']} min).",
            target_agent="Fleet Agent",
            severity="warning",
        )
        return True

    def handle_road_closure(self, state: Dict[str, Any], road_id: str) -> List[str]:
        """Scenario A: Block a road and autonomously reroute every impacted active mission."""
        state["active_agents"] = set()
        state["recent_comms"] = []

        road = next((r for r in state["roads"] if r["id"] == road_id), None)
        if not road:
            return []

        road["blocked"] = True
        road["flood_risk"] = "Critical"
        state["metrics"]["disruptions_detected"] = state["metrics"].get("disruptions_detected", 0) + 1

        log_agent_event(
            state,
            self.weather_agent.name,
            f"Road closure detected: {road['name']} ({road['from_node']} <-> {road['to_node']}) is flooded & impassable!",
            target_agent="Route Agent",
            severity="critical",
        )

        affected_orders: List[str] = []
        for order in state["orders"]:
            if order["status"] in ("In Transit", "Approved", "Awaiting Approval"):
                if road_id in order.get("route_road_ids", []):
                    affected_orders.append(order["id"])
                    # Static logistics baseline cannot auto-reroute: record delay penalty
                    state["metrics"]["static_blocked_delays"] = (
                        state["metrics"].get("static_blocked_delays", 0) + 1
                    )
                    self._reroute_order_from_current_position(state, order, road["name"])

        if not affected_orders:
            log_agent_event(
                state,
                self.route_agent.name,
                f"Removed {road['name']} from active Dijkstra graph; no active missions currently traverse it.",
                target_agent="Coordinator",
                severity="warning",
            )
        return affected_orders

    def handle_vehicle_breakdown(self, state: Dict[str, Any], vehicle_id: Optional[str] = None) -> Dict[str, Any]:
        """Scenario B: Simulate breakdown of an active vehicle and auto-assign a replacement."""
        state["active_agents"] = set()
        state["recent_comms"] = []

        target_v = None
        if vehicle_id:
            target_v = next((v for v in state["vehicles"] if v["id"] == vehicle_id), None)
        else:
            # Prefer simulating breakdown on the highest-priority active In Transit order
            in_transit_orders = sorted(
                [o for o in state["orders"] if o["status"] == "In Transit" and o.get("assigned_vehicle_id")],
                key=lambda o: o["priority_score"],
                reverse=True,
            )
            if in_transit_orders:
                vid = in_transit_orders[0]["assigned_vehicle_id"]
                target_v = next((v for v in state["vehicles"] if v["id"] == vid), None)
            if not target_v:
                target_v = next((v for v in state["vehicles"] if v["status"] == "In Transit"), None)
            if not target_v:
                target_v = next((v for v in state["vehicles"] if v["status"] == "Available"), None)

        if not target_v:
            return {"handled": False, "reason": "No operational vehicle available to simulate breakdown."}

        old_order_id = target_v.get("assigned_order_id")
        target_v["status"] = "Breakdown"
        target_v["assigned_order_id"] = None
        state["metrics"]["disruptions_detected"] = state["metrics"].get("disruptions_detected", 0) + 1

        log_agent_event(
            state,
            self.fleet_agent.name,
            f"ALERT: {target_v['id']} ({target_v['name']}) suffered mechanical breakdown at {target_v['current_node']}!",
            target_agent="Coordinator",
            severity="critical",
        )

        if not old_order_id:
            return {"handled": True, "vehicle_id": target_v["id"], "reassigned": False, "order_id": None}

        order = next((o for o in state["orders"] if o["id"] == old_order_id), None)
        if not order:
            return {"handled": True, "vehicle_id": target_v["id"], "reassigned": False, "order_id": None}

        order["status"] = "Replanning"
        needed_cap = total_supply_units(order["allocated_supplies"])
        replacement = self.fleet_agent.assign_vehicle(
            state,
            warehouse_node_id=target_v["current_node"],
            required_units=needed_cap,
            prefer_medical=(order["priority"] == "Critical"),
        )

        if not replacement:
            order["assigned_vehicle_id"] = None
            order["status"] = "Pending Replacement"
            order["status_note"] = f"Vehicle {target_v['id']} broke down; awaiting replacement vehicle"
            log_agent_event(
                state,
                self.name,
                f"No replacement vehicle with capacity >= {needed_cap} available. Order {order['id']} marked Pending Replacement.",
                target_agent="Coordinator",
                severity="critical",
            )
            return {"handled": True, "vehicle_id": target_v["id"], "reassigned": False, "order_id": order["id"]}

        # Transfer cargo and calculate route from replacement's location -> breakdown point -> target
        replacement["assigned_order_id"] = order["id"]
        replacement["status"] = "In Transit"
        order["assigned_vehicle_id"] = replacement["id"]
        new_route = self.route_agent.plan_route(state, replacement["current_node"], order["target_node"])
        if new_route["feasible"]:
            order["route_nodes"] = new_route["path_nodes"]
            order["route_road_ids"] = new_route["road_ids"]
            order["route_road_names"] = new_route["road_names"]
            order["distance_km"] = new_route["distance_km"]
            order["eta_minutes"] = round(new_route["eta_minutes"] + 5.0, 1)  # +5 min simulated transfer
            order["progress"] = 0.10
            order["status"] = "In Transit"
            order["status_note"] = f"Recovered via {replacement['id']} (cargo transferred)"
            order["replanned_count"] = order.get("replanned_count", 0) + 1
            state["metrics"]["replanned_missions"] = state["metrics"].get("replanned_missions", 0) + 1
            state["metrics"]["breakdowns_recovered"] = state["metrics"].get("breakdowns_recovered", 0) + 1
            log_agent_event(
                state,
                self.name,
                f"SELF-HEALING FLEET RECOVERY: Transferred {order['id']} cargo from {target_v['id']} to {replacement['id']}. Mission active (ETA {order['eta_minutes']} min).",
                target_agent="Route Agent",
                severity="warning",
            )
            return {
                "handled": True,
                "vehicle_id": target_v["id"],
                "replacement_id": replacement["id"],
                "reassigned": True,
                "order_id": order["id"],
            }

        order["status"] = "Blocked"
        order["status_note"] = "Replacement vehicle has no passable route"
        return {"handled": True, "vehicle_id": target_v["id"], "reassigned": False, "order_id": order["id"]}

    def handle_warehouse_shortage(
        self,
        state: Dict[str, Any],
        warehouse_id: str = "W01",
        item: str = "medical_kits",
    ) -> Dict[str, Any]:
        """
        Scenario C: Deplete an item in a primary warehouse, detect shortage,
        and fulfill a follow-up emergency order from alternative warehouses.
        """
        state["active_agents"] = set()
        state["recent_comms"] = []

        wh = next((w for w in state["warehouses"] if w["id"] == warehouse_id), None)
        if not wh:
            return {"success": False}

        # Deplete available (unreserved) stock of the chosen item
        wh["inventory"][item] = wh["reserved"][item]
        state["metrics"]["disruptions_detected"] = state["metrics"].get("disruptions_detected", 0) + 1

        log_agent_event(
            state,
            self.supply_agent.name,
            f"SHORTAGE ALERT: {wh['id']} ({wh['name']}) depleted of {SUPPLY_LABELS.get(item, item)}. Rerouting future allocations to alternate depots.",
            target_agent="Coordinator",
            severity="warning",
        )

        # Immediately test autonomous multi-warehouse sourcing for a shelter request needing that item
        test_supplies = {
            "medical_kits": 90 if item == "medical_kits" else 20,
            "water_bottles": 250,
            "food_packets": 150,
            "blankets": 40,
            "rescue_equipment": 0,
        }
        result = self.process_emergency_request(
            state,
            requester="Charminar Old City Shelter (Shortage Recovery)",
            target_node="S03",
            disaster_type="Flood",
            supplies=test_supplies,
            medical_urgency_hint=78,
            waiting_minutes=15,
            notes=f"Triggered during {wh['id']} {item} shortage test; routed to alternate warehouse.",
        )
        state["metrics"]["shortages_recovered"] = state["metrics"].get("shortages_recovered", 0) + 1
        return {"success": True, "warehouse_id": warehouse_id, "item": item, "order": result["order"]}
