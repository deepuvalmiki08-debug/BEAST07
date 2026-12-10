"""
RESCUESWARM AI — Autonomous Emergency Response & Supply Chain Logistics Swarm
Tagline: Every Second Counts. Every Resource Matters.

Main Streamlit Web Application.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from agents import SwarmCoordinatorAgent
from simulation import (
    advance_simulation,
    block_main_road,
    compute_dashboard_metrics,
    compute_static_vs_swarm_comparison,
    create_initial_state,
    generate_medical_emergency,
    simulate_isolated_zone,
    simulate_vehicle_breakdown,
    simulate_warehouse_shortage,
    trigger_cyclone,
    trigger_flood,
)
from utils import (
    ORDER_LIFECYCLE_STEPS,
    RISK_COLORS,
    SUPPLY_LABELS,
    SUPPLY_TYPES,
    compute_24h_prediction,
    parse_emergency_request_nl,
    sanitize_supplies,
    total_supply_units,
)


st.set_page_config(
    page_title="RescueSwarm AI — Disaster Command Center",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply dark navy tactical command-center styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #0F1D3A 0%, #060B16 55%, #04070F 100%);
            color: #F1F5F9;
        }
        .sim-banner {
            background: linear-gradient(90deg, rgba(245, 158, 11, 0.18), rgba(0, 180, 216, 0.14));
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 10px;
            padding: 8px 14px;
            margin-bottom: 14px;
            font-size: 0.88rem;
            color: #FDE68A;
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(15, 29, 58, 0.95), rgba(6, 15, 34, 0.96));
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 18px;
            padding: 36px 32px;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.45);
            margin-bottom: 22px;
        }
        .hero-tag {
            display: inline-block;
            background: rgba(0, 180, 216, 0.18);
            border: 1px solid rgba(56, 189, 248, 0.5);
            color: #38BDF8;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 12px;
        }
        .hero-title {
            font-size: 2.45rem;
            font-weight: 800;
            line-height: 1.15;
            background: linear-gradient(90deg, #F8FAFC, #38BDF8, #10B981);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 12px;
        }
        .hero-sub {
            font-size: 1.08rem;
            color: #CBD5E1;
            max-width: 780px;
            line-height: 1.55;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 14px;
            padding: 14px 16px;
            transition: transform 0.18s ease, border-color 0.18s ease;
            margin-bottom: 10px;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.65);
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #F8FAFC;
        }
        .agent-card {
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 12px;
            padding: 14px;
            height: 100%;
        }
        .log-item {
            background: rgba(15, 23, 42, 0.85);
            border-left: 4px solid #38BDF8;
            border-radius: 8px;
            padding: 9px 12px;
            margin-bottom: 8px;
            font-size: 0.86rem;
        }
        .log-critical { border-left-color: #EF4444; background: rgba(127, 29, 29, 0.22); }
        .log-warning { border-left-color: #F59E0B; background: rgba(120, 53, 15, 0.22); }
        .log-info { border-left-color: #10B981; }
        .badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
        }
        .badge-critical { background: rgba(239, 68, 68, 0.22); color: #FCA5A5; border: 1px solid #EF4444; }
        .badge-high { background: rgba(249, 115, 22, 0.22); color: #FDBA74; border: 1px solid #F97316; }
        .badge-medium { background: rgba(245, 158, 11, 0.22); color: #FDE68A; border: 1px solid #F59E0B; }
        .badge-low { background: rgba(16, 185, 129, 0.22); color: #6EE7B7; border: 1px solid #10B981; }
        .step-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 4px;
            margin-bottom: 4px;
        }
        .step-done { background: rgba(16, 185, 129, 0.22); color: #6EE7B7; border: 1px solid #10B981; }
        .step-active { background: rgba(0, 180, 216, 0.28); color: #7DD3FC; border: 1px solid #38BDF8; }
        .step-todo { background: rgba(51, 65, 85, 0.45); color: #94A3B8; border: 1px solid #475569; }
        .step-alert { background: rgba(239, 68, 68, 0.25); color: #FCA5A5; border: 1px solid #EF4444; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session() -> None:
    """Initialize Streamlit session state cleanly."""
    if "swarm_state" not in st.session_state:
        st.session_state["swarm_state"] = create_initial_state(allow_live_weather=True)
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Landing Page"
    if "user_role" not in st.session_state:
        st.session_state["user_role"] = "Emergency Response Operator"
    if "last_action_msg" not in st.session_state:
        st.session_state["last_action_msg"] = ""
    if "nl_parsed" not in st.session_state:
        st.session_state["nl_parsed"] = None


def build_folium_map(state: Dict[str, Any]) -> folium.Map:
    """Build interactive Folium map showing disaster zones, roads, routes, facilities, and vehicles."""
    center = [state["metadata"]["center_lat"], state["metadata"]["center_lon"]]
    m = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap")

    nodes_by_id = {n["id"]: n for n in state["nodes"]}

    # 1. Disaster / Weather Risk Zones
    for z in state["weather_zones"]:
        if not z.get("active"):
            continue
        cnode = nodes_by_id.get(z["center_node"])
        if not cnode:
            continue
        color = RISK_COLORS.get(z["risk_level"], "#F59E0B")
        folium.Circle(
            location=[cnode["lat"], cnode["lon"]],
            radius=z.get("radius_m", 1800),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.18,
            tooltip=f"{z['zone']} | {z['disaster_type']} ({z['risk_level']} Risk, {z['rainfall_mm_hr']} mm/hr)",
        ).add_to(m)

    # 2. Road Network (Blocked = red dashed; Passable = subtle cyan/slate)
    for road in state["roads"]:
        u = nodes_by_id.get(road["from_node"])
        v = nodes_by_id.get(road["to_node"])
        if not u or not v:
            continue
        if road.get("blocked"):
            folium.PolyLine(
                locations=[[u["lat"], u["lon"]], [v["lat"], v["lon"]]],
                color="#EF4444",
                weight=5,
                opacity=0.9,
                dash_array="8, 8",
                tooltip=f"BLOCKED: {road['name']} ({road['from_node']} <-> {road['to_node']})",
            ).add_to(m)
        else:
            folium.PolyLine(
                locations=[[u["lat"], u["lon"]], [v["lat"], v["lon"]]],
                color="#334155",
                weight=2.5,
                opacity=0.7,
                tooltip=f"{road['name']} ({road['distance_km']} km, risk: {road['flood_risk']})",
            ).add_to(m)

    # 3. Active Delivery Routes (Green feasible lines) & Primary Alternative Routes (Cyan dotted)
    for order in state["orders"]:
        if order["status"] in ("In Transit", "Approved", "Awaiting Approval") and len(order["route_nodes"]) >= 2:
            coords = [[nodes_by_id[nid]["lat"], nodes_by_id[nid]["lon"]] for nid in order["route_nodes"]]
            route_color = "#10B981" if order["status"] == "In Transit" else "#F59E0B"
            folium.PolyLine(
                locations=coords,
                color=route_color,
                weight=5.5,
                opacity=0.92,
                tooltip=(
                    f"Order {order['id']} ({order['priority']}) -> {order['location_name']} | "
                    f"Route: {' -> '.join(order['route_nodes'])} | ETA {order['eta_minutes']} min"
                ),
            ).add_to(m)

            # Show first backup alternative route if present
            alts = order.get("alternatives", [])
            if len(alts) > 1:
                alt_coords = [[nodes_by_id[nid]["lat"], nodes_by_id[nid]["lon"]] for nid in alts[1]["path_nodes"]]
                folium.PolyLine(
                    locations=alt_coords,
                    color="#38BDF8",
                    weight=2.5,
                    opacity=0.6,
                    dash_array="4, 6",
                    tooltip=f"Backup Route for {order['id']}: {' -> '.join(alts[1]['path_nodes'])}",
                ).add_to(m)

    # 4. Nodes (Warehouses, Hospitals, Shelters, Junctions)
    wh_by_node = {w["node_id"]: w for w in state["warehouses"]}
    for node in state["nodes"]:
        ntype = node["type"]
        if ntype == "warehouse":
            wh = wh_by_node.get(node["id"])
            stock_txt = ""
            if wh:
                stock_txt = (
                    f"<br>Medical: {wh['inventory']['medical_kits'] - wh['reserved']['medical_kits']}"
                    f" | Water: {wh['inventory']['water_bottles'] - wh['reserved']['water_bottles']}"
                    f" | Food: {wh['inventory']['food_packets'] - wh['reserved']['food_packets']}"
                )
            icon = folium.Icon(color="blue", icon="home", prefix="fa")
            popup_html = f"<b>{node['id']}: {node['name']}</b><br>Warehouse{stock_txt}"
        elif ntype == "hospital":
            icon = folium.Icon(color="red", icon="plus-square", prefix="fa")
            popup_html = f"<b>{node['id']}: {node['name']}</b><br>Hospital (Pop: {node['population_affected']})"
        elif ntype == "shelter":
            icon = folium.Icon(color="orange", icon="users", prefix="fa")
            popup_html = f"<b>{node['id']}: {node['name']}</b><br>Relief Shelter (Pop: {node['population_affected']})"
        else:
            icon = folium.Icon(color="gray", icon="road", prefix="fa")
            popup_html = f"<b>{node['id']}: {node['name']}</b><br>Road Junction"

        folium.Marker(
            location=[node["lat"], node["lon"]],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{node['id']} - {node['name']}",
            icon=icon,
        ).add_to(m)

    # 5. Vehicles
    for v in state["vehicles"]:
        v_color = (
            "green"
            if v["status"] == "In Transit"
            else "darkred"
            if v["status"] == "Breakdown"
            else "cadetblue"
            if v["status"] == "Available"
            else "purple"
        )
        folium.Marker(
            location=[v["lat"], v["lon"]],
            tooltip=f"{v['id']} ({v['type']}) — {v['status']} | Order: {v['assigned_order_id'] or 'None'} | ETA: {v['eta_minutes']} min",
            icon=folium.Icon(color=v_color, icon="truck", prefix="fa"),
        ).add_to(m)

    return m


def build_offline_network_map(state: Dict[str, Any]) -> go.Figure:
    """Plotly tactical network map fallback for completely offline demonstrations."""
    nodes_by_id = {n["id"]: n for n in state["nodes"]}
    fig = go.Figure()

    # Passable roads
    for road in state["roads"]:
        u = nodes_by_id[road["from_node"]]
        v = nodes_by_id[road["to_node"]]
        is_blocked = road.get("blocked", False)
        fig.add_trace(
            go.Scatter(
                x=[u["lon"], v["lon"]],
                y=[u["lat"], v["lat"]],
                mode="lines",
                line=dict(
                    color="#EF4444" if is_blocked else "#475569",
                    width=3.5 if is_blocked else 1.8,
                    dash="dash" if is_blocked else "solid",
                ),
                hoverinfo="text",
                text=f"{'BLOCKED: ' if is_blocked else ''}{road['name']} ({road['distance_km']} km)",
                showlegend=False,
            )
        )

    # Active routes
    for order in state["orders"]:
        if order["status"] in ("In Transit", "Approved", "Awaiting Approval") and len(order["route_nodes"]) >= 2:
            lons = [nodes_by_id[nid]["lon"] for nid in order["route_nodes"]]
            lats = [nodes_by_id[nid]["lat"] for nid in order["route_nodes"]]
            fig.add_trace(
                go.Scatter(
                    x=lons,
                    y=lats,
                    mode="lines",
                    line=dict(color="#10B981" if order["status"] == "In Transit" else "#F59E0B", width=5),
                    name=f"Route {order['id']}",
                    hoverinfo="text",
                    text=f"{order['id']}: {' -> '.join(order['route_nodes'])} ({order['eta_minutes']} min)",
                )
            )

    # Nodes grouped by type
    type_style = {
        "warehouse": ("#3B82F6", "square", "Warehouses"),
        "hospital": ("#EF4444", "cross", "Hospitals"),
        "shelter": ("#F59E0B", "triangle-up", "Shelters"),
        "junction": ("#94A3B8", "circle", "Junctions"),
    }
    for ntype, (color, symbol, label) in type_style.items():
        subset = [n for n in state["nodes"] if n["type"] == ntype]
        if subset:
            fig.add_trace(
                go.Scatter(
                    x=[n["lon"] for n in subset],
                    y=[n["lat"] for n in subset],
                    mode="markers+text",
                    marker=dict(size=14, color=color, symbol=symbol, line=dict(width=1.5, color="#F8FAFC")),
                    text=[n["id"] for n in subset],
                    textposition="top center",
                    hovertext=[f"{n['id']}: {n['name']} ({n['zone']})" for n in subset],
                    hoverinfo="text",
                    name=label,
                )
            )

    # Vehicles
    fig.add_trace(
        go.Scatter(
            x=[v["lon"] for v in state["vehicles"]],
            y=[v["lat"] for v in state["vehicles"]],
            mode="markers+text",
            marker=dict(
                size=13,
                color=[
                    "#10B981" if v["status"] == "In Transit" else "#EF4444" if v["status"] == "Breakdown" else "#38BDF8"
                    for v in state["vehicles"]
                ],
                symbol="diamond",
                line=dict(width=1.5, color="#0F172A"),
            ),
            text=[v["id"] for v in state["vehicles"]],
            textposition="bottom center",
            hovertext=[f"{v['id']} ({v['type']}): {v['status']} | Order {v['assigned_order_id'] or 'None'}" for v in state["vehicles"]],
            hoverinfo="text",
            name="Fleet Vehicles",
        )
    )

    fig.update_layout(
        title="Offline Tactical Hyderabad Road & Relief Network",
        paper_bgcolor="#0B132B",
        plot_bgcolor="#060B16",
        font=dict(color="#E2E8F0"),
        height=470,
        margin=dict(l=12, r=12, t=42, b=12),
        xaxis=dict(title="Longitude", gridcolor="#1E293B"),
        yaxis=dict(title="Latitude", gridcolor="#1E293B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_swarm_network_figure(state: Dict[str, Any]) -> go.Figure:
    """Visual representation of the 7-Agent Swarm highlighting active agents and communications."""
    positions = {
        "Coordinator": (0.0, 0.0),
        "Weather Agent": (-1.0, 0.75),
        "Demand Agent": (0.0, 1.0),
        "Supply Agent": (1.0, 0.75),
        "Fleet Agent": (1.0, -0.75),
        "Route Agent": (0.0, -1.0),
        "Safety Agent": (-1.0, -0.75),
    }
    active_set = state.get("active_agents", set())
    if isinstance(active_set, list):
        active_set = set(active_set)

    fig = go.Figure()

    # Baseline collaboration spokes
    base_links = [
        ("Weather Agent", "Coordinator"),
        ("Demand Agent", "Coordinator"),
        ("Supply Agent", "Coordinator"),
        ("Fleet Agent", "Coordinator"),
        ("Route Agent", "Coordinator"),
        ("Safety Agent", "Coordinator"),
        ("Demand Agent", "Supply Agent"),
        ("Supply Agent", "Fleet Agent"),
        ("Fleet Agent", "Route Agent"),
        ("Route Agent", "Safety Agent"),
    ]
    recent_pairs = {(a, b) for a, b, _ in state.get("recent_comms", [])}

    for u, v in base_links:
        is_hot = (u, v) in recent_pairs or (v, u) in recent_pairs
        fig.add_trace(
            go.Scatter(
                x=[positions[u][0], positions[v][0]],
                y=[positions[u][1], positions[v][1]],
                mode="lines",
                line=dict(color="#38BDF8" if is_hot else "#334155", width=3.2 if is_hot else 1.2),
                hoverinfo="none",
                showlegend=False,
            )
        )

    xs, ys, colors, sizes, labels = [], [], [], [], []
    for agent_name, (x, y) in positions.items():
        xs.append(x)
        ys.append(y)
        is_active = agent_name in active_set
        if agent_name == "Coordinator":
            colors.append("#00B4D8" if is_active else "#0284C7")
            sizes.append(36)
        else:
            colors.append("#10B981" if is_active else "#1E293B")
            sizes.append(28 if is_active else 24)
        labels.append(agent_name)

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=sizes, color=colors, line=dict(width=2, color="#38BDF8")),
            text=labels,
            textposition="top center",
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.update_layout(
        paper_bgcolor="#0B132B",
        plot_bgcolor="#060B16",
        font=dict(color="#E2E8F0", size=11),
        height=310,
        margin=dict(l=15, r=15, t=15, b=15),
        xaxis=dict(visible=False, range=[-1.45, 1.45]),
        yaxis=dict(visible=False, range=[-1.35, 1.35]),
    )
    return fig


def render_kpi_grid(metrics: Dict[str, Any]) -> None:
    """Render the 9 live calculated KPI cards."""
    cards = [
        ("Active Disasters", metrics["active_disasters"], "#EF4444"),
        ("Est. Affected Pop.", f"{metrics['affected_population']:,}", "#F59E0B"),
        ("Critical Requests", metrics["critical_requests"], "#EF4444"),
        ("Available Warehouses", metrics["available_warehouses"], "#38BDF8"),
        ("Available Vehicles", metrics["available_vehicles"], "#10B981"),
        ("Active Missions", metrics["active_missions"], "#00B4D8"),
        ("Completed Deliveries", metrics["completed_deliveries"], "#10B981"),
        ("Auto-Replanned", metrics["replanned_missions"], "#F59E0B"),
        ("Supplies Delivered", f"{metrics['supplies_delivered']:,}", "#10B981"),
    ]
    row1 = st.columns(5)
    for col, (label, val, accent) in zip(row1, cards[:5]):
        col.markdown(
            f"<div class='kpi-card' style='border-top:3px solid {accent};'>"
            f"<div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{val}</div></div>",
            unsafe_allow_html=True,
        )
    row2 = st.columns(4)
    for col, (label, val, accent) in zip(row2, cards[5:]):
        col.markdown(
            f"<div class='kpi-card' style='border-top:3px solid {accent};'>"
            f"<div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{val}</div></div>",
            unsafe_allow_html=True,
        )


def render_order_lifecycle(order: Dict[str, Any]) -> None:
    """Render visual lifecycle progress pills for an order."""
    status = order["status"]
    stage_index = {
        "Requested": 0,
        "Prioritized": 1,
        "Allocated": 2,
        "Awaiting Approval": 2,
        "Approved": 3,
        "Dispatched": 4,
        "In Transit": 5,
        "Replanning": 5,
        "Delivered": 6,
    }.get(status, 1)

    pills: List[str] = []
    for idx, step in enumerate(ORDER_LIFECYCLE_STEPS):
        if status in ("Blocked", "Pending Replacement", "Paused") and idx == stage_index + 1:
            pills.append(f"<span class='step-pill step-alert'>{status}</span>")
            break
        if idx < stage_index or status == "Delivered":
            pills.append(f"<span class='step-pill step-done'>✓ {step}</span>")
        elif idx == stage_index:
            pills.append(f"<span class='step-pill step-active'>● {step}</span>")
        else:
            pills.append(f"<span class='step-pill step-todo'>{step}</span>")

    if order.get("partial_fulfillment"):
        pills.append("<span class='step-pill step-alert'>Partially Fulfilled</span>")
    if order.get("replanned_count", 0) > 0:
        pills.append(f"<span class='step-pill step-active'>Self-Healed ×{order['replanned_count']}</span>")

    st.markdown("".join(pills), unsafe_allow_html=True)


def render_landing_page(state: Dict[str, Any]) -> None:
    """Render Landing Page with hero CTA buttons and 7-agent overview."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-tag">RESCUESWARM AI • AUTONOMOUS RELIEF LOGISTICS SWARM</div>
            <div class="hero-title">When Disaster Strikes, Intelligence Responds.</div>
            <p class="hero-sub">
                An autonomous network of intelligent AI agents coordinating emergency supplies,
                rescue vehicles and safer delivery routes in real time.
                <br><br>
                <b>Every Second Counts. Every Resource Matters.</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, _ = st.columns([1.2, 1.2, 1.3, 1.3])
    if c1.button("🚀 Launch Command Center", use_container_width=True, type="primary"):
        st.session_state["active_page"] = "Emergency Command Center"
        st.rerun()
    if c2.button("🆘 Report Emergency", use_container_width=True):
        st.session_state["active_page"] = "Report Emergency"
        st.rerun()
    if c3.button("🧪 Start Disaster Simulation", use_container_width=True):
        st.session_state["active_page"] = "Disaster Simulation Lab"
        st.rerun()

    st.markdown("### Live Hyderabad Flood Simulation Snapshot")
    render_kpi_grid(compute_dashboard_metrics(state))

    st.markdown("### 7-Agent Collaborative Intelligence Architecture")
    agents_info = [
        ("1. Weather Intelligence", "Monitors Open-Meteo / simulated weather and classifies zone flood & cyclone risk."),
        ("2. Emergency Demand", "Scores requests with an explainable 5-factor formula (medical, severity, vulnerability, stock, wait)."),
        ("3. Supply Management", "Selects optimal warehouses, prevents negative stock, and falls back to alternate depots."),
        ("4. Vehicle & Fleet", "Matches vehicle capacity, tracks live route movement, and swaps broken-down vehicles."),
        ("5. Route Planning", "Computes lowest-cost Dijkstra routes on NetworkX and never routes through blocked roads."),
        ("6. Risk & Safety", "Validates route exposure and pauses high-risk missions for human operator approval."),
        ("7. Swarm Coordinator", "Orchestrates all agents, drives self-healing recovery, and logs every decision."),
    ]
    cols = st.columns(4)
    for i, (title, desc) in enumerate(agents_info):
        with cols[i % 4]:
            st.markdown(
                f"<div class='agent-card'><b style='color:#38BDF8;'>{title}</b><br>"
                f"<span style='font-size:0.86rem;color:#CBD5E1;'>{desc}</span></div>",
                unsafe_allow_html=True,
            )
            st.write("")


def render_command_center(state: Dict[str, Any]) -> None:
    """Render Command Center: KPIs, Interactive Disaster Map, Live Swarm Activity, Mission Controls."""
    st.subheader("🚨 Emergency Command Center")
    metrics = compute_dashboard_metrics(state)
    render_kpi_grid(metrics)

    weather_feed = state.get("weather_feed", {})
    st.caption(
        f"🌦️ Weather Feed: **{weather_feed.get('source', 'Simulated')}** — "
        f"{weather_feed.get('summary', '')} | Simulation Tick: **#{state.get('sim_tick', 0)}**"
    )

    map_col, swarm_col = st.columns([1.65, 1.0])

    with map_col:
        header_c1, header_c2 = st.columns([2, 1])
        header_c1.markdown("#### 🗺️ Interactive Disaster & Logistics Map (Hyderabad)")
        use_offline_map = header_c2.toggle("Offline Tactical Map", value=False, key="offline_map_toggle")

        if use_offline_map:
            st.plotly_chart(build_offline_network_map(state), use_container_width=True)
        else:
            try:
                fmap = build_folium_map(state)
                st_folium(fmap, height=460, use_container_width=True, returned_objects=[])
            except Exception:
                st.warning("Map tile renderer unavailable; showing offline tactical network map.")
                st.plotly_chart(build_offline_network_map(state), use_container_width=True)

        # Quick Demo Action Bar directly beneath the map
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("🚧 Block Main Road", use_container_width=True, type="primary"):
            st.session_state["last_action_msg"] = block_main_road(state)
            st.rerun()
        if b2.button("⏩ Advance Simulation", use_container_width=True):
            st.session_state["last_action_msg"] = advance_simulation(state)
            st.rerun()
        if b3.button("🚑 Medical Surge", use_container_width=True):
            st.session_state["last_action_msg"] = generate_medical_emergency(state)
            st.rerun()
        if b4.button("🔄 Reset Demo", use_container_width=True):
            st.session_state["swarm_state"] = create_initial_state(
                allow_live_weather=state.get("allow_live_weather", True)
            )
            st.session_state["last_action_msg"] = "Simulation reset to baseline Hyderabad flood scenario."
            st.rerun()

    with swarm_col:
        st.markdown("#### 🤖 Live AI Swarm Network")
        st.plotly_chart(build_swarm_network_figure(state), use_container_width=True)

        st.markdown("#### 📡 Live Agent Activity Log")
        log_container = st.container(height=245)
        with log_container:
            for entry in state["agent_logs"][:25]:
                sev = entry.get("severity", "info")
                css_cls = f"log-{sev}" if sev in ("critical", "warning", "info") else "log-info"
                st.markdown(
                    f"<div class='log-item {css_cls}'>"
                    f"<span style='color:#94A3B8;'>[{entry['time']}]</span> "
                    f"<b style='color:#38BDF8;'>{entry['agent']}</b> → "
                    f"<span style='color:#CBD5E1;'>{entry['target_agent']}</span><br>"
                    f"{entry['message']}</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("#### 📋 Active & Pending Relief Missions")
    coordinator = SwarmCoordinatorAgent()
    role = st.session_state["user_role"]
    can_control = role in ("Emergency Response Operator", "Administrator")

    for order in sorted(state["orders"], key=lambda o: o["priority_score"], reverse=True):
        with st.expander(
            f"{order['id']} | {order['location_name']} | Priority: {order['priority']} ({order['priority_score']}) | Status: {order['status']}",
            expanded=(order["status"] in ("Awaiting Approval", "Blocked", "In Transit")),
        ):
            render_order_lifecycle(order)
            col_a, col_b, col_c = st.columns([2, 1.2, 1.2])
            with col_a:
                req_str = ", ".join(
                    f"{SUPPLY_LABELS[k]}: {v}" for k, v in order["allocated_supplies"].items() if v > 0
                )
                st.write(f"**Allocated Supplies:** {req_str or 'Pending'}")
                st.write(f"**Route:** {' → '.join(order['route_nodes']) if order['route_nodes'] else 'No feasible route'}")
                st.caption(f"Explainable Priority: {order['priority_explanation']}")
            with col_b:
                st.write(f"**Warehouse:** {order['assigned_warehouse_id'] or 'None'}")
                st.write(f"**Vehicle:** {order['assigned_vehicle_id'] or 'Unassigned'}")
                st.write(f"**Distance / ETA:** {order['distance_km']} km / {order['eta_minutes']} min")
            with col_c:
                st.progress(float(order.get("progress", 0.0)), text=f"Progress: {int(order.get('progress', 0)*100)}%")
                if can_control:
                    if order["status"] == "Awaiting Approval":
                        if st.button("✅ Approve & Dispatch", key=f"cmd_app_{order['id']}"):
                            coordinator.approve_order(state, order["id"])
                            st.rerun()
                    elif order["status"] == "In Transit":
                        if st.button("⏸️ Pause Mission", key=f"cmd_pause_{order['id']}"):
                            coordinator.pause_order(state, order["id"])
                            st.rerun()
                    elif order["status"] in ("Paused", "Blocked"):
                        if st.button("▶️ Retry / Resume", key=f"cmd_res_{order['id']}"):
                            coordinator.resume_order(state, order["id"])
                            st.rerun()


def render_report_emergency(state: Dict[str, Any]) -> None:
    """Render AI-Powered Natural Language & Structured Emergency Request Assistant."""
    st.subheader("🆘 AI-Powered Emergency Request Assistant")
    st.info(
        "Describe an emergency in plain English. The AI assistant extracts disaster type, location, "
        "supplies, priority, and road conditions—then launches the 7-agent swarm after your confirmation."
    )

    sample_text = (
        "Heavy flooding near Hyderabad. A hospital urgently needs 100 medical kits, "
        "200 water bottles and 50 blankets. The main road is blocked."
    )
    if st.button("✨ Load Hackathon Demo Prompt"):
        st.session_state["nl_input_box"] = sample_text

    nl_text = st.text_area(
        "Natural-Language Emergency Message",
        key="nl_input_box",
        placeholder=sample_text,
        height=100,
    )

    if st.button("🧠 Analyze Emergency Request with AI", type="primary"):
        if not nl_text.strip():
            st.error("Please enter an emergency description first.")
        else:
            st.session_state["nl_parsed"] = parse_emergency_request_nl(nl_text, state["nodes"])

    parsed = st.session_state.get("nl_parsed")
    if parsed:
        st.markdown(f"**Extraction Engine:** `{parsed['extraction_method']}`")
        st.warning(f"Reported Road Condition: **{parsed['road_condition']}**")

        node_options = {n["id"]: f"{n['id']} — {n['name']} ({n['type']})" for n in state["nodes"]}
        node_ids = list(node_options.keys())
        default_idx = node_ids.index(parsed["target_node"]) if parsed["target_node"] in node_ids else 0

        with st.form("confirm_nl_order"):
            st.markdown("#### Confirm Extracted Details Before Swarm Dispatch")
            c1, c2, c3 = st.columns(3)
            requester = c1.text_input("Requester Name", value=f"{parsed['location_name']} Emergency Desk")
            target_node = c2.selectbox(
                "Affected Location",
                options=node_ids,
                index=default_idx,
                format_func=lambda x: node_options[x],
            )
            disaster_type = c3.selectbox(
                "Disaster Type",
                options=["Flood", "Cyclone", "Earthquake", "Landslide"],
                index=["Flood", "Cyclone", "Earthquake", "Landslide"].index(parsed["disaster_type"])
                if parsed["disaster_type"] in ["Flood", "Cyclone", "Earthquake", "Landslide"]
                else 0,
            )

            s_cols = st.columns(5)
            supplies_input = {}
            for idx, k in enumerate(SUPPLY_TYPES):
                supplies_input[k] = s_cols[idx].number_input(
                    SUPPLY_LABELS[k],
                    min_value=0,
                    max_value=5000,
                    value=int(parsed["supplies"].get(k, 0)),
                    step=10,
                )

            also_block_main = st.checkbox(
                "Also mark main causeway (R02) as blocked if reported in message",
                value=bool(parsed.get("road_blocked_reported", False)),
            )

            submitted = st.form_submit_button("🚀 Confirm & Launch Autonomous Swarm", type="primary")
            if submitted:
                coordinator = SwarmCoordinatorAgent()
                if also_block_main:
                    coordinator.handle_road_closure(state, "R02")
                try:
                    res = coordinator.process_emergency_request(
                        state,
                        requester=requester,
                        target_node=target_node,
                        disaster_type=disaster_type,
                        supplies=sanitize_supplies(supplies_input),
                        medical_urgency_hint=int(parsed.get("medical_urgency_hint", 75)),
                        waiting_minutes=5,
                        notes=parsed.get("notes", ""),
                    )
                    if res.get("duplicate"):
                        st.warning(f"Duplicate order prevented: {res['order']['id']} is already active.")
                    else:
                        order = res["order"]
                        st.session_state["nl_parsed"] = None
                        st.session_state["last_action_msg"] = (
                            f"Created & coordinated order {order['id']} ({order['priority']}, status: {order['status']})."
                        )
                        st.success(st.session_state["last_action_msg"])
                except ValueError as err:
                    st.error(str(err))

    st.divider()
    with st.expander("📝 Or Submit Structured Emergency Request Directly"):
        node_options = {n["id"]: f"{n['id']} — {n['name']} ({n['type']})" for n in state["nodes"]}
        with st.form("manual_order_form"):
            c1, c2, c3 = st.columns(3)
            m_req = c1.text_input("Requester / Facility", value="Gandhi Medical Hospital ICU")
            m_node = c2.selectbox("Target Node", options=list(node_options.keys()), format_func=lambda x: node_options[x])
            m_dis = c3.selectbox("Disaster Type", ["Flood", "Cyclone", "Earthquake", "Landslide"])
            sc = st.columns(5)
            m_sup = {}
            for i, k in enumerate(SUPPLY_TYPES):
                m_sup[k] = sc[i].number_input(SUPPLY_LABELS[k], min_value=0, max_value=5000, value=50 if k == "medical_kits" else 100 if k == "water_bottles" else 0)
            m_urg = st.slider("Medical Urgency Estimate (0-100)", 0, 100, 80)
            if st.form_submit_button("Submit Structured Request"):
                coordinator = SwarmCoordinatorAgent()
                try:
                    res = coordinator.process_emergency_request(
                        state,
                        requester=m_req,
                        target_node=m_node,
                        disaster_type=m_dis,
                        supplies=sanitize_supplies(m_sup),
                        medical_urgency_hint=m_urg,
                    )
                    if res.get("duplicate"):
                        st.warning(f"Duplicate prevented: {res['order']['id']} already active.")
                    else:
                        st.success(f"Order {res['order']['id']} initiated ({res['order']['status']}).")
                except ValueError as err:
                    st.error(str(err))


def render_orders_page(state: Dict[str, Any]) -> None:
    """Render Relief Order Tracking & Explainable Priority Breakdown."""
    st.subheader("📦 Relief Order Tracking & Explainable Priority Scoring")
    st.caption(
        "Operational Priority Formula: Medical Urgency (35%) + Disaster Severity (25%) + "
        "Population Vulnerability (20%) + Supply Shortage (10%) + Waiting Time (10%). "
        "Configured operational scoring only—not validated medical triage."
    )

    coordinator = SwarmCoordinatorAgent()
    can_control = st.session_state["user_role"] in ("Emergency Response Operator", "Administrator")

    for order in sorted(state["orders"], key=lambda o: o["priority_score"], reverse=True):
        with st.container(border=True):
            top1, top2, top3 = st.columns([2.2, 1, 1])
            top1.markdown(f"### {order['id']} — {order['location_name']}")
            top1.caption(f"Requester: {order['requester']} | Created: {order['created_at']} | Disaster: {order['disaster_type']}")
            badge_cls = f"badge-{order['priority'].lower()}"
            top2.markdown(
                f"<span class='badge {badge_cls}'>{order['priority']} ({order['priority_score']}/100)</span>",
                unsafe_allow_html=True,
            )
            top3.markdown(f"**Status:** `{order['status']}`")

            render_order_lifecycle(order)

            c1, c2 = st.columns([1.4, 1.1])
            with c1:
                rows = []
                for k in SUPPLY_TYPES:
                    req_q = order["requested_supplies"].get(k, 0)
                    alloc_q = order["allocated_supplies"].get(k, 0)
                    if req_q > 0 or alloc_q > 0:
                        rows.append({"Supply": SUPPLY_LABELS[k], "Requested": req_q, "Allocated": alloc_q})
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.write(f"**Warehouse(s):** {', '.join(order['allocations_by_warehouse'].keys()) or 'None'}")
                st.write(f"**Vehicle:** {order['assigned_vehicle_id'] or 'Unassigned'} | **Route:** {' → '.join(order['route_nodes']) or 'Blocked / None'}")
                st.write(f"**Distance:** {order['distance_km']} km | **ETA:** {order['eta_minutes']} min | **Risk:** {order['route_risk']}")

            with c2:
                bd = order["priority_breakdown"]
                st.markdown("**Priority Score Breakdown**")
                bd_df = pd.DataFrame(
                    {
                        "Factor": ["Medical (35%)", "Severity (25%)", "Vulnerability (20%)", "Shortage (10%)", "Wait Time (10%)"],
                        "Score": [
                            bd["medical_urgency"],
                            bd["disaster_severity"],
                            bd["population_vulnerability"],
                            bd["supply_shortage"],
                            bd["waiting_time"],
                        ],
                    }
                )
                st.bar_chart(bd_df.set_index("Factor"), height=175)

            if can_control:
                b1, b2, b3 = st.columns(3)
                if order["status"] == "Awaiting Approval" and b1.button("✅ Approve Mission", key=f"ord_app_{order['id']}"):
                    coordinator.approve_order(state, order["id"])
                    st.rerun()
                if order["status"] == "In Transit" and b2.button("⏸️ Pause Mission", key=f"ord_pause_{order['id']}"):
                    coordinator.pause_order(state, order["id"])
                    st.rerun()
                if order["status"] in ("Paused", "Blocked") and b3.button("▶️ Resume Mission", key=f"ord_res_{order['id']}"):
                    coordinator.resume_order(state, order["id"])
                    st.rerun()


def render_simulation_lab(state: Dict[str, Any]) -> None:
    """Render Disaster Simulation Lab + Predict Before Disaster 24h tool."""
    st.subheader("🧪 Disaster Simulation Lab & Self-Healing Logistics")
    st.warning("Controlled Hackathon Simulation Environment — Every button executes live multi-agent Python logic.")

    r1 = st.columns(4)
    if r1[0].button("🌊 Trigger Flood", use_container_width=True):
        st.session_state["last_action_msg"] = trigger_flood(state)
        st.rerun()
    if r1[1].button("🌀 Trigger Cyclone", use_container_width=True):
        st.session_state["last_action_msg"] = trigger_cyclone(state)
        st.rerun()
    if r1[2].button("🚧 Block Main Road", use_container_width=True, type="primary"):
        st.session_state["last_action_msg"] = block_main_road(state)
        st.rerun()
    if r1[3].button("🔧 Simulate Vehicle Breakdown", use_container_width=True):
        st.session_state["last_action_msg"] = simulate_vehicle_breakdown(state)
        st.rerun()

    r2 = st.columns(5)
    if r2[0].button("🏥 Generate Medical Emergency", use_container_width=True):
        st.session_state["last_action_msg"] = generate_medical_emergency(state)
        st.rerun()
    if r2[1].button("📉 Simulate Warehouse Shortage", use_container_width=True):
        st.session_state["last_action_msg"] = simulate_warehouse_shortage(state)
        st.rerun()
    if r2[2].button("⛰️ Isolate Zone (No Route)", use_container_width=True):
        st.session_state["last_action_msg"] = simulate_isolated_zone(state)
        st.rerun()
    if r2[3].button("⏩ Advance Simulation", use_container_width=True):
        st.session_state["last_action_msg"] = advance_simulation(state)
        st.rerun()
    if r2[4].button("🔄 Reset Simulation", use_container_width=True):
        st.session_state["swarm_state"] = create_initial_state(
            allow_live_weather=state.get("allow_live_weather", True)
        )
        st.session_state["last_action_msg"] = "Simulation reset cleanly."
        st.rerun()

    st.markdown("#### 🛣️ Road Network Status (Custom Disruption Toggles)")
    road_df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Road Name": r["name"],
                "Connects": f"{r['from_node']} ↔ {r['to_node']}",
                "Distance (km)": r["distance_km"],
                "Flood Risk": r["flood_risk"],
                "Status": "BLOCKED" if r["blocked"] else "OPEN",
            }
            for r in state["roads"]
        ]
    )
    st.dataframe(road_df, hide_index=True, use_container_width=True)

    c_road1, c_road2 = st.columns([2, 1])
    road_sel = c_road1.selectbox(
        "Select Specific Road to Toggle",
        options=[r["id"] for r in state["roads"]],
        format_func=lambda rid: next(
            f"{r['id']}: {r['name']} ({'BLOCKED' if r['blocked'] else 'OPEN'})"
            for r in state["roads"]
            if r["id"] == rid
        ),
    )
    if c_road2.button("Toggle Selected Road Status", use_container_width=True):
        road = next(r for r in state["roads"] if r["id"] == road_sel)
        if road["blocked"]:
            road["blocked"] = False
            road["flood_risk"] = "Moderate"
            st.session_state["last_action_msg"] = f"Reopened {road['name']}."
        else:
            SwarmCoordinatorAgent().handle_road_closure(state, road_sel)
            st.session_state["last_action_msg"] = f"Blocked {road['name']} and ran autonomous rerouting."
        st.rerun()

    st.divider()
    st.markdown("#### 🔮 Predict Before Disaster — 24-Hour Supply Requirement Estimator")
    pc1, pc2, pc3 = st.columns(3)
    est_pop = pc1.slider("Estimated Affected Population", 100, 3000, 500, step=50)
    est_rain = pc2.slider("Expected 24h Rainfall (mm)", 10, 250, 85, step=5)
    sev = pc3.selectbox("Expected Weather Severity", ["Low", "Moderate", "High", "Critical"], index=2)

    pred = compute_24h_prediction(est_pop, est_rain, sev, state["warehouses"])
    pred_rows = [
        {
            "Supply Category": SUPPLY_LABELS[k],
            "24h Est. Demand": pred["estimated_demand"][k],
            "Available Inventory": pred["available_inventory"][k],
            "Predicted Shortage": pred["predicted_shortage"][k],
        }
        for k in SUPPLY_TYPES
    ]
    st.dataframe(pd.DataFrame(pred_rows), hide_index=True, use_container_width=True)
    for rec in pred["recommendations"]:
        st.info(f"📌 Recommendation: {rec}")
    st.caption(pred["disclaimer"])


def render_inventory_page(state: Dict[str, Any]) -> None:
    """Render Warehouse & Inventory Management page."""
    st.subheader("🏬 Warehouse & Inventory Management")
    can_edit = st.session_state["user_role"] == "Administrator"

    for wh in state["warehouses"]:
        with st.container(border=True):
            st.markdown(f"### {wh['id']} — {wh['name']} ({wh['location']})")
            rows = []
            low_alerts = []
            for k in SUPPLY_TYPES:
                inv = wh["inventory"][k]
                res = wh["reserved"][k]
                avail = max(0, inv - res)
                is_low = avail < wh.get("low_stock_threshold", 50)
                if is_low:
                    low_alerts.append(SUPPLY_LABELS[k])
                rows.append(
                    {
                        "Supply": SUPPLY_LABELS[k],
                        "Total Stock": inv,
                        "Reserved": res,
                        "Available": avail,
                        "Alert": "⚠️ LOW STOCK" if is_low else "OK",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            if low_alerts:
                st.warning(f"Low-stock alert at {wh['id']}: {', '.join(low_alerts)}")

            if can_edit:
                with st.expander(f"Administrator Stock Update — {wh['id']}"):
                    with st.form(f"inv_form_{wh['id']}"):
                        cols = st.columns(5)
                        new_vals = {}
                        for idx, k in enumerate(SUPPLY_TYPES):
                            min_allowed = wh["reserved"][k]
                            new_vals[k] = cols[idx].number_input(
                                SUPPLY_LABELS[k],
                                min_value=int(min_allowed),
                                max_value=10000,
                                value=int(wh["inventory"][k]),
                                step=25,
                            )
                        if st.form_submit_button(f"Update {wh['id']} Inventory"):
                            for k, val in new_vals.items():
                                wh["inventory"][k] = max(wh["reserved"][k], int(val))
                            st.success(f"Inventory updated for {wh['id']}.")
                            st.rerun()
            else:
                st.caption("Switch role to Administrator in the sidebar to edit warehouse stock.")


def render_fleet_page(state: Dict[str, Any]) -> None:
    """Render Vehicle & Fleet Management page."""
    st.subheader("🚑 Vehicle & Fleet Management")
    can_edit = st.session_state["user_role"] == "Administrator"

    fleet_df = pd.DataFrame(
        [
            {
                "Vehicle ID": v["id"],
                "Name": v["name"],
                "Type": v["type"],
                "Current Node": v["current_node"],
                "Max Capacity": v["max_capacity"],
                "Available Cap.": v["available_capacity"],
                "Assigned Mission": v["assigned_order_id"] or "None",
                "ETA (min)": v["eta_minutes"],
                "Status": v["status"],
            }
            for v in state["vehicles"]
        ]
    )
    st.dataframe(fleet_df, hide_index=True, use_container_width=True)

    if can_edit:
        st.markdown("#### Administrator Fleet Status Override")
        c1, c2, c3 = st.columns(3)
        vid = c1.selectbox("Select Vehicle", [v["id"] for v in state["vehicles"]])
        new_status = c2.selectbox(
            "Set Operational Status",
            ["Available", "Unavailable", "Breakdown"],
        )
        if c3.button("Apply Vehicle Status", use_container_width=True):
            v = next(x for x in state["vehicles"] if x["id"] == vid)
            if new_status == "Breakdown" and v["assigned_order_id"]:
                SwarmCoordinatorAgent().handle_vehicle_breakdown(state, vid)
            else:
                v["status"] = new_status
                if new_status == "Available":
                    v["assigned_order_id"] = None
                    v["available_capacity"] = v["max_capacity"]
                    v["eta_minutes"] = 0
            st.rerun()


def render_analytics_page(state: Dict[str, Any]) -> None:
    """Render Impact Analytics & Static vs RescueSwarm Comparison."""
    st.subheader("📊 Impact Analytics & Simulation Comparison")
    metrics = compute_dashboard_metrics(state)
    render_kpi_grid(metrics)

    c1, c2, c3 = st.columns(3)
    c1.metric("Supply Fulfillment Rate", f"{metrics['fulfillment_pct']}%")
    c2.metric("Fleet Utilization", f"{metrics['vehicle_utilization_pct']}%")
    c3.metric("Avg Estimated ETA", f"{metrics['avg_eta_min']} min")

    st.markdown("#### ⚔️ Traditional Static Logistics vs. RescueSwarm AI (Same Simulated Conditions)")
    comp_rows = compute_static_vs_swarm_comparison(state)
    comp_df = pd.DataFrame(comp_rows)
    fig_comp = px.bar(
        comp_df.melt(id_vars="metric", var_name="System", value_name="Value"),
        x="metric",
        y="Value",
        color="System",
        barmode="group",
        color_discrete_map={
            "Traditional Static Logistics": "#64748B",
            "RescueSwarm AI": "#00B4D8",
        },
        height=340,
    )
    fig_comp.update_layout(
        paper_bgcolor="#0B132B",
        plot_bgcolor="#060B16",
        font=dict(color="#E2E8F0"),
        xaxis_title="",
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    st.caption(
        "Comparison computed directly from active orders, road closures, breakdowns, and shortages in this simulation."
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Warehouse Available vs Reserved Stock")
        wh_rows = []
        for wh in state["warehouses"]:
            avail = sum(max(0, wh["inventory"][k] - wh["reserved"][k]) for k in SUPPLY_TYPES)
            res = sum(wh["reserved"][k] for k in SUPPLY_TYPES)
            wh_rows.append({"Warehouse": wh["id"], "Available": avail, "Reserved": res})
        wh_df = pd.DataFrame(wh_rows).melt(id_vars="Warehouse", var_name="Pool", value_name="Units")
        fig_wh = px.bar(
            wh_df,
            x="Warehouse",
            y="Units",
            color="Pool",
            barmode="stack",
            color_discrete_map={"Available": "#10B981", "Reserved": "#F59E0B"},
            height=300,
        )
        fig_wh.update_layout(paper_bgcolor="#0B132B", plot_bgcolor="#060B16", font=dict(color="#E2E8F0"))
        st.plotly_chart(fig_wh, use_container_width=True)

    with ch2:
        st.markdown("#### Order Priority Distribution")
        prio_counts = pd.Series([o["priority"] for o in state["orders"]]).value_counts().reset_index()
        prio_counts.columns = ["Priority", "Orders"]
        fig_prio = px.pie(
            prio_counts,
            names="Priority",
            values="Orders",
            color="Priority",
            color_discrete_map={
                "Critical": "#EF4444",
                "High": "#F97316",
                "Medium": "#F59E0B",
                "Low": "#10B981",
            },
            height=300,
        )
        fig_prio.update_layout(paper_bgcolor="#0B132B", font=dict(color="#E2E8F0"))
        st.plotly_chart(fig_prio, use_container_width=True)


def render_admin_page(state: Dict[str, Any]) -> None:
    """Render Administrator Controls, Export, and Built-in Hackathon Pitch/Architecture Guide."""
    st.subheader("⚙️ Administrator Controls & Hackathon Reference")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### System Configuration")
        live_weather = st.toggle(
            "Enable Live Open-Meteo Weather Lookup",
            value=state.get("allow_live_weather", True),
        )
        if live_weather != state.get("allow_live_weather", True):
            state["allow_live_weather"] = live_weather
            SwarmCoordinatorAgent().weather_agent.assess_weather(state, allow_live=live_weather)
            st.rerun()

        gemini_configured = bool(os.getenv("GEMINI_API_KEY", "").strip())
        st.write(
            f"**NL Request Parser:** {'Gemini API Active (env configured)' if gemini_configured else 'Rule-Based NLP Active (No API key needed)'}"
        )

        if st.button("🔄 Refresh Weather Intelligence Agent"):
            SwarmCoordinatorAgent().weather_agent.assess_weather(state, allow_live=state["allow_live_weather"])
            st.success("Weather Intelligence Agent updated.")

    with c2:
        st.markdown("#### Export Emergency Operations Report")
        report_payload = {
            "metrics": compute_dashboard_metrics(state),
            "orders": state["orders"],
            "agent_logs": state["agent_logs"],
        }
        st.download_button(
            "⬇️ Download Full Operations Report (JSON)",
            data=json.dumps(report_payload, indent=2),
            file_name="rescueswarm_operations_report.json",
            mime="application/json",
            use_container_width=True,
        )
        orders_csv = pd.DataFrame(
            [
                {
                    "id": o["id"],
                    "requester": o["requester"],
                    "location": o["location_name"],
                    "priority": o["priority"],
                    "score": o["priority_score"],
                    "warehouse": o["assigned_warehouse_id"],
                    "vehicle": o["assigned_vehicle_id"],
                    "eta_min": o["eta_minutes"],
                    "status": o["status"],
                }
                for o in state["orders"]
            ]
        ).to_csv(index=False)
        st.download_button(
            "⬇️ Download Relief Orders Summary (CSV)",
            data=orders_csv,
            file_name="rescueswarm_orders.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()
    st.markdown("#### 🎬 3-Minute Hackathon Live Demo Script")
    st.markdown(
        """
        1. **0:00–0:30 (Problem & Architecture):** Show Landing Page → click **Launch Command Center**. Point out Hyderabad flood map, Osmania Hospital Critical order (`ORD-1001`), and the live 7-Agent Swarm graph.
        2. **0:30–1:15 (Natural-Language AI Request):** Go to **Report Emergency** → click **Load Hackathon Demo Prompt** → **Analyze Emergency Request with AI** → **Confirm & Launch**.
        3. **1:15–2:15 (Self-Healing Disruption Recovery):** Return to **Emergency Command Center** → click **🚧 Block Main Road**. Show judges the blocked red dashed road, the green Dijkstra detour route, the updated ETA, and the real-time **Weather → Route → Safety → Coordinator** log!
        4. **2:15–3:00 (Delivery Completion & Impact):** Click **⏩ Advance Simulation** 2–3 times until `ORD-1001` reaches **Delivered**. Open **Impact Analytics** to show the live comparison against Traditional Static Logistics.
        """
    )


def main() -> None:
    inject_custom_css()
    init_session()
    state = st.session_state["swarm_state"]

    # Sidebar: User Role, Page Navigation, Quick Demo Bar
    with st.sidebar:
        st.markdown("## 🚨 RescueSwarm AI")
        st.caption("Every Second Counts. Every Resource Matters.")

        roles = ["Emergency Response Operator", "Relief Requester", "Administrator"]
        st.session_state["user_role"] = st.selectbox("Active Demo Role", roles)

        if st.session_state["user_role"] == "Relief Requester":
            pages = ["Landing Page", "Report Emergency", "Relief Order Tracking", "Emergency Command Center"]
        elif st.session_state["user_role"] == "Emergency Response Operator":
            pages = [
                "Landing Page",
                "Emergency Command Center",
                "Report Emergency",
                "Relief Order Tracking",
                "Disaster Simulation Lab",
                "Warehouse & Inventory",
                "Vehicle & Fleet",
                "Impact Analytics",
            ]
        else:
            pages = [
                "Landing Page",
                "Emergency Command Center",
                "Report Emergency",
                "Relief Order Tracking",
                "Disaster Simulation Lab",
                "Warehouse & Inventory",
                "Vehicle & Fleet",
                "Impact Analytics",
                "Administrator Controls",
            ]

        if st.session_state["active_page"] not in pages:
            st.session_state["active_page"] = pages[0]

        selected = st.radio("Navigation", pages, index=pages.index(st.session_state["active_page"]))
        st.session_state["active_page"] = selected

        st.divider()
        st.markdown("#### ⚡ Quick Demo Controls")
        if st.button("🚧 Block Main Road", key="sb_block", use_container_width=True):
            st.session_state["last_action_msg"] = block_main_road(state)
            st.rerun()
        if st.button("⏩ Advance Simulation", key="sb_adv", use_container_width=True):
            st.session_state["last_action_msg"] = advance_simulation(state)
            st.rerun()
        if st.button("🔄 Reset Simulation", key="sb_reset", use_container_width=True):
            st.session_state["swarm_state"] = create_initial_state(
                allow_live_weather=state.get("allow_live_weather", True)
            )
            st.session_state["last_action_msg"] = "Simulation reset to baseline."
            st.rerun()

    st.markdown(
        "<div class='sim-banner'>⚠️ <b>HACKATHON DISASTER SIMULATION PROTOTYPE:</b> "
        "Synthetic Hyderabad flood dataset & simulated dispatches. Not connected to live emergency services.</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.get("last_action_msg"):
        st.toast(st.session_state["last_action_msg"], icon="🤖")
        st.info(f"**Latest Swarm Event:** {st.session_state['last_action_msg']}")
        st.session_state["last_action_msg"] = ""

    page = st.session_state["active_page"]
    if page == "Landing Page":
        render_landing_page(state)
    elif page == "Emergency Command Center":
        render_command_center(state)
    elif page == "Report Emergency":
        render_report_emergency(state)
    elif page == "Relief Order Tracking":
        render_orders_page(state)
    elif page == "Disaster Simulation Lab":
        render_simulation_lab(state)
    elif page == "Warehouse & Inventory":
        render_inventory_page(state)
    elif page == "Vehicle & Fleet":
        render_fleet_page(state)
    elif page == "Impact Analytics":
        render_analytics_page(state)
    elif page == "Administrator Controls":
        render_admin_page(state)


if __name__ == "__main__":
    main()
