# RESCUESWARM AI — Autonomous Emergency Response & Supply Chain Logistics Swarm

**Tagline:** *Every Second Counts. Every Resource Matters.*

> **Hackathon Simulation Disclaimer:** RescueSwarm AI is a first-year B.Tech hackathon prototype using synthetic Hyderabad flood scenario data and simulated vehicle/supply dispatches. Operational priority scores and 24-hour demand estimates are configured simulation models and are not connected to real emergency services or validated medical triage systems.

---

## 1. Project Overview

During floods, cyclones, earthquakes, and landslides, relief agencies struggle with blocked roads, delayed deliveries, inventory shortages, vehicle breakdowns, and uncoordinated teams. **RescueSwarm AI** replaces static manual dispatch with a collaborative network of **7 specialized AI agents** that monitor weather, prioritize requests, reserve supplies, assign vehicles, optimize routes via Dijkstra's algorithm, validate safety, and **self-heal automatically** when disruptions hit.

---

## 2. Project Structure

```text
BEAST07/
├── app.py                     # Main Streamlit Command Center & multi-role UI
├── agents.py                  # 7 specialized AI agents + SwarmCoordinatorAgent
├── routing.py                 # NetworkX + Dijkstra route planner & interpolation
├── simulation.py              # Simulation scenarios, self-healing triggers, live KPIs
├── utils.py                   # Data loader, Open-Meteo weather, NL parser, 24h predictor
├── data.json                  # Synthetic Hyderabad disaster dataset (10 nodes, 15 roads)
├── requirements.txt           # Python dependencies
├── .env.example               # Optional Gemini API & weather configuration
├── .streamlit/config.toml      # Dark navy tactical UI theme
├── tests/
│   └── test_rescueswarm.py    # Automated pytest test suite
└── README.md                  # Setup, architecture, pitch, demo script & judge Q&A
```

---

## 3. Installation & Execution

### Prerequisites
- Python 3.10+ (tested on Python 3.13)

### Setup
```powershell
# 1. Create and activate virtual environment (already created in .venv if present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install required libraries
pip install -r requirements.txt

# 3. (Optional) Configure Gemini API key for natural-language extraction
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here (works offline with rule-based NLP if blank)
```

### Run the Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 4. Simple Architecture Diagram

```text
               +-------------------------------------------+
               |     Streamlit Command Center (app.py)     |
               |   Map (Folium/Plotly) | Swarm Feed | Lab  |
               +---------------------+---------------------+
                                     |
                                     v
               +-------------------------------------------+
               |   Agent 7: Swarm Coordinator Agent        |
               |  (Workflow Orchestration & Self-Healing)  |
               +--+-------+--------+--------+-------+---+--+
                  |       |        |        |       |   |
     +------------+  +----+   +----+---+    |    +--+   +------------+
     v               v        v        |    v    v                   v
+---------+   +----------+ +--------+  | +-------+ +----------+ +---------+
| Weather |   |  Demand  | | Supply |  | | Fleet | |  Route   | |  Risk   |
|  Agent  |   |  Agent   | | Agent  |  | | Agent | |  Agent   | | &Safety |
|OpenMeteo|   |5-Factor  | |Reserve |  | |Assign/| |NetworkX  | |Validate |
|/Sim Mode|   |Scoring   | |Alt WH  |  | |Replace| |Dijkstra  | |Approve  |
+---------+   +----------+ +--------+  | +-------+ +----------+ +---------+
                                       v
                        Shared Application State (data.json)
```

---

## 5. Explanation of Each AI Agent

1. **Weather Intelligence Agent (`WeatherIntelligenceAgent`):** Queries Open-Meteo live weather for Hyderabad (automatically falling back to simulated monsoon data offline), monitors active disaster zones, classifies risk (`Low`, `Moderate`, `High`, `Critical`), and escalates flood/cyclone alerts.
2. **Emergency Demand Agent (`EmergencyDemandAgent`):** Scores every request from `0–100` using an explainable weighted formula: **Medical Urgency (35%) + Disaster Severity (25%) + Population Vulnerability (20%) + Supply Shortage (10%) + Waiting Time (10%)**. Waiting time gradually lifts smaller shelters so remote communities are never starved.
3. **Supply Management Agent (`SupplyManagementAgent`):** Selects the closest reachable warehouse with stock, creates non-negative reservations, prevents duplicate allocation, and automatically splits orders across alternative warehouses during shortages.
4. **Vehicle Tracking & Fleet Agent (`VehicleTrackingFleetAgent`):** Matches vehicle capacity and type (preferring Ambulances for critical medical runs), moves vehicles along route segments, detects breakdowns, and transfers cargo to replacement vehicles.
5. **Intelligent Route Planning Agent (`IntelligentRoutePlanningAgent`):** Builds a NetworkX road graph omitting blocked roads, weights edges by weather risk multipliers, and runs **Dijkstra's shortest-path algorithm**. Never invents a route if a destination is completely cut off.
6. **Risk and Safety Agent (`RiskAndSafetyAgent`):** Validates proposed routes against weather exposure and closures, recommends lower-risk backups when available, and pauses `Critical`-risk missions for human operator approval (`Awaiting Approval`).
7. **Swarm Coordinator Agent (`SwarmCoordinatorAgent`):** Orchestrates the end-to-end workflow, prevents duplicate active orders, maintains the timestamped agent communication feed, and triggers self-healing recovery on road blocks, breakdowns, shortages, and medical surges.

---

## 6. Three-Minute Hackathon Demonstration Script

- **0:00 – 0:30 | Hook & Problem:** Open the **Landing Page** (*"When Disaster Strikes, Intelligence Responds"*). Click **Launch Command Center**. Show the Hyderabad flood map, Osmania Hospital's Critical order (`ORD-1001`), and the live 7-agent network panel.
- **0:30 – 1:15 | Natural-Language AI Intake:** Open **Report Emergency** → click **Load Hackathon Demo Prompt** → click **Analyze Emergency Request with AI** → confirm extracted supplies, priority, and location → click **Confirm & Launch Autonomous Swarm**.
- **1:15 – 2:15 | Self-Healing Highlight (Main Moment):** Go back to **Emergency Command Center** and click **🚧 Block Main Road**. Point out to the judges:
  1. The Amberpet–Osmania causeway turns **red dashed (BLOCKED)**.
  2. Without manual intervention, the **Weather → Route → Safety → Coordinator** agents detect the blockage, recalculate a **green Dijkstra detour** from the vehicle's current position, update ETA, and increment **Auto-Replanned**.
- **2:15 – 3:00 | Delivery & Impact Proof:** Click **⏩ Advance Simulation** 2–3 times until `ORD-1001` reaches **Delivered**. Open **Impact Analytics** to show **Traditional Static Logistics vs. RescueSwarm AI** computed on the exact same disruptions.

---

## 7. Two-Minute Project Presentation Pitch

> "Every year during floods and cyclones, emergency supplies sit in nearby warehouses while hospitals wait—not because supplies don't exist, but because roads flood mid-route, vehicles break down, and human dispatchers are overwhelmed trying to re-coordinate everything manually.
>
> We built **RescueSwarm AI**—an autonomous emergency logistics platform powered by seven specialized collaborating AI agents. When a hospital or shelter submits a request—even in plain natural language—our **Demand Agent** ranks urgency with a transparent 5-factor score, our **Supply Agent** reserves stock without double-booking, our **Fleet Agent** picks a capacity-matched vehicle, our **Route Agent** runs Dijkstra's algorithm to avoid flooded roads, and our **Safety Agent** flags high-risk missions for human approval.
>
> What makes RescueSwarm truly different is **Self-Healing Logistics**. When a main road suddenly floods mid-delivery, a truck breaks down, or a depot runs out of medicine, the agents automatically detect the disruption, transfer cargo or recompute a safe detour from the vehicle's live position, and keep relief moving—with zero manual micromanagement. Every second counts, and every resource matters."

---

## 8. Fifteen Potential Judge Questions & Beginner-Friendly Answers

1. **Why use 7 separate agents instead of one big script?**
   Each agent has one clear responsibility (weather, demand, inventory, fleet, routing, safety, coordination). This modular design makes debugging easy, keeps rules transparent, and lets each agent react independently when conditions change.
2. **Is this real AI or just `if-else` rules?**
   It combines **hybrid AI**: optional **Gemini LLM** for natural-language emergency intake, **multi-agent autonomous coordination**, **graph search optimization (Dijkstra's algorithm)**, and deterministic **rule-based safety constraints** so life-critical routing never hallucinates an unsafe road.
3. **Why Dijkstra's algorithm instead of training a deep learning model for routing?**
   Road networks change minute-by-minute during floods. Dijkstra on NetworkX guarantees the mathematically optimal shortest passable path instantly without needing historical training data, and strictly excludes blocked roads.
4. **What happens if the internet goes down during a disaster?**
   RescueSwarm AI has built-in offline fallbacks: simulated monsoon weather replaces Open-Meteo, rule-based NLP replaces Gemini API, and an offline Plotly tactical network map replaces OpenStreetMap tiles.
5. **How do you prevent two missions from reserving the same medical kits?**
   The Supply Management Agent maintains separate `inventory` and `reserved` pools per warehouse (`available = inventory - reserved`) and rejects negative or duplicate reservations.
6. **What if no safe route exists at all?**
   Our Route Agent returns `feasible = False` and the Safety Agent pauses the mission as `Blocked`, notifying the human operator. The system never invents a fake path.
7. **How does your priority score stay fair to smaller, remote shelters?**
   Waiting time contributes 10% (`min(100, wait_minutes * 2.5)`), and each simulation tick increments waiting time on pending orders so smaller communities gradually rise in priority and aren't starved forever.
8. **Is your priority score a medical triage system?**
   No. We explicitly label it as an **operational logistics priority score** based on configurable weights—not validated clinical medical triage.
9. **How does Self-Healing work if a vehicle breaks down mid-trip?**
   The Coordinator marks the vehicle `Breakdown`, asks the Fleet Agent for an `Available` vehicle with enough capacity, simulates cargo transfer, and computes a fresh route to the destination—or pauses as `Pending Replacement` if none is available.
10. **What if one warehouse runs out of an item?**
    The Supply Agent detects the shortfall and automatically splits or sources the remaining quantity across reachable alternative warehouses (`Multi-warehouse` or `Partially Fulfilled`).
11. **Where do humans stay in the loop?**
    High-risk routes (`Critical` weather exposure) enter `Awaiting Approval` so an operator must click Approve, and operators can Pause, Resume, or override any mission at any time.
12. **How do you compare RescueSwarm AI with Traditional Static Logistics?**
    Both are evaluated against the **exact same simulated orders, road closures, breakdowns, and shortages** in session state—static logistics stalls on disrupted fixed routes while RescueSwarm records actual replanned completions.
13. **Why Streamlit + Python?**
    As a first-year B.Tech team, Python + Streamlit + NetworkX + Folium let us build a complete, testable full-stack multi-agent system cleanly in one day without cloud boilerplate.
14. **How did you test reliability?**
    We wrote an automated `pytest` suite (`tests/test_rescueswarm.py`) verifying routing, road closures, isolated zones, breakdowns, shortages, duplicate prevention, and full delivery inventory math.
15. **What would you add next after the hackathon?**
    Real GPS telemetry via MQTT/WebSockets, SQLite/PostgreSQL persistence, multi-stop Vehicle Routing Problem (VRP) batching, and integration with official disaster authority feeds (NDMA/IMD).

---

## 9. Future Enhancement Opportunities

- **Multi-Stop VRP Optimization:** Combine nearby shelter drops into a single truck route using OR-Tools.
- **Persistent Database & Auth:** PostgreSQL/SQLite backend with role-based authentication.
- **Live Telemetry & Satellite Damage Layers:** Real GPS fleet tracking and flood-extent polygons from satellite APIs.
- **Drone & Boat Routing Layer:** Add amphibious/UAV edges when road edges are severed.
#   B E A S T 0 7  
 #   B E A S T 0 7  
 #   B E A S T 0 7  
 #   B E A S T 0 7  
 