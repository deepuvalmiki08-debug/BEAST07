"""
Shared utilities for RescueSwarm AI.

Includes:
- Loading synthetic Hyderabad disaster dataset from data.json
- Natural-language emergency request parsing (Gemini API with rule-based fallback)
- Optional live weather lookup via Open-Meteo with offline simulated fallback
- Supply constants, validation, and 24-hour predictive demand calculations
"""

from __future__ import annotations

import copy
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data.json"

SUPPLY_TYPES: List[str] = [
    "food_packets",
    "water_bottles",
    "medical_kits",
    "blankets",
    "rescue_equipment",
]

SUPPLY_LABELS: Dict[str, str] = {
    "food_packets": "Food Packets",
    "water_bottles": "Drinking Water (Bottles)",
    "medical_kits": "Medical Kits",
    "blankets": "Emergency Blankets",
    "rescue_equipment": "Rescue Equipment",
}

ORDER_LIFECYCLE_STEPS: List[str] = [
    "Requested",
    "Prioritized",
    "Allocated",
    "Approved",
    "Dispatched",
    "In Transit",
    "Delivered",
]

RISK_COLORS: Dict[str, str] = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Moderate": "#F59E0B",
    "Low": "#10B981",
}


def now_timestamp() -> str:
    """Return a readable local timestamp string for logs."""
    return datetime.datetime.now().strftime("%H:%M:%S")


def load_initial_data(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the baseline synthetic Hyderabad scenario from JSON."""
    target = path or DATA_FILE
    with open(target, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return copy.deepcopy(data)


def total_supply_units(supplies: Dict[str, int]) -> int:
    """Calculate total unit count across all supply categories."""
    return sum(max(0, int(v)) for v in supplies.values())


def sanitize_supplies(supplies: Dict[str, Any]) -> Dict[str, int]:
    """Ensure all supply keys exist with non-negative integer quantities."""
    cleaned: Dict[str, int] = {}
    for key in SUPPLY_TYPES:
        raw_val = supplies.get(key, 0)
        try:
            cleaned[key] = max(0, int(raw_val))
        except (TypeError, ValueError):
            cleaned[key] = 0
    return cleaned


def fetch_open_meteo_weather(
    lat: float = 17.3850,
    lon: float = 78.4867,
    allow_live: bool = True,
) -> Dict[str, Any]:
    """
    Fetch current weather for Hyderabad from Open-Meteo (free, no API key).
    Falls back cleanly to simulated weather when offline or disabled.
    """
    env_flag = os.getenv("ENABLE_LIVE_WEATHER", "true").strip().lower()
    if not allow_live or env_flag == "false":
        return {
            "source": "Simulated Weather Mode (Configured Offline)",
            "live": False,
            "temperature_c": 26.4,
            "precipitation_mm_hr": 44.0,
            "wind_kmph": 38.0,
            "weather_code": 65,
            "summary": "Simulated heavy monsoon rainfall over Hyderabad basin",
        }

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,precipitation,rain,wind_speed_10m,weather_code"
    )
    try:
        resp = requests.get(url, timeout=4)
        resp.raise_for_status()
        payload = resp.json()
        current = payload.get("current", {})
        precip = float(current.get("precipitation", 0.0) or 0.0)
        wind = float(current.get("wind_speed_10m", 0.0) or 0.0)
        temp = float(current.get("temperature_2m", 27.0) or 27.0)
        code = int(current.get("weather_code", 0) or 0)
        return {
            "source": "Open-Meteo Live API",
            "live": True,
            "temperature_c": temp,
            "precipitation_mm_hr": precip,
            "wind_kmph": wind,
            "weather_code": code,
            "summary": f"Live Open-Meteo reading: {precip:.1f} mm/h precip, {wind:.1f} km/h wind",
        }
    except Exception as exc:
        return {
            "source": f"Simulated Weather Mode (API unavailable: {type(exc).__name__})",
            "live": False,
            "temperature_c": 26.4,
            "precipitation_mm_hr": 44.0,
            "wind_kmph": 38.0,
            "weather_code": 65,
            "summary": "Simulated heavy monsoon rainfall (offline fallback active)",
        }


def _match_node_from_text(text: str, nodes: List[Dict[str, Any]]) -> str:
    """Match a location mention in natural language to the closest network node ID."""
    lowered = text.lower()
    keyword_map = {
        "osmania": "H01",
        "afzal": "H01",
        "gandhi": "H02",
        "secunderabad": "H02",
        "amberpet": "S01",
        "musi": "S01",
        "khairatabad": "S02",
        "hussain sagar": "S02",
        "charminar": "S03",
        "old city": "S03",
        "lb nagar": "J01",
        "madhapur": "J02",
        "jubilee": "J02",
        "uppal": "W01",
        "gachibowli": "W02",
        "shamshabad": "W03",
    }
    for kw, node_id in keyword_map.items():
        if kw in lowered:
            return node_id

    for node in nodes:
        if node["id"].lower() in lowered or node["name"].lower() in lowered:
            return node["id"]

    # Default to primary hospital if "hospital" is mentioned, else primary shelter
    if "hospital" in lowered or "clinic" in lowered or "icu" in lowered:
        return "H01"
    if "shelter" in lowered or "camp" in lowered:
        return "S01"
    return "H01"


def rule_based_extract_request(
    text: str,
    nodes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministic rule-based NLP extractor for emergency request text.
    Used when Gemini API credentials are unavailable or omitted.
    """
    lowered = text.lower()

    # 1. Disaster type
    disaster_type = "Flood"
    for label, keywords in [
        ("Cyclone", ["cyclone", "storm", "gale", "hurricane"]),
        ("Earthquake", ["earthquake", "tremor", "quake", "collapse"]),
        ("Landslide", ["landslide", "mudslide", "rockfall"]),
        ("Flood", ["flood", "flooding", "waterlogging", "heavy rain", "monsoon"]),
    ]:
        if any(kw in lowered for kw in keywords):
            disaster_type = label
            break

    # 2. Target node / location
    target_node = _match_node_from_text(text, nodes)
    node_name = next((n["name"] for n in nodes if n["id"] == target_node), target_node)

    # 3. Extract supply quantities via regex patterns
    supplies = {k: 0 for k in SUPPLY_TYPES}
    patterns = {
        "medical_kits": r"(\d+)\s*(?:medical\s*kits?|med\s*kits?|medicines?|first\s*aid)",
        "water_bottles": r"(\d+)\s*(?:water\s*bottles?|drinking\s*water|litres?\s*(?:of\s*)?water|water)",
        "blankets": r"(\d+)\s*(?:emergency\s*)?blankets?",
        "food_packets": r"(\d+)\s*(?:food\s*packets?|meals?|rations?|food)",
        "rescue_equipment": r"(\d+)\s*(?:rescue\s*(?:equipment|kits?|boats?|gears?)|boats?)",
    }
    for key, pat in patterns.items():
        matches = re.findall(pat, lowered)
        if matches:
            supplies[key] = sum(int(m) for m in matches)

    # Provide sensible fallback if user mentioned a need without numbers
    if total_supply_units(supplies) == 0:
        if "medical" in lowered or "hospital" in lowered:
            supplies["medical_kits"] = 50
            supplies["water_bottles"] = 100
        else:
            supplies["food_packets"] = 100
            supplies["water_bottles"] = 200

    # 4. Priority classification
    if any(w in lowered for w in ["critical", "urgent", "urgently", "life-threatening", "icu", "hospital", "emergency"]):
        priority = "Critical"
        medical_urgency = 92
    elif any(w in lowered for w in ["high", "severe", "stranded", "trapped", "immediately"]):
        priority = "High"
        medical_urgency = 72
    elif any(w in lowered for w in ["moderate", "medium", "shelter"]):
        priority = "Medium"
        medical_urgency = 50
    else:
        priority = "Low"
        medical_urgency = 30

    # 5. Reported road condition
    road_blocked = any(
        w in lowered
        for w in ["road is blocked", "road blocked", "main road blocked", "bridge collapsed", "road flooded", "cut off", "impassable"]
    )
    road_condition = "Main road reported blocked / flooded" if road_blocked else "Passable / unconfirmed"

    return {
        "disaster_type": disaster_type,
        "target_node": target_node,
        "location_name": node_name,
        "supplies": supplies,
        "suggested_priority": priority,
        "medical_urgency_hint": medical_urgency,
        "road_blocked_reported": road_blocked,
        "road_condition": road_condition,
        "extraction_method": "Rule-Based Processing (Offline / No Gemini API Key)",
        "notes": text.strip(),
    }


def parse_emergency_request_nl(
    text: str,
    nodes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Parse natural-language emergency text using Gemini API if GEMINI_API_KEY is set,
    otherwise fall back cleanly to rule-based NLP extraction.
    """
    if not text or not text.strip():
        raise ValueError("Emergency description cannot be empty.")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return rule_based_extract_request(text, nodes)

    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        node_list = ", ".join(f"{n['id']}:{n['name']}" for n in nodes)
        prompt = (
            "Extract structured emergency relief order fields from this message. "
            f"Valid target_node IDs: [{node_list}]. "
            "Return ONLY valid JSON with keys: disaster_type (Flood|Cyclone|Earthquake|Landslide), "
            "target_node (one valid ID), supplies (object with integer keys food_packets, water_bottles, "
            "medical_kits, blankets, rescue_equipment), suggested_priority (Critical|High|Medium|Low), "
            "medical_urgency_hint (0-100 int), road_blocked_reported (boolean), road_condition (short string).\n\n"
            f"Message: {text}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        raw = (response.text or "").strip()
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.MULTILINE).strip()
        parsed = json.loads(raw)

        valid_ids = {n["id"] for n in nodes}
        target_node = parsed.get("target_node", "H01")
        if target_node not in valid_ids:
            target_node = _match_node_from_text(text, nodes)

        node_name = next((n["name"] for n in nodes if n["id"] == target_node), target_node)
        supplies = sanitize_supplies(parsed.get("supplies", {}))
        return {
            "disaster_type": str(parsed.get("disaster_type", "Flood")),
            "target_node": target_node,
            "location_name": node_name,
            "supplies": supplies,
            "suggested_priority": str(parsed.get("suggested_priority", "High")),
            "medical_urgency_hint": max(0, min(100, int(parsed.get("medical_urgency_hint", 75)))),
            "road_blocked_reported": bool(parsed.get("road_blocked_reported", False)),
            "road_condition": str(parsed.get("road_condition", "Unconfirmed")),
            "extraction_method": "Gemini AI Model (gemini-2.5-flash)",
            "notes": text.strip(),
        }
    except Exception:
        result = rule_based_extract_request(text, nodes)
        result["extraction_method"] = "Rule-Based Processing (Gemini fallback)"
        return result


def compute_24h_prediction(
    affected_population: int,
    expected_rainfall_mm: float,
    weather_severity: str,
    warehouses: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Estimate 24-hour supply demand and potential shortages based on transparent assumptions.
    NOTE: Operational estimates only; does not claim real-world disaster prediction.
    """
    pop = max(0, int(affected_population))
    severity_multiplier = {
        "Low": 1.0,
        "Moderate": 1.15,
        "High": 1.35,
        "Critical": 1.60,
    }.get(weather_severity, 1.2)

    rain_factor = 1.0 + min(0.4, max(0.0, expected_rainfall_mm / 150.0))
    combined_factor = severity_multiplier * rain_factor

    # Configured baseline per-person 24-hour assumptions:
    # - 3 water bottles (approx 3L/person/day)
    # - 2 food packets/person/day
    # - 0.15 medical kits/person/day (higher under severe conditions)
    # - 0.40 blankets/person
    # - 0.04 rescue equipment units/person
    estimated_demand = {
        "water_bottles": int(round(pop * 3.0 * combined_factor)),
        "food_packets": int(round(pop * 2.0 * combined_factor)),
        "medical_kits": int(round(pop * 0.15 * combined_factor)),
        "blankets": int(round(pop * 0.40 * severity_multiplier)),
        "rescue_equipment": int(round(pop * 0.04 * combined_factor)),
    }

    available = {k: 0 for k in SUPPLY_TYPES}
    for wh in warehouses:
        for k in SUPPLY_TYPES:
            avail = max(0, wh["inventory"][k] - wh["reserved"][k])
            available[k] += avail

    shortage = {k: max(0, estimated_demand[k] - available[k]) for k in SUPPLY_TYPES}

    recommendations: List[str] = []
    for k in SUPPLY_TYPES:
        if shortage[k] > 0:
            recommendations.append(
                f"Pre-stage +{shortage[k]} {SUPPLY_LABELS[k]} before peak impact."
            )
    if not recommendations:
        recommendations.append(
            "Current warehouse reserves cover the 24-hour estimated demand under configured assumptions."
        )

    return {
        "affected_population": pop,
        "expected_rainfall_mm": expected_rainfall_mm,
        "weather_severity": weather_severity,
        "combined_multiplier": round(combined_factor, 2),
        "estimated_demand": estimated_demand,
        "available_inventory": available,
        "predicted_shortage": shortage,
        "recommendations": recommendations,
        "disclaimer": (
            "Estimates calculated from configured per-person consumption assumptions "
            "(3 water bottles, 2 food packets, 0.15 medical kits/person/24h * severity factor). "
            "Not a real-world meteorological or medical forecast."
        ),
    }


def get_priority_band(score: float) -> str:
    """Map 0-100 operational priority score to priority label."""
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def timestamp_sort_key() -> Tuple[str, str]:
    """Return ISO timestamp for deterministic sorting."""
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S"), now.isoformat(timespec="seconds")
