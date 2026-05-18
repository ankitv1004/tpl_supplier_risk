#modified code
import os
import json
import asyncio

import pandas as pd
import requests
import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from duckduckgo_search import DDGS

app = FastAPI(title="Supply Chain Agentic AI Orchestrator (Groq Hybrid Edition)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# 1. Config & AI Models Setup
# ---------------------------------------------------------
LLM_API_KEY = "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"
LLM_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Shipping cost premium by method, as a fraction of order value.
SHIPPING_PREMIUM_BY_METHOD = {
    "air":          0.35,  # fastest, biggest premium
    "express_road": 0.18,
    "rail":         0.14,
    "sea":          0.10,
    "road":         0.08,  # baseline / default fallback
}

print("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize Vector DB
chroma_client = chromadb.Client()
history_collection = chroma_client.get_or_create_collection(name="supply_chain_history")

# In-memory supplier registry (loaded at startup)
suppliers_df: pd.DataFrame = None
materials_df: pd.DataFrame = None


# ---------------------------------------------------------
# 2. Startup: Load Historical Data + Supplier Registry
# ---------------------------------------------------------
@app.on_event("startup")
def load_historical_data():
    """Reads the CSV on boot and creates Vector Embeddings for the agents' memory."""
    if history_collection.count() == 0:
        csv_file = "supply_chain_history.csv"
        print(f"Loading historical data from {csv_file}...")
        try:
            df = pd.read_csv(csv_file)
            documents = []
            ids = []

            for index, row in df.iterrows():
                doc_text = (f"Historical Shipment - Supplier: {row['supplier']}. "
                            f"Route: {row['source']} to {row['destination']}. "
                            f"SKU: {row['sku_id']} ({row['no_of_units']} units at ${row['per_unit_rate']}/unit). "
                            f"Delivery Date: {row['delivery_date']}.")
                documents.append(doc_text)
                ids.append(f"history_{index}")

            print("Generating vector embeddings... (This might take a moment)")
            embeddings = embedding_model.encode(documents).tolist()

            history_collection.add(
                documents=documents,
                embeddings=embeddings,
                ids=ids
            )
            print(f"✅ Loaded {history_collection.count()} historical records into vector memory.")
        except Exception as e:
            print(f"⚠️ Error loading historical CSV: {e}")


@app.on_event("startup")
def load_supplier_registry():
    """Loads alternate supplier and material data from CSVs into memory."""
    global suppliers_df, materials_df
    try:
        suppliers_df = pd.read_csv("suppliers.csv")
        materials_df = pd.read_csv("materials.csv")
        n_sku = suppliers_df['sku_id'].nunique()
        n_sup = suppliers_df['supplier_name'].nunique()
        print(f"✅ Loaded {len(suppliers_df)} supplier rows | {n_sup} suppliers | {n_sku} SKUs.")
    except Exception as e:
        print(f"⚠️ Error loading supplier registry: {e}")


# ---------------------------------------------------------
# 3. Data Models & Helper Functions
# ---------------------------------------------------------
class SupplyChainEvent(BaseModel):
    supplier: str
    sku_id: str
    no_of_units: int
    per_unit_rate: float
    source: str
    destination: str
    delivery_date: str
    current_stock: int
    daily_demand: int


def get_historical_context(query_text: str, n_results: int = 3) -> str:
    """RAG Search: Finds past shipments matching the current scenario."""
    if history_collection.count() == 0:
        return "No historical context available."

    query_vector = embedding_model.encode(query_text).tolist()
    results = history_collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )
    if results['documents']:
        return "\n".join(results['documents'][0])
    return "No relevant past events found."


def perform_web_search(query: str, max_results: int = 3) -> str:
    """Web Crawler Agent's tool."""
    try:
        with DDGS() as ddgs:
            results = [r for r in ddgs.text(query, max_results=max_results)]
            return "\n".join([f"- {r.get('title')}: {r.get('body')}" for r in results])
    except Exception:
        return "Web search currently unavailable."


def find_alternate_suppliers(sku_id: str, current_supplier: str) -> list:
    """Return alternate suppliers carrying the same SKU, excluding the current one."""
    if suppliers_df is None or suppliers_df.empty:
        return []
    matches = suppliers_df[
        (suppliers_df['sku_id'].astype(str).str.strip() == str(sku_id).strip()) &
        (suppliers_df['supplier_name'].str.lower().str.strip() != current_supplier.lower().strip())
    ]
    return matches.to_dict('records')


def get_material_description(sku_id: str) -> str:
    if materials_df is None or materials_df.empty:
        return f"Material for {sku_id}"
    match = materials_df[materials_df['sku_id'].astype(str).str.strip() == str(sku_id).strip()]
    if not match.empty:
        return match.iloc[0]['material_description']
    return f"Material for {sku_id}"


async def call_agent(system_prompt: str, user_prompt: str, model_name: str, expect_json: bool = True) -> dict:
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }
    if expect_json:
        payload["response_format"] = {"type": "json_object"}

    response = await asyncio.to_thread(requests.post, LLM_API_URL, json=payload, headers=headers)
    if response.status_code == 200:
        return json.loads(response.json()['choices'][0]['message']['content'])
    else:
        raise HTTPException(status_code=500, detail=f"Agent failed: {response.text}")


# ---------------------------------------------------------
# 4. The Intelligent Agents
# ---------------------------------------------------------

async def web_crawler_agent(event: SupplyChainEvent):
    """AGENT 1: Risk intelligence (llama-3.3-70b-versatile)"""
    search_query = f"{event.source} weather local events supply chain disruptions news"
    live_web_data = await asyncio.to_thread(perform_web_search, search_query)

    system = ("You are the Intelligence Agent. Output JSON with 'risk_score' (0-100), "
              "'identified_factors' (list), and 'supply_impact_summary'.")
    user = (f"Supplier: {event.supplier} in {event.source}.\n\n"
            f"LIVE WEB SEARCH RESULTS:\n{live_web_data}\n\n"
            f"Evaluate the real-time risks to supply.")
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


async def supplier_check_agent(event: SupplyChainEvent, web_intelligence: dict):
    """AGENT 2: Searches the supplier registry for an alternate vendor carrying the same SKU."""
    material_desc = get_material_description(event.sku_id)
    alternates = find_alternate_suppliers(event.sku_id, event.supplier)

    if not alternates:
        return {
            "alternate_supplier_found": False,
            "candidates_checked": 0,
            "material": material_desc,
            "selected_supplier": None,
            "reasoning": (
                f"No alternate suppliers registered for SKU {event.sku_id}. "
                f"Logistics rerouting is the only available mitigation path."
            )
        }

    candidates_text = "\n".join([
        f"- {s['supplier_name']} ({s.get('location', 'N/A')}): "
        f"lead_time={s['lead_time_days']} days, "
        f"rate=${s['per_unit_rate']}/unit, "
        f"reliability={s['reliability_score']}, "
        f"capacity_units_per_month={s.get('capacity_units_per_month', 'unknown')} units"
        for s in alternates
    ])

    selection_system = """You are the Supplier Sourcing Agent. Select the BEST alternate supplier from the candidates.
Output strictly valid JSON:
{
  "selected_supplier_name": "exact name from candidates",
  "selection_justification": "1-2 sentence reasoning citing lead_time, reliability, and capacity.",
  "feasibility": "feasible | tight | infeasible"
}"""
    selection_user = f"""
SKU: {event.sku_id} — {material_desc}
Units required: {event.no_of_units}
Requested delivery date: {event.delivery_date}
Destination: {event.destination}

Original supplier ({event.supplier}) is at risk. Risk context:
{json.dumps(web_intelligence, indent=2)}

CANDIDATE ALTERNATE SUPPLIERS:
{candidates_text}
"""
    selection = await call_agent(selection_system, selection_user, model_name="llama-3.3-70b-versatile")

    selected_name = (selection.get('selected_supplier_name') or '').strip().lower()
    selected_record = next(
        (s for s in alternates if str(s.get('supplier_name', '')).strip().lower() == selected_name),
        None
    )
    if selected_record is None:
        return {
            "alternate_supplier_found": False,
            "candidates_checked": len(alternates),
            "material": material_desc,
            "selected_supplier": None,
            "reasoning": (
                f"Supplier sourcing agent returned unrecognized name '{selection.get('selected_supplier_name')}'. "
                f"Logistics rerouting is the only available mitigation path."
            )
        }

    return {
        "alternate_supplier_found": True,
        "candidates_checked": len(alternates),
        "material": material_desc,
        "selected_supplier": {
            "name": str(selected_record['supplier_name']),
            "location": str(selected_record.get('location', '')),
            "per_unit_rate": float(selected_record['per_unit_rate']),
            "lead_time_days": int(selected_record['lead_time_days']),
            "reliability_score": float(selected_record['reliability_score']),
            "capacity_units_per_month": int(selected_record.get('capacity_units_per_month', 0)),
            "feasibility": selection.get('feasibility'),
            "justification": selection.get('selection_justification')
        }
    }


async def email_draft_agent(event: SupplyChainEvent, supplier_data: dict):
    """
    ADDED AGENT: Procurement Communication Agent (llama-3.3-70b-versatile)
    Generates a formal manual email communication layout intended for the sourced vendor.
    """
    if not supplier_data or not supplier_data.get("alternate_supplier_found"):
        return {
            "available": False,
            "subject": "N/A",
            "body": "No alternative supplier was selected, so no email template can be drafted."
        }
    
    sel = supplier_data.get("selected_supplier", {}) or {}
    material_desc = supplier_data.get("material", f"SKU {event.sku_id}")
    
    system = """You are the Procurement Communications Agent. Draft a professional, clear, and urgent B2B supplier order inquiry to an alternate vendor. 
The objective is to request immediate order confirmation for units due to emergency disruptions.

Output strictly valid JSON with this exact shape:
{
  "available": true,
  "subject": "Urgent: Supply Capacity Inquiry - SKU [ID] - [Your Company Name]",
  "body": "Professional email body content here..."
}
Do not use raw markdown newline symbols inside the JSON body string, use classic '\\n' string escape formatting where clean paragraph splits are required."""

    user = f"""
    Target Alternate Supplier: {sel.get('name')}
    Sourced Supplier Location: {sel.get('location')}
    Material Context: {material_desc} (SKU: {event.sku_id})
    Target Volume Requirements: {event.no_of_units} units
    Quoted Benchmark Price: ${sel.get('per_unit_rate')}/unit
    Hard Target Delivery Date: {event.delivery_date}
    Final Ship-to Logistics Destination: {event.destination}
    
    Draft the inquiry communication. Do not leave blank bracket placeholders; dynamically utilize the metrics specified above."""
    
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


async def delivery_date_agent(event: SupplyChainEvent, web_intelligence: dict):
    """AGENT 3: Scheduling (llama-3.3-70b-versatile)"""
    history_query = f"Deliveries from {event.supplier} shipping from {event.source} to {event.destination}"
    historical_data = get_historical_context(history_query)

    system = ("You are the Scheduling Agent. Output JSON with 'modified_delivery_date' (YYYY-MM-DD), "
              "'estimated_delay_days' (integer), and 'justification'.")
    user = f"""
Original Delivery Date: {event.delivery_date}. Route: {event.source} to {event.destination}. Supplier: {event.supplier}.

HISTORICAL PRECEDENT (Past Deliveries):
{historical_data}

REAL-TIME RISKS (From Web Crawler):
{web_intelligence}

Based on past delivery performance and current real-world risks, realistically predict the new delivery date if we stay with this supplier.
"""
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


async def inventory_agent(event: SupplyChainEvent):
    """AGENT 4: Inventory math — PURE PYTHON, no LLM call."""
    if event.daily_demand <= 0:
        return {
            "sku_id": event.sku_id,
            "current_stock": event.current_stock,
            "daily_demand": event.daily_demand,
            "days_of_stock_left": None,
            "stockout_warning": "No daily demand recorded — stock will not deplete on current data.",
            "severity": "none",
            "computed_by": "deterministic_python"
        }

    days_of_stock_left = event.current_stock // event.daily_demand

    if days_of_stock_left < 3:
        severity = "critical"
        warning = f"CRITICAL: Stockout in {days_of_stock_left} day(s). Immediate action required."
    elif days_of_stock_left < 7:
        severity = "high"
        warning = f"WARNING: Less than a week of stock ({days_of_stock_left} days). Mitigation strongly recommended."
    elif days_of_stock_left < 14:
        severity = "moderate"
        warning = f"MODERATE: {days_of_stock_left} days of stock. Watch for delays."
    else:
        severity = "low"
        warning = f"HEALTHY: {days_of_stock_left} days of stock available. Delay tolerance high."

    return {
        "sku_id": event.sku_id,
        "current_stock": event.current_stock,
        "daily_demand": event.daily_demand,
        "days_of_stock_left": int(days_of_stock_left),
        "stockout_warning": warning,
        "severity": severity,
        "computed_by": "deterministic_python"
    }


async def logistics_agent(event: SupplyChainEvent, web_intelligence: dict):
    """AGENT 5: Logistics rerouting (llama-3.3-70b-versatile)."""
    history_query = f"Shipping to {event.destination}"
    historical_data = get_historical_context(history_query)

    valid_methods = list(SHIPPING_PREMIUM_BY_METHOD.keys())
    methods_csv = ", ".join(valid_methods)

    system = f"""You are the Logistics Agent. Suggest the best alternate route given the disruption.
Output strictly valid JSON:
{{
  "alternate_route": "Concise route description, e.g. 'Pune -> Hyderabad -> Mumbai via rail'",
  "shipping_method": "MUST be EXACTLY one of: {methods_csv}",
  "estimated_transit_days": <integer>,
  "justification": "1-2 sentences reasoning"
}}"""

    user = (f"Origin: {event.source}. Destination: {event.destination}.\n\n"
            f"Current Disruptions to avoid: {web_intelligence}.\n\n"
            f"Past Historical Logistics: {historical_data}\n\n"
            f"Suggest the best alternative route.")
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


def _parse_int_safe(value, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return int(value)
    try:
        cleaned = ''.join(c for c in str(value) if c.isdigit() or c == '-')
        return int(cleaned) if cleaned and cleaned != '-' else default
    except (ValueError, TypeError):
        return default


async def finance_agent(event: SupplyChainEvent,
                        date_data: dict,
                        inventory_data: dict = None,
                        logistics_data: dict = None,
                        supplier_data: dict = None):
    """AGENT 6: Financial impact — DUAL PATH version (llama-3.1-8b-instant)."""
    original_order_value = round(event.no_of_units * event.per_unit_rate, 2)
    delay_days = _parse_int_safe(date_data.get("estimated_delay_days") if isinstance(date_data, dict) else None)
    days_of_stock_left = _parse_int_safe(inventory_data.get("days_of_stock_left") if isinstance(inventory_data, dict) else None)

    holding_cost = original_order_value * 0.005 * delay_days
    stockout_days = max(0, delay_days - days_of_stock_left)
    stockout_cost = original_order_value * 0.02 * stockout_days
    cost_of_delay = round(holding_cost + stockout_cost, 2)

    supplier_path = {"available": False, "reason": "No alternate supplier found in registry."}
    if supplier_data and supplier_data.get("alternate_supplier_found"):
        sel = supplier_data.get("selected_supplier", {}) or {}
        alt_rate = float(sel.get("per_unit_rate", event.per_unit_rate))
        alt_order_value = round(event.no_of_units * alt_rate, 2)
        supplier_mitigation_cost = round(alt_order_value - original_order_value, 2)
        supplier_net = round(cost_of_delay - supplier_mitigation_cost, 2)
        supplier_path = {
            "available": True,
            "supplier_name": sel.get("name"),
            "alt_rate": alt_rate,
            "alt_order_value": alt_order_value,
            "mitigation_cost": supplier_mitigation_cost,
            "net_savings_or_loss": supplier_net,
            "detail": f"Switch to {sel.get('name')} at ${alt_rate}/unit. Premium vs original: ${supplier_mitigation_cost}."
        }

    method = ""
    transit_days = None
    route_desc = "N/A"
    if isinstance(logistics_data, dict):
        raw_method = str(logistics_data.get('shipping_method', '') or '').strip().lower()
        method = raw_method.replace(' ', '_').replace('-', '_')
        transit_days = _parse_int_safe(logistics_data.get('estimated_transit_days'))
        route_desc = logistics_data.get('alternate_route', 'N/A')

    if method not in SHIPPING_PREMIUM_BY_METHOD:
        applied_method = "road"
        method_note = f"unrecognized method '{method}' -> defaulted to road"
    else:
        applied_method = method
        method_note = method

    premium_pct = SHIPPING_PREMIUM_BY_METHOD[applied_method]
    logistics_mitigation_cost = round(original_order_value * premium_pct, 2)
    logistics_net = round(cost_of_delay - logistics_mitigation_cost, 2)
    logistics_path = {
        "available": True,
        "shipping_method": method_note,
        "alternate_route": route_desc,
        "estimated_transit_days": transit_days,
        "premium_pct": premium_pct,
        "mitigation_cost": logistics_mitigation_cost,
        "net_savings_or_loss": logistics_net,
        "detail": f"Route: {route_desc}. Premium: {premium_pct*100:.0f}%. Cost = ${logistics_mitigation_cost}."
    }

    candidates = []
    if supplier_path["available"]:
        candidates.append(("alternate_supplier", supplier_path["net_savings_or_loss"]))
    candidates.append(("alternate_logistics", logistics_path["net_savings_or_loss"]))

    recommended_path, best_net = max(candidates, key=lambda x: x[1])
    stay_is_cheaper = best_net < 0

    system = '''You are the Finance Agent. Output strictly valid JSON with this exact shape:
{
  "original_order_value": "<copy precomputed>",
  "cost_of_delay": "<copy precomputed>",
  "supplier_path": {
    "available": <true or false>,
    "mitigation_cost": "<copy precomputed or null>",
    "net_savings_or_loss": "<copy precomputed or null>"
  },
  "logistics_path": {
    "mitigation_cost": "<copy precomputed>",
    "net_savings_or_loss": "<copy precomputed>"
  },
  "recommended_path": "<copy precomputed>",
  "recommendation": "Summary comparison narrative sentence."
}
Format numerical values as strings with exactly 2 decimals.'''

    final_recommended = "stay_with_current_supplier" if stay_is_cheaper else recommended_path

    user = f"""original_order_value: {original_order_value:.2f}
cost_of_delay: {cost_of_delay:.2f}
PATH A — Alternate Supplier available: {supplier_path['available']}, net_savings_or_loss: {supplier_path.get('net_savings_or_loss', 'null')}
PATH B — Alternate Logistics net_savings_or_loss: {logistics_path['net_savings_or_loss']:.2f}
PRECOMPUTED RECOMMENDATION: {final_recommended}"""

    llm_response = await call_agent(system, user, model_name="llama-3.1-8b-instant")
    llm_response["recommended_path"] = final_recommended
    llm_response["paths"] = {"alternate_supplier": supplier_path, "alternate_logistics": logistics_path}
    return llm_response


# ---------------------------------------------------------
# 5. The Orchestrator Endpoint
# ---------------------------------------------------------
@app.post("/api/orchestrate-resolution")
async def orchestrate_supply_chain_issue(event: SupplyChainEvent):
    try:
        # Phase 1: Risk intelligence
        web_result = await web_crawler_agent(event)

        # Phase 2: Downstream agents running in parallel
        supplier_check_result, date_result, inventory_result, logistics_result = await asyncio.gather(
            supplier_check_agent(event, web_result),
            delivery_date_agent(event, web_result),
            inventory_agent(event),
            logistics_agent(event, web_result)
        )

        # Phase 2.5: Run the added email draft agent concurrently with finance
        # Using data retrieved from the supplier sourcing pipeline execution above
        finance_result, email_draft_result = await asyncio.gather(
            finance_agent(
                event,
                date_data=date_result,
                inventory_data=inventory_result,
                logistics_data=logistics_result,
                supplier_data=supplier_check_result
            ),
            email_draft_agent(event, supplier_data=supplier_check_result)
        )

        # Phase 4: Chief Orchestrator picks between the two paths
        recommended_path = finance_result.get("recommended_path", "alternate_logistics")

        system_orchestrator = """You are the Chief Orchestrator. Synthesize a final executive decision.
Output strictly valid JSON with keys:
- 'executive_summary': Overview summary string.
- 'recommended_path': 'alternate_supplier' | 'alternate_logistics' | 'stay_with_current_supplier'
- 'stay_with_supplier_analysis': Risk narrative.
- 'supplier_switch_analysis': Sourcing strategy text.
- 'logistics_reroute_analysis': Transit routing text.
- 'final_decision': Clear string statement.
- 'action_items': list of specific steps."""

        user_orchestrator = f"Finance-Computed Path: {recommended_path}\nWeb: {web_result}\nSupplier: {supplier_check_result}\nFinance: {finance_result}"
        final_recommendation = await call_agent(system_orchestrator, user_orchestrator, model_name="llama-3.3-70b-versatile")

        # Build options dataset for rendering
        finance_paths = finance_result.get("paths", {}) if isinstance(finance_result, dict) else {}
        supplier_path_data = finance_paths.get("alternate_supplier", {})
        logistics_path_data = finance_paths.get("alternate_logistics", {})

        options = {
            "option_1_with_supplier_change": {
                "available": supplier_path_data.get("available", False),
                "summary": (
                    f"Switch to {supplier_path_data.get('supplier_name')} at ${supplier_path_data.get('alt_rate')}/unit"
                    if supplier_path_data.get("available")
                    else "No alternate supplier carries this SKU."
                ),
                "supplier": supplier_check_result.get("selected_supplier"),
                "mitigation_cost": supplier_path_data.get("mitigation_cost"),
                "net_savings_or_loss": supplier_path_data.get("net_savings_or_loss"),
                "detail": supplier_path_data.get("detail") or supplier_path_data.get("reason"),
                "email_draft": email_draft_result  # INJECTED: Accessible on the supplier change option profile
            },
            "option_2_logistics_reroute": {
                "available": True,
                "summary": f"Reroute via {logistics_path_data.get('shipping_method', 'N/A')}",
                "alternate_route": logistics_path_data.get("alternate_route"),
                "shipping_method": logistics_path_data.get("shipping_method"),
                "premium_pct": logistics_path_data.get("premium_pct"),
                "mitigation_cost": logistics_path_data.get("mitigation_cost"),
                "net_savings_or_loss": logistics_path_data.get("net_savings_or_loss"),
                "estimated_transit_days": logistics_path_data.get("estimated_transit_days"),
                "detail": logistics_path_data.get("detail")
            }
        }

        return {
            "status": "success",
            "recommended_path": recommended_path,
            "options": options,
            "shared_context": {
                "original_order_value": finance_result.get("original_order_value") if isinstance(finance_result, dict) else None,
                "cost_of_delay_if_no_action": finance_result.get("cost_of_delay") if isinstance(finance_result, dict) else None,
                "delivery_date_forecast": date_result,
                "inventory_status": inventory_result,
                "risk_intelligence": web_result
            },
            "agent_logs": {
                "web_crawler": web_result,
                "supplier_check": supplier_check_result,
                "email_drafter": email_draft_result,
                "delivery_modifier": date_result,
                "inventory": inventory_result,
                "logistics": logistics_result,
                "finance": finance_result
            },
            "final_resolution": final_recommendation
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------
# 6. Diagnostics
# ---------------------------------------------------------
@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "history_records": history_collection.count(),
        "suppliers_loaded": len(suppliers_df) if suppliers_df is not None else 0,
        "materials_loaded": len(materials_df) if materials_df is not None else 0
    }


@app.get("/api/suppliers/{sku_id}")
def list_suppliers_for_sku(sku_id: str):
    if suppliers_df is None:
        return {"sku_id": sku_id, "suppliers": []}
    matches = suppliers_df[suppliers_df['sku_id'].astype(str).str.strip() == sku_id.strip()]
    return {
        "sku_id": sku_id,
        "material": get_material_description(sku_id),
        "suppliers": matches.to_dict('records')
    }