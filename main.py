import json
import asyncio
import csv
import urllib.request
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from duckduckgo_search import DDGS

# ---------------------------------------------------------
# 1. Config & Data Setup
# ---------------------------------------------------------
# Hardcoded API key as requested
LLM_API_KEY = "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"
LLM_API_URL = "https://api.groq.com/openai/v1/chat/completions"

SHIPPING_PREMIUM_BY_METHOD = {
    "air":          0.35,
    "express_road": 0.18,
    "rail":         0.14,
    "sea":          0.10,
    "road":         0.08,
}

# In-memory storage (lightweight replacements for Pandas & ChromaDB)
history_data = []
suppliers_data = []
materials_data = []


# ---------------------------------------------------------
# 2. Lifespan Setup (Lightweight Data Loading)
# ---------------------------------------------------------
def load_csv_data(filename: str) -> list:
    """Helper to load CSV rows into a list of dictionaries."""
    try:
        with open(filename, mode='r', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    except Exception as e:
        print(f"⚠️ Error loading {filename}: {e}")
        return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global history_data, suppliers_data, materials_data
    
    print("Loading historical data...")
    history_data = load_csv_data("supply_chain_history.csv")
    print(f"✅ Loaded {len(history_data)} historical records into memory.")

    suppliers_data = load_csv_data("suppliers.csv")
    materials_data = load_csv_data("materials.csv")
    
    n_sku = len(set(s.get('sku_id') for s in suppliers_data if s.get('sku_id')))
    n_sup = len(set(s.get('supplier_name') for s in suppliers_data if s.get('supplier_name')))
    print(f"✅ Loaded {len(suppliers_data)} supplier rows | {n_sup} suppliers | {n_sku} SKUs.")
    
    yield


app = FastAPI(
    title="Supply Chain Agentic AI Orchestrator (Lightweight Edition)",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    """Lightweight RAG: Uses token keyword overlap instead of heavy embedding models."""
    if not history_data:
        return "No historical context available."
    
    query_words = set(query_text.lower().split())
    scored_docs = []
    
    for row in history_data:
        doc_text = (f"Historical Shipment - Supplier: {row.get('supplier')}. "
                    f"Route: {row.get('source')} to {row.get('destination')}. "
                    f"SKU: {row.get('sku_id')} ({row.get('no_of_units')} units at ${row.get('per_unit_rate')}/unit). "
                    f"Delivery Date: {row.get('delivery_date')}.")
        
        doc_words = set(doc_text.lower().split())
        score = len(query_words.intersection(doc_words))
        scored_docs.append((score, doc_text))
        
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    top_docs = [doc for score, doc in scored_docs[:n_results] if score > 0]
    
    return "\n".join(top_docs) if top_docs else "No relevant past events found."


def perform_web_search(query: str, max_results: int = 3) -> str:
    try:
        with DDGS() as ddgs:
            results = [r for r in ddgs.text(query, max_results=max_results)]
            return "\n".join([f"- {r.get('title')}: {r.get('body')}" for r in results])
    except Exception:
        return "Web search currently unavailable."


def find_alternate_suppliers(sku_id: str, current_supplier: str) -> list:
    return [
        s for s in suppliers_data 
        if str(s.get('sku_id', '')).strip() == str(sku_id).strip()
        and str(s.get('supplier_name', '')).strip().lower() != current_supplier.strip().lower()
    ]


def get_material_description(sku_id: str) -> str:
    for m in materials_data:
        if str(m.get('sku_id', '')).strip() == str(sku_id).strip():
            return m.get('material_description', f"Material for {sku_id}")
    return f"Material for {sku_id}"


def _make_llm_request(payload: dict, headers: dict) -> dict:
    """Helper to make HTTP requests using the standard library instead of external dependencies."""
    req = urllib.request.Request(
        LLM_API_URL, 
        data=json.dumps(payload).encode('utf-8'), 
        headers=headers, 
        method='POST'
    )
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read().decode('utf-8'))


async def call_agent(system_prompt: str, user_prompt: str, model_name: str, expect_json: bool = True) -> dict:
    # Added a valid User-Agent to ensure Cloudflare doesn't block the request with a 403 Forbidden error
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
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

    try:
        response_data = await asyncio.to_thread(_make_llm_request, payload, headers)
        return json.loads(response_data['choices'][0]['message']['content'])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent failed: {str(e)}")


# ---------------------------------------------------------
# 4. The Intelligent Agents
# ---------------------------------------------------------
async def web_crawler_agent(event: SupplyChainEvent):
    search_query = f"{event.source} weather local events supply chain disruptions news"
    live_web_data = await asyncio.to_thread(perform_web_search, search_query)

    system = ("You are the Intelligence Agent. Output JSON with 'risk_score' (0-100), "
              "'identified_factors' (list), and 'supply_impact_summary'.")
    user = (f"Supplier: {event.supplier} in {event.source}.\n\n"
            f"LIVE WEB SEARCH RESULTS:\n{live_web_data}\n\n"
            f"Evaluate the real-time risks to supply.")
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


async def supplier_check_agent(event: SupplyChainEvent, web_intelligence: dict):
    material_desc = get_material_description(event.sku_id)
    alternates = find_alternate_suppliers(event.sku_id, event.supplier)

    if not alternates:
        return {
            "alternate_supplier_found": False,
            "candidates_checked": 0,
            "material": material_desc,
            "selected_supplier": None,
            "reasoning": f"No alternate suppliers registered for SKU {event.sku_id}."
        }

    candidates_text = "\n".join([
        f"- {s.get('supplier_name')} ({s.get('location', 'N/A')}): "
        f"lead_time={s.get('lead_time_days')} days, rate=${s.get('per_unit_rate')}/unit, "
        f"reliability={s.get('reliability_score')}, capacity={s.get('capacity_units_per_month', 'unknown')} units"
        for s in alternates
    ])

    selection_system = """You are the Supplier Sourcing Agent. Select the BEST alternate supplier from the candidates.
Output strictly valid JSON:
{
  "selected_supplier_name": "exact name from candidates",
  "selection_justification": "1-2 sentence reasoning",
  "feasibility": "feasible | tight | infeasible"
}"""
    selection_user = f"""
SKU: {event.sku_id} — {material_desc}
Units required: {event.no_of_units}
Original supplier ({event.supplier}) risk context: {json.dumps(web_intelligence)}
CANDIDATES:\n{candidates_text}
"""
    selection = await call_agent(selection_system, selection_user, model_name="llama-3.3-70b-versatile")
    selected_name = (selection.get('selected_supplier_name') or '').strip().lower()
    
    selected_record = next(
        (s for s in alternates if str(s.get('supplier_name', '')).strip().lower() == selected_name), 
        None
    )
    
    if not selected_record:
        return {"alternate_supplier_found": False, "candidates_checked": len(alternates), "selected_supplier": None}

    return {
        "alternate_supplier_found": True,
        "candidates_checked": len(alternates),
        "material": material_desc,
        "selected_supplier": {
            "name": str(selected_record.get('supplier_name')),
            "location": str(selected_record.get('location', '')),
            "per_unit_rate": float(selected_record.get('per_unit_rate', 0)),
            "lead_time_days": int(selected_record.get('lead_time_days', 0)),
            "reliability_score": float(selected_record.get('reliability_score', 0)),
            "capacity_units_per_month": int(selected_record.get('capacity_units_per_month', 0)),
            "feasibility": selection.get('feasibility'),
            "justification": selection.get('selection_justification')
        }
    }


async def email_draft_agent(event: SupplyChainEvent, supplier_data: dict):
    if not supplier_data or not supplier_data.get("alternate_supplier_found"):
        return {"available": False, "subject": "N/A", "body": "No alternative supplier selected."}
    
    sel = supplier_data.get("selected_supplier", {})
    system = """You are the Procurement Communications Agent. Output strictly valid JSON:
{
  "available": true,
  "subject": "Urgent: Supply Capacity Inquiry - SKU [ID]",
  "body": "Email body content here..."
}"""
    user = f"Target: {sel.get('name')}. Required: {event.no_of_units} units of {event.sku_id}. Draft an inquiry."
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


async def delivery_date_agent(event: SupplyChainEvent, web_intelligence: dict):
    historical_data = get_historical_context(f"Deliveries from {event.supplier} shipping to {event.destination}")
    system = ("You are the Scheduling Agent. Output JSON with 'modified_delivery_date', "
              "'estimated_delay_days', and 'justification'.")
    user = f"Original Date: {event.delivery_date}. History: {historical_data}. Risks: {web_intelligence}."
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


async def inventory_agent(event: SupplyChainEvent):
    if event.daily_demand <= 0:
        return {"sku_id": event.sku_id, "days_of_stock_left": None, "severity": "none"}

    days_left = event.current_stock // event.daily_demand
    severity = "critical" if days_left < 3 else "high" if days_left < 7 else "moderate" if days_left < 14 else "low"

    return {
        "sku_id": event.sku_id,
        "current_stock": event.current_stock,
        "daily_demand": event.daily_demand,
        "days_of_stock_left": days_left,
        "severity": severity,
        "computed_by": "deterministic_python"
    }


async def logistics_agent(event: SupplyChainEvent, web_intelligence: dict):
    methods_csv = ", ".join(SHIPPING_PREMIUM_BY_METHOD.keys())
    system = f"""You are the Logistics Agent. Output strictly valid JSON:
{{
  "alternate_route": "Route description",
  "shipping_method": "MUST be EXACTLY one of: {methods_csv}",
  "estimated_transit_days": <integer>,
  "justification": "1-2 sentences"
}}"""
    user = f"Origin: {event.source}. Destination: {event.destination}. Risks: {web_intelligence}. Suggest alternative route."
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")


def _parse_int(value, default: int = 0) -> int:
    try:
        return int(''.join(filter(str.isdigit, str(value)))) if str(value) else default
    except ValueError:
        return default


async def finance_agent(event: SupplyChainEvent, date_data: dict, inventory_data: dict, logistics_data: dict, supplier_data: dict):
    original_order_value = round(event.no_of_units * event.per_unit_rate, 2)
    delay_days = _parse_int(date_data.get("estimated_delay_days"))
    days_of_stock_left = _parse_int(inventory_data.get("days_of_stock_left"))

    stockout_days = max(0, delay_days - days_of_stock_left)
    cost_of_delay = round((original_order_value * 0.005 * delay_days) + (original_order_value * 0.02 * stockout_days), 2)

    supplier_path = {"available": False}
    if supplier_data and supplier_data.get("alternate_supplier_found"):
        sel = supplier_data.get("selected_supplier", {})
        alt_rate = float(sel.get("per_unit_rate", event.per_unit_rate))
        alt_val = round(event.no_of_units * alt_rate, 2)
        supplier_path = {
            "available": True,
            "supplier_name": sel.get("name"),
            "mitigation_cost": round(alt_val - original_order_value, 2),
            "net_savings_or_loss": round(cost_of_delay - (alt_val - original_order_value), 2)
        }

    method = logistics_data.get('shipping_method', 'road').lower().replace(' ', '_').replace('-', '_')
    method = method if method in SHIPPING_PREMIUM_BY_METHOD else "road"
    
    premium_pct = SHIPPING_PREMIUM_BY_METHOD[method]
    logistics_cost = round(original_order_value * premium_pct, 2)
    
    logistics_path = {
        "available": True,
        "shipping_method": method,
        "mitigation_cost": logistics_cost,
        "net_savings_or_loss": round(cost_of_delay - logistics_cost, 2)
    }

    candidates = [("alternate_logistics", logistics_path["net_savings_or_loss"])]
    if supplier_path["available"]:
        candidates.append(("alternate_supplier", supplier_path["net_savings_or_loss"]))

    recommended_path, best_net = max(candidates, key=lambda x: x[1])
    recommended_path = "stay_with_current_supplier" if best_net < 0 else recommended_path

    system = '''You are the Finance Agent. Output strictly valid JSON with this exact shape:
{
  "original_order_value": "<copy precomputed>",
  "cost_of_delay": "<copy precomputed>",
  "recommendation": "Summary comparison narrative sentence."
}'''
    user = f"Value: {original_order_value:.2f}, Delay Cost: {cost_of_delay:.2f}. Rec: {recommended_path}"
    llm_resp = await call_agent(system, user, model_name="llama-3.1-8b-instant")
    
    llm_resp.update({
        "recommended_path": recommended_path,
        "paths": {"alternate_supplier": supplier_path, "alternate_logistics": logistics_path}
    })
    return llm_resp


# ---------------------------------------------------------
# 5. The Orchestrator Endpoint
# ---------------------------------------------------------
@app.post("/api/orchestrate-resolution")
async def orchestrate_supply_chain_issue(event: SupplyChainEvent):
    try:
        web_result = await web_crawler_agent(event)

        supplier_check_result, date_result, inventory_result, logistics_result = await asyncio.gather(
            supplier_check_agent(event, web_result),
            delivery_date_agent(event, web_result),
            inventory_agent(event),
            logistics_agent(event, web_result)
        )

        finance_result, email_draft_result = await asyncio.gather(
            finance_agent(event, date_result, inventory_result, logistics_result, supplier_check_result),
            email_draft_agent(event, supplier_check_result)
        )

        recommended_path = finance_result.get("recommended_path", "alternate_logistics")

        system_orchestrator = """You are the Chief Orchestrator. Synthesize a final executive decision.
Output strictly valid JSON with keys:
- 'executive_summary': Overview
- 'recommended_path': 'alternate_supplier' | 'alternate_logistics' | 'stay_with_current_supplier'
- 'final_decision': Clear string statement.
- 'action_items': list of specific steps."""
        user_orchestrator = f"Path: {recommended_path}\nWeb: {web_result}\nSupplier: {supplier_check_result}"
        final_recommendation = await call_agent(system_orchestrator, user_orchestrator, model_name="llama-3.3-70b-versatile")

        return {
            "status": "success",
            "recommended_path": recommended_path,
            "final_resolution": final_recommendation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "history_records": len(history_data),
        "suppliers_loaded": len(suppliers_data)
    }