import os
import json
import asyncio
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import chromadb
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
# 1. Config & AI Models Setup (Kept on Groq)
# ---------------------------------------------------------
LLM_API_KEY = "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"
LLM_API_URL = "https://api.groq.com/openai/v1/chat/completions"

print("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize Vector DB
chroma_client = chromadb.Client()
history_collection = chroma_client.get_or_create_collection(name="supply_chain_history")

# ---------------------------------------------------------
# 2. Local CSV Data Lookups & RAG Setup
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
            print(f"✅ Successfully loaded {history_collection.count()} historical records into memory.")
        except Exception as e:
            print(f"⚠️ Error loading CSV. Make sure '{csv_file}' is uploaded: {e}")

def lookup_alternate_suppliers(sku_id: str) -> str:
    """Helper function to extract alternative suppliers for a specific SKU from local CSV."""
    csv_file = "alternate_suppliers.csv"
    if not os.path.exists(csv_file):
        return "No alternate supplier database found."
    try:
        df = pd.read_csv(csv_file)
        matches = df[df['sku_id'].astype(str) == str(sku_id)]
        if matches.empty:
            return f"No alternate suppliers found in database for SKU {sku_id}."
        return matches.to_string(index=False)
    except Exception as e:
        return f"Error reading alternate supplier database: {e}"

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
    """Agent 1's Tool: Scrapes real-time web results."""
    try:
        with DDGS() as ddgs:
            results = [r for r in ddgs.text(query, max_results=max_results)]
            return "\n".join([f"- {r.get('title')}: {r.get('body')}" for r in results])
    except Exception as e:
        return "Web search currently unavailable."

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
# 4. The Intelligent Agents (Routed by Groq Models)
# ---------------------------------------------------------

async def web_crawler_agent(event: SupplyChainEvent):
    """AGENT 1: Heavy Lifter (llama-3.3-70b-versatile)"""
    search_query = f"{event.source} weather local events supply chain disruptions news"
    live_web_data = await asyncio.to_thread(perform_web_search, search_query)
    
    system = "You are the Intelligence Agent. Output JSON with 'risk_score' (0-100), 'identified_factors' (list), and 'supply_impact_summary'."
    user = f"Supplier: {event.supplier} in {event.source}.\n\nLIVE WEB SEARCH RESULTS:\n{live_web_data}\n\nEvaluate the real-time risks to supply."
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")

async def delivery_date_agent(event: SupplyChainEvent, web_intelligence: dict):
    """AGENT 2: Heavy Lifter (llama-3.3-70b-versatile)"""
    history_query = f"Deliveries from {event.supplier} shipping from {event.source} to {event.destination}"
    historical_data = get_historical_context(history_query)

    system = "You are the Scheduling Agent. Output JSON with 'modified_delivery_date' (YYYY-MM-DD), 'estimated_delay_days' (integer), and 'justification'."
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
    """AGENT 3: Calculator (llama-3.1-8b-instant) - Fast and cheap"""
    system = "You are the Inventory Agent. Output JSON with 'days_of_stock_left' and 'stockout_warning'."
    user = f"SKU: {event.sku_id}. Stock: {event.current_stock}. Daily Demand: {event.daily_demand}."
    return await call_agent(system, user, model_name="llama-3.1-8b-instant")

async def logistics_agent(event: SupplyChainEvent, web_intelligence: dict):
    """AGENT 4: Heavy Lifter (llama-3.3-70b-versatile)"""
    history_query = f"Shipping to {event.destination}"
    historical_data = get_historical_context(history_query)

    system = "You are the Logistics Agent. Suggest alternate routes. Output JSON with 'alternate_route' and 'shipping_method'."
    user = f"Origin: {event.source}. Destination: {event.destination}.\n\nCurrent Disruptions to avoid: {web_intelligence}.\n\nPast Historical Logistics: {historical_data}\n\nSuggest the best alternative route."
    return await call_agent(system, user, model_name="llama-3.3-70b-versatile")

async def alternate_supplier_agent(event: SupplyChainEvent):
    """NEW AGENT 5: Sourcing Agent (llama-3.1-8b-instant) - Reads options from CSV"""
    raw_supplier_options = lookup_alternate_suppliers(event.sku_id)
    
    system = """You are the Sourcing Agent. Analyze alternative suppliers from the database and select one that can fulfill our exact volume requirements.
    
    CRITICAL RULES:
    1. Output strictly valid JSON.
    2. Set 'alternate_supplier_found' to true ONLY if there is a supplier with available_capacity >= required units. Otherwise, false.
    """
    user = f"""
    Required SKU: {event.sku_id}
    Required Units: {event.no_of_units}
    Current Disrupted Supplier: {event.supplier} (Rate: ${event.per_unit_rate}/unit)
    
    CANDIDATE SUPPLIERS FROM CSV REGISTRY:
    {raw_supplier_options}
    
    Select the best match that meets our capacity requirements.
    Format your response EXACTLY like this template:
    {{
      "alternate_supplier_found": true,
      "selected_supplier": "Supplier Name",
      "per_unit_rate": "12.50",
      "lead_time_days": 3,
      "justification": "Why this supplier was selected among alternatives."
    }}
    """
    return await call_agent(system, user, model_name="llama-3.1-8b-instant")

async def finance_agent(event: SupplyChainEvent, date_data: dict, logistics_data: dict, alternate_supplier_data: dict):
    """AGENT 6: Calculator (llama-3.1-8b-instant) - Updated to calculate alternate supplier metrics"""
    total_value = event.no_of_units * event.per_unit_rate
    system = '''You are the Finance Agent. Calculate the financial impact of delays versus changing routing or moving to an alternative vendor.
    
    CRITICAL RULES:
    1. You MUST output strictly valid JSON.
    2. Do NOT output mathematical formulas. Calculate the math in your head and output the final number.
    3. Output the costs as STRINGS (wrapped in quotes).
    
    Format your output EXACTLY like this template:
    {
      "cost_of_delay": "75000.00",
      "alternate_route_cost": "92000.50",
      "alternate_supplier_fulfillment_cost": "85000.00",
      "recommendation": "Your financial preference justification here."
    }'''
    user = f"""
    Order Value: ${total_value}. 
    Projected Delay: {date_data}. 
    Alternate Logistics: {logistics_data}.
    Alternate Supplier Choice: {alternate_supplier_data}.
    
    Calculate costs. If no alternate supplier was found, set 'alternate_supplier_fulfillment_cost' to 'N/A'.
    """
    return await call_agent(system, user, model_name="llama-3.1-8b-instant")

async def email_drafter_agent(event: SupplyChainEvent, alternate_supplier_data: dict):
    """NEW AGENT 7: Communications Agent (llama-3.1-8b-instant) - Drafts outreach email"""
    system = """You are the Communications Agent. Your job is to draft a professional, clear procurement inquiry email to an alternative supplier.
    
    CRITICAL RULES:
    1. Output strictly valid JSON.
    2. If 'alternate_supplier_found' is false, return empty strings for subject and body, and state 'skipped' in status.
    3. Use formal corporate tone. Leave placeholders for [Your Name] and [Your Company].
    """
    
    user = f"""
    Sourcing Selection Data: {alternate_supplier_data}
    Target SKU to purchase: {event.sku_id}
    Target Quantity needed: {event.no_of_units} units
    Destination Warehouse: {event.destination}
    
    Draft an email inquiring about placing an expedited order for these exact units.
    Format your response EXACTLY like this template:
    {{
      "status": "drafted",
      "email_subject": "Urgent Inventory & Supply Inquiry: SKU...",
      "email_body": "Dear Procurement Team..."
    }}
    """
    return await call_agent(system, user, model_name="llama-3.1-8b-instant")

# ---------------------------------------------------------
# 5. The Orchestrator Endpoint
# ---------------------------------------------------------
@app.post("/api/orchestrate-resolution")
async def orchestrate_supply_chain_issue(event: SupplyChainEvent):
    try:
        # Phase 1: Real-Time Intelligence Scrape
        web_result = await web_crawler_agent(event)
        
        # Phase 2: Parallel Strategy Ingestion (Now with Alternate Supplier lookup)
        date_result, inventory_result, logistics_result, alt_supplier_result = await asyncio.gather(
            delivery_date_agent(event, web_result),
            inventory_agent(event),
            logistics_agent(event, web_result),
            alternate_supplier_agent(event)
        )
        
        # Phase 3: Parallel Downstream Action (Financial Math & Writing Communications Drafts)
        finance_result, email_result = await asyncio.gather(
            finance_agent(event, date_result, logistics_result, alt_supplier_result),
            email_drafter_agent(event, alt_supplier_result)
        )

        # Phase 4: Executive Orchestration Synthesis
        system_orchestrator = (
            "You are the Chief Orchestrator. Output strictly in JSON with keys: "
            "'executive_summary', 'stay_with_supplier_analysis', 'alternate_route_analysis', "
            "'alternate_supplier_analysis', 'final_decision'."
        )
        user_orchestrator = f"""
        Web Intelligence: {web_result}
        Delivery Modification: {date_result}
        Inventory Status: {inventory_result}
        Logistics Routing: {logistics_result}
        Alternate Supplier Sourcing: {alt_supplier_result}
        Finance Validation: {finance_result}
        Prepared Email Draft: {email_result}
        """
        
        final_recommendation = await call_agent(system_orchestrator, user_orchestrator, model_name="llama-3.3-70b-versatile")

        # Returned JSON mapping out logs and final result
        return {
            "status": "success",
            "agent_logs": {
                "web_crawler": web_result,
                "delivery_modifier": date_result,
                "inventory": inventory_result,
                "logistics": logistics_result,
                "alternate_supplier_matcher": alt_supplier_result,
                "finance": finance_result,
                "email_drafter": email_result
            },
            "final_resolution": final_recommendation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))