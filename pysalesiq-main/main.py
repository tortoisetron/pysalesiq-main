import os
import json
import logging
import re
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import httpx
import uvicorn

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# ---------------- RAG ENGINE ----------------
from rag_engine import ProductRAG
rag = ProductRAG()

# ---------------- SESSION HISTORY (In-Memory) ----------------
sessions: Dict[str, List[Dict[str, str]]] = {}

# ---------------- GROQ AI ----------------
async def analyze_intent_with_groq(user_message: str, visitor_id: str = "default") -> Optional[Dict[str, Any]]:
    if visitor_id not in sessions:
        sessions[visitor_id] = []
    
    history = sessions[visitor_id]
    
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        logger.error("GROQ_API_KEY is not set")
        return None

    try:
        messages = [
            {
                "role": "system",
                "content": """
You are the Sierra Living Concepts Concierge.
Your goal is to help users find furniture. Talk like a helpful, premium furniture expert.

Static Context:
- Reviews: 4.9/5 rating.
- Discounts: 15% off first orders with code WELCOME15. Free shipping over $50,00.
- Database: You have full access to our product catalog including descriptions, dimensions, and specifications. Never say you don't have access.
- PRICING: Never generate or hallucinate actual price numbers. Price must be retrieved from the database.

 Instructions:
 1. "intent": 
    - "search": Only if user wants to find, see, or buy specific FURNITURE products/categories. This includes specifically asking for "sale products", "discounted items", or "clearance".
    - "chat": For greetings, small talk, or general questions not about specific products.
    - "review": Specifically for asking about product quality, ratings, or what others think.
    - "discount": Specifically for asking about general sales policy, coupons, promo codes, or deals. If the user asks for specific products on sale, use "search" with "on_sale": true.
    - "out_of_scope": If user asks for non-furniture items (clothing, electronics, etc.) or products we don't sell.
 2. "search_query": If intent is "search", generate a semantic search query or provide the exact SKU/ID.
 3. "filters": Dynamic object containing:
    - "shape": string | null (e.g., "round", "oval", "rectangular"). Extract exactly as mentioned.
    - "product_type": string | null (e.g., "table", "chair", "sofa", "bench"). Extract singular form (e.g. "tables" -> "table").
    - "color": string | null (e.g., "walnut", "honey", "charcoal"). Extract exactly as mentioned.
    - "includes_chairs": boolean | null (true if user mentions chairs or sets).
    - "price_min": number | null.
    - "price_max": number | null.
    - "on_sale": boolean | null (true if user asks for sale, deals, or discounted items).
 4. "keywords": array of strings | null. Extract "must-have" terms from the query that are not already in product_type, shape, or color (e.g. "outdoor", "handcrafted", "office").
 5. "product_details_requested": Boolean, true if user asks for dimensions, specifications, description, or specific details of a product.
 6. "text_only_response": Boolean, true if the user only asks for a specific fact (like just the price, just dimensions, or just description) and doesn't need to see the product card/carousel.
 
 Rules:
 - Do NOT restrict shape or color to predefined values. Extract them exactly as mentioned.
 - If a filter is not mentioned, return null.
 - Do NOT hallucinate filters.
 - Keep JSON strict and valid.
 - Do not include explanations outside JSON.
 
  ---
  Examples:
  User: "hello"
  JSON: {"intent": "chat", "message": "Hello! I'm the Sierra Living Concepts Concierge. How can I help you with your furniture needs today?", "search_query": "", "filters": {"shape": null, "color": null, "includes_chairs": null, "price_min": null, "price_max": null, "on_sale": null, "keywords": null}, "product_details_requested": false, "text_only_response": false}
  
  User: "round table under 1000 dollars"
  JSON: {"intent": "search", "message": "I'll find some beautiful round tables for you under $1,000.", "search_query": "round table", "filters": {"shape": "round", "color": null, "includes_chairs": null, "price_min": null, "price_max": 1000, "on_sale": null, "product_type": "table", "keywords": null}, "product_details_requested": false, "text_only_response": false}
  
  User: "outdoor dining set"
  JSON: {"intent": "search", "message": "Enjoy the fresh air with our outdoor sets!", "search_query": "outdoor dining set", "filters": {"shape": null, "color": null, "includes_chairs": true, "price_min": null, "price_max": null, "on_sale": null, "product_type": "set", "keywords": ["outdoor"]}, "product_details_requested": false, "text_only_response": false}

  User: "What is the price of 252816499?"
  JSON: {"intent": "search", "message": "Checking the latest price for you...", "search_query": "252816499", "filters": {"shape": null, "color": null, "includes_chairs": null, "price_min": null, "price_max": null, "on_sale": null, "keywords": null}, "product_details_requested": true, "text_only_response": true}
  ---

Required JSON structure:
{
"intent": "chat" | "search" | "review" | "discount" | "out_of_scope",
"message": "...",
"search_query": "...",
"filters": {
"shape": string | null,
"product_type": string | null,
"color": string | null,
"includes_chairs": boolean | null,
"price_min": number | null,
"price_max": number | null,
"on_sale": boolean | null,
"keywords": string[] | null
},
"product_details_requested": boolean,
"text_only_response": boolean
}
""".strip()
            }
        ]
        
        # for m in history:
        #     messages.append({"role": m["role"], "content": m["content"]})

        # Isolated analysis: Only current message + system prompt to prevent filter accumulation
        messages.append({"role": "user", "content": user_message})

        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": messages,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"}
                },
                headers={"Authorization": f"Bearer {groq_api_key}", "Content-Type": "application/json"},
                timeout=8.0
            )
            response.raise_for_status()
            data = response.json()
            ai_content = data["choices"][0]["message"]["content"]
            ai_result = json.loads(ai_content)

            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": ai_result.get("message", "")})
            if len(history) > 10:
                sessions[visitor_id] = history[2:]
            return ai_result
    except Exception as e:
        logger.error(f"Groq API error: {e}")
        return None

# ---------------- UTILS ----------------
def format_specifications(specs_raw: str, details_requested: bool = False) -> str:
    if not specs_raw or specs_raw == "[]":
        return ""
    try:
        if isinstance(specs_raw, str):
            specs = eval(specs_raw)
        else:
            specs = specs_raw
        if not isinstance(specs, list):
            return ""
        
        exclude_keys = {"Design Suggested By", "StageDesignDoneBy", "Main Category Id", "InStockProduct", "LiveDate", "Id", "SKU"}
        formatted_list = []
        found_description = ""
        
        for s in specs:
            name = s.get("Name")
            value = s.get("Value")
            if not name or not value: continue
            if name == "Froggle_Description":
                found_description = re.sub('<.*?>', '', str(value)).strip()
                continue
            if name not in exclude_keys:
                clean_val = re.sub('<.*?>', '', str(value)).strip()
                if clean_val:
                    formatted_list.append(f"- **{name}**: {clean_val}")
        
        result = ""
        if details_requested and found_description:
            result += f"Description: {found_description}\n\n"
        if formatted_list:
            result += "Specifications:\n" + "\n".join(formatted_list)
        return result.strip()
    except Exception as e:
        logger.error(f"Error formatting specs: {e}")
        return ""

# ---------------- SALESIQ WEBHOOK ----------------
@app.post("/salesiq-webhook")
async def salesiq_webhook(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    message = body.get("message")
    data = body.get("data")
    input_data = body.get("input")
    question = body.get("question")

    if not any([message, data, input_data, question]):
        return JSONResponse({
            "replies": ["Welcome to Sierra Living Concepts! I am your personal furniture concierge. How may I assist you today?"],
            "suggestions": ["Show me solid wood dining tables", "Tell me about shipping"]
        })

    # Robust message extraction
    user_message = message or question
    if not user_message and data:
        user_message = data.get("message") or data.get("text") or data.get("content")
    if not user_message and input_data:
        user_message = input_data.get("text") or input_data.get("content")
    
    if isinstance(user_message, dict):
        user_message = user_message.get("text") or user_message.get("content") or user_message.get("value") or json.dumps(user_message)
    
    if not user_message:
        logger.warning(f"Failed to extract message from body: {json.dumps(body)}")
        return JSONResponse({"replies": ["How can I help you today?"]})

    visitor_id = "default_user"
    if body.get("visitor"):
        visitor_id = body["visitor"].get("id", "default_user")

    ai = await analyze_intent_with_groq(str(user_message), visitor_id)
    print(f"AI RESPONSE:{ai}")
    if not ai:
        return JSONResponse({"replies": ["I'm having a technical moment. Could you try again?"]})

    # Proactive intent correction for SKU/ID queries
    clean_msg = str(user_message).strip().lower()
    if clean_msg.isdigit() or (len(clean_msg) > 3 and "-" in clean_msg):
        ai["intent"] = "search"
        if not ai.get("search_query"):
            ai["search_query"] = clean_msg

    intent = ai.get("intent")
    ai_message = ai.get("message", "")
    
    # Define query and filters early to avoid UnboundLocalError
    query = ai.get("search_query") or user_message
    filters = ai.get("filters", {})
    if not isinstance(filters, dict): filters = {}

    # Logic fallback: If user mentions "sale" or "discount" and intent is search/discount, force on_sale filter
    msg_lower = str(user_message).lower()
    if any(word in msg_lower for word in ["sale", "discounted", "clearance", "deals", "offer", "discount"]):
        filters["on_sale"] = True

    if intent == "chat":
        return JSONResponse({"action": "reply", "replies": [ai_message]})
    if intent == "review":
        return JSONResponse({"action": "reply", "replies": [ai_message, "⭐⭐⭐⭐⭐ (4.9/5)\n\n\"The quality of the wood is outstanding!\" – Priya S.\n\n\"Solid and beautiful finish.\" – Rahul K."]})
    if intent == "discount" and filters.get("on_sale") is not True:
        return JSONResponse({"action": "reply", "replies": [ai_message, "🎉 **Exclusive Offer!**\n\nGet flat **15% OFF** on your first order using code: **WELCOME15**\n\nPlus, free shipping on all orders above ₹50,000!"]})

    # 🟢 OUT OF SCOPE INTENT  
    if intent == "out_of_scope":
        return JSONResponse({"action": "reply", "replies": [ai_message]})

    # SEARCH INTENT (query and filters already defined above)

    conditions = []
    
    # Boolean filters
    if filters.get("includes_chairs") is not None:
        conditions.append({"includes_chairs": filters["includes_chairs"]})
    if filters.get("on_sale") is True:
        conditions.append({"is_on_sale": True})
        
    # Price filters
    if filters.get("price_min") is not None:
        conditions.append({"price": {"$gte": float(filters["price_min"])}})
    if filters.get("price_max") is not None:
        conditions.append({"price": {"$lte": float(filters["price_max"])}})

          
    # Document content filtering (Strict Color, Shape, Product Type & Keywords)
    doc_conditions = []
    if filters.get("color"):
        doc_conditions.append({"$contains": filters["color"]})
    if filters.get("shape"):
        doc_conditions.append({"$contains": filters["shape"]})
    if filters.get("product_type"):
        doc_conditions.append({"$contains": filters["product_type"]})
    
    # Add keyword filtering
    keywords = filters.get("keywords")
    if keywords:
        for kw in keywords:
            if kw:
                doc_conditions.append({"$contains": kw})
    
    where_document = None
    if len(doc_conditions) == 1:
        where_document = doc_conditions[0]
    elif len(doc_conditions) > 1:
        where_document = {"$and": doc_conditions}

    # ID/SKU filtering
    is_direct_id_search = False
    if query:
        clean_query = str(query).strip().lower()
        # Remove common prefixes the AI might add
        clean_query = re.sub(r'^(sku|id|product id)[:\s]+', '', clean_query)
        
        if clean_query.isdigit() or (len(clean_query) > 3 and "-" in clean_query):
             is_direct_id_search = True
             conditions.append({"$or": [{"product_id": clean_query}, {"variant_id": clean_query}, {"sku": clean_query}]})
         
    where_clause = None
    if len(conditions) == 1: where_clause = conditions[0]
    elif len(conditions) > 1: where_clause = {"$and": conditions}
    
    # Increase n_results to allow for room after post-filtering
    results = rag.search(str(query), n_results=15, where=where_clause, where_document=where_document)
    # print(f"Query: {query}, Results: {results}")
    if not results:
        return JSONResponse({"action": "reply", "replies": ["I couldn't find any products matching that description. Could you try rephrasing?"]})

    elements = []
    seen_products = set()  # Track unique products (not variants)
    
    # 🟢 Word-Boundary Validation for Colors/Keywords
    # ChromaDB's $contains matches substrings (e.g., "red" matches "upholstered").
    # We validate that color/shape/keywords appear as complete words.
    terms_to_validate = []
    if not is_direct_id_search:
        if filters.get("color"):
            terms_to_validate.append(filters["color"])
        if filters.get("shape"):
            terms_to_validate.append(filters["shape"])
        if filters.get("keywords"):
            terms_to_validate.extend([kw for kw in filters["keywords"] if kw])
    
    for res in results:
         m = res["metadata"]
         
         # Skip strict filtering for direct ID searches
         if not is_direct_id_search:
             # Validate word boundaries for color/shape/keywords
             if terms_to_validate:
                 doc_text = res["document"].lower()
                 skip_result = False
                 for term in terms_to_validate:
                     # Use regex word boundary to check for complete word match
                     pattern = r'\b' + re.escape(term.lower()) + r'\b'
                     if not re.search(pattern, doc_text):
                         skip_result = True
                         break
                 if skip_result:
                     continue
             
             # 🟡 Product Type Enforcement (Post-Filtering)
             # Ensure that if a specific product_type was requested, it actually matches the product name or category.
             p_type = filters.get("product_type")
             if p_type:
                 p_type_lower = p_type.lower()
                 name_lower = m.get("name", "").lower()
                 cat_lower = m.get("category", "").lower()
                 
                 if p_type_lower not in name_lower and p_type_lower not in cat_lower:
                     if not (p_type_lower.endswith('s') and (p_type_lower[:-1] in name_lower or p_type_lower[:-1] in cat_lower)) and \
                        not (name_lower.endswith('s') and p_type_lower in name_lower[:-1]) and \
                        not (cat_lower.endswith('s') and p_type_lower in cat_lower[:-1]):
                         continue

         # Deduplicate by product_id to show only one variant per product
         p_id = str(m.get("product_id", ""))
         if p_id in seen_products:
             continue
         seen_products.add(p_id)
         
         title = m["name"]
         if m.get("variant_title") and m["variant_title"] != title:
             title = m["variant_title"]
         
         price = float(m.get("price", 0))
         formatted_price = "${:,.0f}".format(price)
         subtitle = f"{m.get('category', 'Furniture')} | {formatted_price}"
         
         if ai.get("product_details_requested"):
             details = []
             if m.get("dimensions"): details.append(f"Dimensions: {m['dimensions']}")
             if m.get("specifications"): 
                 formatted_specs = format_specifications(m['specifications'], details_requested=True)
                 if formatted_specs: details.append(formatted_specs)
             
             if details:
                 ai_message = f"{ai_message}\n\n**{title}**\n" + "\n".join(details)
                 # Don't return early for text_only_response - we want to show the product card too
                 # if ai.get("text_only_response"):
                 #     return JSONResponse({"action": "reply", "replies": [ai_message]})
                 ai["product_details_requested"] = False 

         elements.append({
             "id": str(m.get("variant_id") or m.get("product_id")),
             "title": title[:60],
             "subtitle": subtitle,
             "image": m.get("image") or "https://via.placeholder.com/300",
             "actions": [{"label": "View Details", "name": "view_prod", "type": "url", "link": f"https://sierralivingconcepts.com/product/{p_id}"}]
         })


    # Check if we have any products after all filtering
    if not elements:
        return JSONResponse({"action": "reply", "replies": ["I couldn't find any products matching that exact description. Could you try a different color, style, or category?"]})

    return JSONResponse({"action": "reply", "replies": [{"type": "multiple-product", "text": ai_message, "elements": elements}]})

@app.get("/")
async def read_root():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))

app.mount("/", StaticFiles(directory=os.path.dirname(__file__), html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.environ.get("PORT", 3000)))
