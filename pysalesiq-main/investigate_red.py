import asyncio
import os
import json
from main import analyze_intent_with_groq, rag

async def investigate_red_products():
    query = "show me red product"
    print(f"\n--- Investigating Query: {query} ---")
    ai_result = await analyze_intent_with_groq(query)
    if not ai_result:
        print("Failed to get AI result.")
        return
        
    print(f"AI Intent: {ai_result.get('intent')}")
    print(f"AI Message: {ai_result.get('message')}")
    filters = ai_result.get('filters', {})
    print(f"Filters: {json.dumps(filters, indent=2)}")
    
    # Build document conditions
    doc_conditions = []
    if filters.get("color"):
        doc_conditions.append({"$contains": filters["color"]})
    if filters.get("shape"):
        doc_conditions.append({"$contains": filters["shape"]})
    if filters.get("product_type"):
        doc_conditions.append({"$contains": filters["product_type"]})
    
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
    
    print(f"Where Document: {where_document}")
    
    # Run search
    search_query = ai_result.get("search_query") or query
    results = rag.search(str(search_query), n_results=10, where_document=where_document)
    
    print(f"\nFound {len(results)} results:")
    for i, res in enumerate(results):
        m = res['metadata']
        name = m.get('name', '')
        
        # Check if 'red' appears in the document
        doc_text = res['document'].lower()
        red_pos = doc_text.find('red')
        
        print(f"\n{i+1}. {name}")
        if red_pos != -1:
            start = max(0, red_pos - 40)
            end = min(len(doc_text), red_pos + 40)
            print(f"   'red' found at position {red_pos}: '...{res['document'][start:end]}...'")
        else:
            print(f"   WARNING: 'red' NOT found in document!")

if __name__ == "__main__":
    asyncio.run(investigate_red_products())
