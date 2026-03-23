import os
import csv
import json
import logging
import re
import ast
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.utils import embedding_functions

# Use a persistent storage path for ChromaDB
CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")

class ProductRAG:
    def __init__(self, collection_name: str = "product_catalog"):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        
        # SentenceTransformerEmbeddingFunction uses the HuggingFace model 'all-MiniLM-L6-v2' by default.
        # However, for better control and performance, let's use the local model explicitly.
        # self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            # embedding_function=self.embedding_fn
        )
        
        if self.collection.count() == 0:
            logging.info("Vector database empty. Starting ingestion from CSV...")
            self.ingest_csv("products.csv")
            logging.info(f"Ingestion complete. Total documents in collection: {self.collection.count()}")
        else:
            logging.info(f"Index exists with {self.collection.count()} documents. Skipping ingestion.")

    def ingest_csv(self, file_path: str):
        if not os.path.exists(file_path):
            logging.error(f"File not found: {file_path}")
            return

        def clean_html(raw):
            if not raw: return ""
            return re.sub(r'<.*?>', ' ', str(raw)).strip()

        def parse_json(s):
            try: return ast.literal_eval(s) if s else None
            except: return None

        with open(file_path, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            documents, metadatas, ids = [], [], []

            for row in reader:
                p_id = row.get("Id", "")
                name = row.get("Name", "")
                desc = clean_html(row.get("FullDescription", ""))
                sku = row.get("Sku", "")
                
                # Dynamic Attribute Extraction Source
                specs_raw = row.get("Specifications", "")
                clean_specs = clean_html(specs_raw)
                dims = clean_html(row.get("Dimensions", ""))
                
                # Price Parsing
                price_data = parse_json(row.get("ProductPrice")) or {}
                price = float(price_data.get("PriceValue", 0))
                old_price = float(price_data.get("OldPriceValue", 0))
                on_sale = old_price > 0
                
                # Category parsing
                cat_data = parse_json(row.get("MainCategory"))
                if isinstance(cat_data, list) and cat_data:
                    category = cat_data[0].get("Name", "Furniture")
                elif isinstance(cat_data, dict):
                    category = cat_data.get("Name", "Furniture")
                else:
                    category = "Furniture"
                
                # Image
                pic_data = parse_json(row.get("PictureModels"))
                image = pic_data[0].get("ImageUrl", "") if isinstance(pic_data, list) and pic_data else ""

                # Includes Chairs logic
                def check_chairs(t, d):
                    combined = f"{t} {d}".lower()
                    return bool(re.search(r'\bset\b', combined)) or "with chairs" in combined

                # --- Main Product ---
                attr_text = f"{name} {desc} {clean_specs}".strip()
                
                metadatas.append({
                    "product_id": p_id,
                    "variant_id": None,
                    "sku": sku,
                    "name": name,
                    "category": category,
                    "price": price,
                    "old_price": old_price,
                    "is_on_sale": on_sale,
                    "includes_chairs": check_chairs(name, desc),
                    "attributes_text": attr_text,
                    "dimensions": dims,
                    "specifications": clean_specs,
                    "image": image
                })
                documents.append(attr_text)
                ids.append(f"prod_{p_id}")

                # --- Variants ---
                variants = parse_json(row.get("Variants")) or []
                for v in variants:
                    v_id = str(v.get("Id", ""))
                    v_title = v.get("VariantTitle", "") or v.get("Name", "") or name
                    v_sku = v.get("ManufacturerPartNumber", "") or v.get("Sku", "") or sku
                    v_price = float(v.get("PriceValue", 0)) or price
                    v_dims = clean_html(v.get("Dimension", dims))
                    
                    v_attr_text = f"{name} {v_title} {desc} {clean_specs}".strip()
                    
                    metadatas.append({
                        "product_id": p_id,
                        "variant_id": v_id,
                        "sku": v_sku,
                        "name": name,
                        "category": category,
                        "price": v_price,
                        "old_price": old_price,
                        "is_on_sale": on_sale,
                        "includes_chairs": check_chairs(v_title, desc),
                        "attributes_text": v_attr_text,
                        "dimensions": v_dims,
                        "specifications": clean_specs,
                        "image": image
                    })
                    documents.append(v_attr_text)
                    ids.append(f"var_{v_id}")

            # Batch Upsert
            for i in range(0, len(documents), 100):
                self.collection.upsert(
                    documents=documents[i:i+100],
                    metadatas=metadatas[i:i+100],
                    ids=ids[i:i+100]
                )

    def search(self, query: str, n_results: int = 5, where: Optional[Dict[str, Any]] = None, where_document: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            where_document=where_document
        )

        parsed_results = []
        if results['documents']:
            for i in range(len(results['documents'][0])):
                parsed_results.append({
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "score": results['distances'][0][i]
                })
        return parsed_results

if __name__ == "__main__":
    # Test the RAG engine
    logging.basicConfig(level=logging.INFO)
    rag = ProductRAG()
    
    test_query = "large dining table for 8 people"
    print(f"\nQuery: {test_query}")
    results = rag.search(test_query, n_results=5)
    for res in results:
        m = res['metadata']
        print(f"- [{res['score']:.4f}] {m.get('name')} ({m.get('variant_title')}) - ${m.get('price')}")
