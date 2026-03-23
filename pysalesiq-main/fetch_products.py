import requests
import csv
import time

API_URL = "https://vercel-node-proxy.vercel.app/api/products/feed"

def fetch_products():
    page_number = 1
    all_products = []
    target_count = 500  # Aim for 400-500 products

    while len(all_products) < target_count:
        print(f"Fetching page {page_number}...")
        try:
            response = requests.get(
                API_URL,
                params={"pageNumber": page_number}
            )
            response.raise_for_status()
            products = response.json()
            
            if not products:
                print("No more products found.")
                break

            all_products.extend(products)
            print(f"Fetched {len(products)} products. Total: {len(all_products)}")
            
            page_number += 1
            time.sleep(1) # Be nice to the API

        except requests.exceptions.RequestException as e:
            print(f"Error fetching page {page_number}: {e}")
            break

    return all_products

def save_to_csv(products, filename="products.csv"):
    if not products:
        print("No products to save.")
        return

    # Extract all possible keys from products for CSV header
    fieldnames = set()
    for p in products:
        fieldnames.update(p.keys())
    
    fieldnames = sorted(list(fieldnames))

    with open(filename, mode='w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for product in products:
            writer.writerow(product)
    
    print(f"Saved {len(products)} products to {filename}")

if __name__ == "__main__":
    products = fetch_products()
    if products:
        save_to_csv(products)
