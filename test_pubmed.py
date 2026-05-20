# test_pubmed.py
import asyncio
from src.external_apis.pubmed import PubMedClient

def test_api():
    print("--- TESTING PUBMED API FETCH ---")
    client = PubMedClient()
    # Search for a highly specific query
    result = client.search(term="Urolithin A Mitochondrial Biogenesis", max_results=2)
    
    print(f"Total Results Found: {result.total_count}")
    print(f"Articles Fetched: {len(result.articles)}")
    
    for i, article in enumerate(result.articles):
        print(f"\n[ARTICLE {i+1}]")
        print(f"PMID: {article.pmid}")
        print(f"Title: {article.title}")
        print(f"Abstract Length: {len(article.abstract)} chars")
        print(f"Abstract Snippet: {article.abstract}...")

if __name__ == "__main__":
    test_api()
