import sys
sys.path.append('.')
from src.external_apis.pubmed import PubMedClient
pm = PubMedClient()
results = pm.search('cellular senescence aging', max_results=3)
print(len(results), 'results')
for i, r in enumerate(results):
    print(f"{i+1}: {r['title']} - {r['snippet'][:60]}...")
