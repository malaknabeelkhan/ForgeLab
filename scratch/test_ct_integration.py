import sys
import os
import logging

# Add src to path
sys.path.append(os.getcwd())

from src.external_apis.clinical_trials_gov import ClinicalTrialsGovClient

logging.basicConfig(level=logging.INFO)

def test_system_client():
    client = ClinicalTrialsGovClient()
    results = client.search("aging", count=3)
    if results:
        print(f"Success! Found {len(results)} trials.")
        for r in results:
            print(f"- {r['nct_id']}: {r['brief_title']}")
    else:
        print("Failed to get results. Check logs for 403 or other errors.")

if __name__ == "__main__":
    test_system_client()
