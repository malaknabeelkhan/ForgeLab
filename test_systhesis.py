# test_synthesis.py
from src.meta_agents import LiteratureSynthesisAgent

def test_master_prompt():
    print("--- TESTING MASTER SYNTHESIS AGENT ---")
    agent = LiteratureSynthesisAgent()
    
    # Simulating the exact dictionary structure the agent receives in production
    mock_context = {
        "reports": [
            {
                "new_data_found": [
                    {
                        "pmid": "99999999", 
                        "title": "Urolithin A enhances mitochondrial health.", 
                        "abstract": "In-vitro observations show Urolithin A induces mitophagy via the Pink1/Parkin pathway."
                    }
                ]
            }
        ]
    }
    
    print("Running LLM Synthesis (This takes a moment)...")
    result = agent.run(mock_context)
    
    print("\n--- LLM OUTPUT ---")
    print(result.output)

if __name__ == "__main__":
    test_master_prompt()
