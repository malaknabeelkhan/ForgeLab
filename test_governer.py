# test_governor.py
from src.tasks.general_tasks import evaluate_cure_confidence

def test_confidence_scoring():
    print("--- TESTING CONFIDENCE GOVERNOR ---")
    
    # Mocking reports without valid citations
    cure_solutions = ["Urolithin A increases lifespan"]
    mock_reports = [{"findings": "Urolithin A looks promising in our AI models."}]
    
    # We set use_llm=False here to test the strict heuristic governor
    scores = evaluate_cure_confidence(cure_solutions, mock_reports, use_llm=False)
    
    for concept, conf in scores:
        print(f"Concept: {concept}")
        print(f"Calculated Confidence: {conf}")
        if conf > 0.40:
             print("❌ FAILED: Confidence Governor allowed unverified claim above 0.40")
        else:
             print("✅ PASSED: Confidence strictly governed for unverified claims")

if __name__ == "__main__":
    test_confidence_scoring()
