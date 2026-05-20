# test_html.py
from src.reports.generator import ReportGenerator

# A simple mock class to pretend to be the GeneralKnowledge store
class MockKnowledge:
    def __init__(self):
        self.cures = []
        self.research_ideas = []
        self.trends = []
        self.references = {"99999999": {"title": "Fake Title", "author": "Smith, J."}}
        self.syntheses = [{"text": "Paragraph 1.\n\nParagraph 2 with matrix."}]

def test_rendering():
    print("--- TESTING HTML REPORT GENERATION ---")
    mock_k = MockKnowledge()
    generator = ReportGenerator(mock_k)
    
    html = generator.b2b_report([])
    
    if "Paragraph 1.<br><br>Paragraph 2" in html:
        print("✅ PASSED: Newlines correctly converted to HTML breaks.")
    else:
        print("❌ FAILED: HTML formatting stripped newlines.")

if __name__ == "__main__":
    test_rendering()
