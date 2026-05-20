"""
Live integration test for the ForgeLab PubMed client.
Queries real NCBI servers — requires internet access.
"""
import json
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from src.external_apis.pubmed import PubMedClient, search_pubmed


def test_search_pubmed_convenience():
    """Test the standalone convenience function."""
    print("=" * 70)
    print("TEST 1: search_pubmed() convenience function")
    print("  Query: 'Senolytics AND NAD+'")
    print("=" * 70)

    result = search_pubmed("Senolytics AND NAD+", max_results=5)

    print(f"\n  Total in PubMed: {result['total_count']}")
    print(f"  Returned:        {result['returned_count']}")
    print(f"  Errors:          {result['errors']}")
    print()

    for i, article in enumerate(result["articles"], 1):
        print(f"  [{i}] PMID: {article['pmid']}")
        print(f"      Title: {article['title'][:100]}")
        print(f"      Journal: {article['journal']} ({article['pub_date']})")
        print(f"      Authors: {', '.join(article['authors'][:3])}")
        abstract_preview = article["abstract"][:150] + "..." if len(article["abstract"]) > 150 else article["abstract"]
        print(f"      Abstract: {abstract_preview}")
        print()

    assert result["returned_count"] > 0, "Expected at least 1 result"
    assert result["articles"][0]["pmid"], "PMID should not be empty"
    assert result["articles"][0]["title"], "Title should not be empty"
    print("  >> PASSED\n")


def test_client_search_pydantic():
    """Test the PubMedClient with Pydantic return models."""
    print("=" * 70)
    print("TEST 2: PubMedClient.search() -> PubMedSearchResult model")
    print("  Query: 'epigenetic reprogramming aging'")
    print("=" * 70)

    client = PubMedClient(email="test@forgelab.bio")
    result = client.search("epigenetic reprogramming aging", max_results=3)

    print(f"\n  Type: {type(result).__name__}")
    print(f"  Total: {result.total_count}")
    print(f"  Returned: {result.returned_count}")
    print(f"  PMIDs: {result.pmids}")
    print()

    for article in result.articles:
        print(f"  [{article.pmid}] {article.title[:80]}")
        print(f"    has_abstract={article.has_abstract}, doi={article.doi or 'N/A'}")
        print()

    # Test context string generation (for LLM injection)
    context = result.to_context_str(max_articles=2)
    print("  Context string for LLM (first 2 articles):")
    print("  " + context[:300].replace("\n", "\n  "))
    print()

    assert result.returned_count > 0
    assert all(a.pmid for a in result.articles)
    print("  >> PASSED\n")


def test_validate_pmids():
    """Test PMID validation -- prove that real PMIDs validate and fake ones don't."""
    print("=" * 70)
    print("TEST 3: PubMedClient.validate_pmids()")
    print("  Testing real + fabricated PMIDs")
    print("=" * 70)

    client = PubMedClient(email="test@forgelab.bio")

    # Mix of real PMIDs and obviously fake ones
    test_pmids = [
        "37284021",   # Real -- should validate
        "36105234",   # Real -- should validate
        "99999999",   # Fake -- should fail
        "00000001",   # Fake -- should fail
    ]

    validation = client.validate_pmids(test_pmids)
    print(f"\n  Results: {json.dumps(validation, indent=4)}")

    # Real PMIDs should validate
    assert validation.get("37284021") is True, "Real PMID 37284021 should be valid"
    assert validation.get("36105234") is True, "Real PMID 36105234 should be valid"
    # Fake PMIDs should NOT validate
    assert validation.get("99999999") is False, "Fake PMID 99999999 should be invalid"

    print("\n  >> PASSED\n")


def test_backward_compat():
    """Test the legacy dict-based interface for pipeline compatibility."""
    print("=" * 70)
    print("TEST 4: Backward-compatible search_as_dicts()")
    print("  Query: 'mTOR rapamycin longevity'")
    print("=" * 70)

    client = PubMedClient(email="test@forgelab.bio")
    results = client.search_as_dicts("mTOR rapamycin longevity", max_results=3)

    print(f"\n  Results count: {len(results)}")
    for r in results:
        print(f"  - pmid={r['pmid']}, title={r['title'][:60]}, source={r['source']}")

    assert len(results) > 0
    assert all("pmid" in r and "title" in r and "snippet" in r and "source" in r for r in results)
    print("\n  >> PASSED\n")


if __name__ == "__main__":
    try:
        test_search_pubmed_convenience()
        test_client_search_pydantic()
        test_validate_pmids()
        test_backward_compat()
        print("=" * 70)
        print("ALL 4 TESTS PASSED -- PubMed client is production-ready")
        print("=" * 70)
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
