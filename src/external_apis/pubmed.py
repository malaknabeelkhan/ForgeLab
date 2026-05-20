"""
PubMed E-utilities Client — ForgeLab Production Edition.

Uses Biopython's Bio.Entrez for official NCBI API access.
Returns structured Pydantic models with real PMIDs, titles, and abstracts.

Key design decisions:
  - Bio.Entrez over raw httpx: NCBI's official client handles XML parsing,
    pagination, and rate-limit headers automatically.
  - Pydantic models for return types: enforces schema at the boundary,
    eliminates dict-guessing downstream.
  - B2B Safety: this module is a DATA INFRASTRUCTURE component.
    It retrieves and structures published literature metadata.
    It does NOT interpret, recommend, or advise.

Rate limits (NCBI policy):
  - Without API key: 3 requests/second
  - With API key:   10 requests/second
  - We enforce this via _RateLimiter regardless.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, List, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


# ── Pydantic Models ───────────────────────────────────────────────────────────

class PubMedArticle(BaseModel):
    """Structured representation of a single PubMed article."""

    pmid: str = Field(..., description="PubMed unique identifier (e.g. '37284021')")
    title: str = Field(default="", description="Article title")
    abstract: str = Field(default="", description="Full abstract text")
    authors: list[str] = Field(default_factory=list, description="List of author names")
    journal: str = Field(default="", description="Journal name")
    pub_date: str = Field(default="", description="Publication date string")
    pmcid: str = Field(default="", description="PubMed Central ID (e.g. 'PMC12345')")
    full_text: str = Field(default="", description="Full text or key sections from PMC")
    source: str = Field(default="PubMed", description="Data source identifier")

    @field_validator("pmid", mode="before")
    @classmethod
    def coerce_pmid_to_str(cls, v: Any) -> str:
        """Ensure PMID is always a string, even if NCBI returns an int."""
        return str(v).strip()

    @field_validator("abstract", "title", mode="before")
    @classmethod
    def clean_text(cls, v: Any) -> str:
        """Normalize whitespace and strip HTML tags."""
        if not v:
            return ""
        text = str(v)
        # Strip common HTML tags like <sup>, <i>, etc. often found in NCBI XML
        text = re.sub(r"<[^>]*>", "", text)
        return " ".join(text.split())

    @property
    def has_abstract(self) -> bool:
        return len(self.abstract) > 50

    @property
    def snippet(self) -> str:
        """First 500 chars of the abstract for preview."""
        return self.abstract[:500] if self.abstract else ""


class PubMedSearchResult(BaseModel):
    """Complete result set from a PubMed search query."""

    query: str = Field(..., description="Original search query")
    total_count: int = Field(default=0, description="Total matching articles in PubMed")
    returned_count: int = Field(default=0, description="Number of articles returned")
    articles: list[PubMedArticle] = Field(default_factory=list)
    search_timestamp: float = Field(default_factory=time.time)
    errors: list[str] = Field(default_factory=list, description="Non-fatal errors encountered")

    @property
    def pmids(self) -> list[str]:
        return [a.pmid for a in self.articles]

    def to_context_str(self, max_articles: int = 5) -> str:
        """Format for injection into LLM context windows."""
        lines: list[str] = []
        for article in self.articles[:max_articles]:
            lines.append(
                f"[PMID:{article.pmid}] {article.title}\n"
                f"  Journal: {article.journal} ({article.pub_date})\n"
                f"  Abstract: {article.snippet}"
            )
        return "\n\n".join(lines)


# ── TTL Cache ─────────────────────────────────────────────────────────────────

class _TTLCache:
    """Thread-safe in-memory cache with TTL eviction and max-entry cap."""

    def __init__(self, ttl_seconds: int = 86400, max_entries: int = 2048) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries
        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            val, expires_at = entry
            if time.time() > expires_at:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return val

    def set(self, key: str, val: Any) -> None:
        with self._lock:
            self._data[key] = (val, time.time() + self._ttl)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)


# ── Rate Limiter ──────────────────────────────────────────────────────────────

class _RateLimiter:
    """Sliding-window rate limiter respecting NCBI's requests-per-second policy."""

    def __init__(self, requests_per_second: float = 3.0) -> None:
        self._min_interval = 1.0 / max(0.01, requests_per_second)
        self._last_request = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_request = time.monotonic()


# ── Core Client ───────────────────────────────────────────────────────────────

class PubMedClient:
    """
    Production PubMed client using Biopython Bio.Entrez.

    Usage:
        client = PubMedClient(email="team@forgelab.bio")
        result = client.search("Senolytics AND NAD+", max_results=15)
        for article in result.articles:
            print(f"[{article.pmid}] {article.title}")

    NCBI requires an email for all E-utilities access.
    An API key (free from NCBI) raises rate limits from 3 to 10 req/sec.
    """

    def __init__(
        self,
        email: str = "research@forgelab.bio",
        api_key: Optional[str] = None,
        api_key_env: str = "NCBI_API_KEY",
        tool_name: str = "ForgeLab",
        requests_per_second: float = 3.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 15.0,
        cache_ttl_seconds: int = 86400,
        cache_max_entries: int = 2048,
        circuit_breaker_registry: Optional[Any] = None,
    ) -> None:
        # Resolve API key: explicit > env var
        resolved_key = api_key or os.environ.get(api_key_env, "").strip() or None

        # Configure Bio.Entrez at module level (it uses module globals)
        try:
            from Bio import Entrez
            Entrez.email = email
            Entrez.tool = tool_name
            if resolved_key:
                Entrez.api_key = resolved_key
                requests_per_second = min(requests_per_second, 10.0)
            else:
                requests_per_second = min(requests_per_second, 3.0)
        except ImportError:
            raise RuntimeError(
                "Biopython is required for PubMed access. "
                "Install it with: pip install biopython"
            )

        self._email = email
        self._api_key = resolved_key
        self._tool_name = tool_name
        self._max_retries = max(1, max_retries)
        self._retry_base_delay = retry_base_delay
        self._retry_max_delay = retry_max_delay
        self._rate_limiter = _RateLimiter(requests_per_second)
        self._cache = _TTLCache(cache_ttl_seconds, cache_max_entries)
        self._cbr = circuit_breaker_registry

        logger.info(
            "PubMedClient initialized: email=%s, api_key=%s, rate=%.1f req/s",
            email, "set" if resolved_key else "unset", requests_per_second,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def search(
        self,
        term: str,
        max_results: int = 15,
        sort: str = "relevance",
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        offset: int = 0,
    ) -> PubMedSearchResult:
        """
        Search PubMed and return structured article data.

        Args:
            term: PubMed search query (supports Boolean operators AND, OR, NOT).
            max_results: Maximum number of articles to return (1-100).
            sort: Sort order — 'relevance' or 'pub_date'.
            min_date: Optional minimum publication date (YYYY/MM/DD).
            max_date: Optional maximum publication date (YYYY/MM/DD).

        Returns:
            PubMedSearchResult with structured article data.

        Raises:
            Nothing — all errors are caught and returned in result.errors.
        """
        if self._cbr:
            try:
                return self._cbr.call(
                    "pubmed", self._search_impl, term, max_results, sort, min_date, max_date, offset
                )
            except Exception as exc:
                logger.warning("PubMed circuit breaker tripped: %s", exc)
                return PubMedSearchResult(
                    query=term, errors=[f"Circuit breaker: {exc}"]
                )
        return self._search_impl(term, max_results, sort, min_date, max_date, offset)

    def search_as_dicts(
        self,
        term: str,
        max_results: int = 15,
    ) -> list[dict[str, Any]]:
        """
        Backward-compatible interface: returns list[dict] matching the legacy format.

        Each dict has keys: pmid, title, snippet, source.
        Used by existing task pipeline until full migration to Pydantic models.
        """
        result = self.search(term, max_results=max_results)
        return [
            {
                "pmid": article.pmid,
                "title": article.title,
                "snippet": article.snippet,
                "source": "PubMed",
            }
            for article in result.articles
        ]

    def validate_pmids(self, pmids: Sequence[str]) -> dict[str, bool]:
        """
        Verify that a list of PMIDs actually exist in PubMed.

        Returns a dict mapping each PMID to True (exists) or False (not found).
        This is critical for hallucination detection: LLMs frequently
        fabricate plausible-looking PMIDs that don't exist.

        Uses esearch with [uid] field tags — the canonical NCBI method.
        Only PMIDs that actually exist in the database are returned in
        the search results. efetch/esummary can echo back invalid IDs.
        """
        if not pmids:
            return {}

        ids_to_check = [str(p).strip() for p in pmids if str(p).strip()]
        if not ids_to_check:
            return {}

        # Start with all False, then flip to True for any that come back
        valid_pmids: dict[str, bool] = {p: False for p in ids_to_check}

        try:
            from Bio import Entrez

            # Build query: "12345[uid] OR 67890[uid] OR ..."
            uid_query = " OR ".join(f"{pid}[uid]" for pid in ids_to_check)

            self._rate_limiter.wait()
            handle = self._retry_entrez_call(
                Entrez.esearch,
                db="pubmed",
                term=uid_query,
                retmax=len(ids_to_check),
                retmode="xml",
            )
            if handle is None:
                logger.warning("PMID validation: esearch returned None after retries")
                return valid_pmids

            with handle:
                search_results = Entrez.read(handle)

            # esearch only returns IDs that actually exist
            found_ids: set[str] = set()
            for pid in search_results.get("IdList", []):
                found_ids.add(str(pid).strip())

            for pmid in ids_to_check:
                valid_pmids[pmid] = pmid in found_ids

        except Exception as exc:
            logger.warning("PMID validation failed: %s", exc)

        verified_count = sum(1 for v in valid_pmids.values() if v)
        logger.info(
            "PMID validation: %d/%d verified", verified_count, len(valid_pmids)
        )
        return valid_pmids

    def enrich_with_full_text(self, articles: list[PubMedArticle]) -> list[PubMedArticle]:
        """
        Attempts to bridge the 'Full-Text Gap' by fetching Open Access content from PMC.
        """
        from Bio import Entrez
        
        pmids = [a.pmid for a in articles if not a.full_text]
        if not pmids:
            return articles
            
        logger.info("[PubMed] Attempting full-text enrichment for %d PMIDs", len(pmids))
        
        try:
            # 1. Link PMIDs to PMCIDs
            self._rate_limiter.wait()
            handle = Entrez.elink(dbfrom="pubmed", db="pmc", id=pmids)
            links = Entrez.read(handle)
            handle.close()
            
            pmid_to_pmcid = {}
            for link_set in links:
                pmid = link_set["IdList"][0]
                if link_set.get("LinkSetDb"):
                    pmcid = link_set["LinkSetDb"][0]["Link"][0]["Id"]
                    pmid_to_pmcid[pmid] = f"PMC{pmcid}"
            
            if not pmid_to_pmcid:
                logger.info("[PubMed] No PMC full-text links found for these PMIDs")
                return articles
                
            # 2. Fetch PMC Full Text XML
            pmcids = list(pmid_to_pmcid.values())
            self._rate_limiter.wait()
            # rettype='full' retmode='xml' is the standard for PMC full text
            handle = Entrez.efetch(db="pmc", id=pmcids, rettype="full", retmode="xml")
            xml_data = handle.read()
            if isinstance(xml_data, bytes):
                xml_data = xml_data.decode("utf-8", errors="ignore")
            handle.close()
            
            # 3. Section Parsing (Article-by-Article to prevent leakage)
            # We split the XML by <article> tags
            article_chunks = re.findall(r'<article.*?>.*?</article>', xml_data, re.DOTALL)
            
            for chunk in article_chunks:
                # Identify which article this is
                pmc_match = re.search(r'<article-id pub-id-type="pmc">(\d+)</article-id>', chunk)
                if not pmc_match: continue
                
                current_pmcid = f"PMC{pmc_match.group(1)}"
                
                # Find the matching article in our list
                target_article = next((a for a in articles if a.pmcid == current_pmcid), None)
                if not target_article: continue
                
                # Extract Results and Conclusions from THIS chunk only
                results = re.findall(r'<sec[^>]*>(?:<title>Results</title>)(.*?)</sec>', chunk, re.DOTALL | re.IGNORECASE)
                concl = re.findall(r'<sec[^>]*>(?:<title>Conclusion[s]?</title>)(.*?)</sec>', chunk, re.DOTALL | re.IGNORECASE)
                
                enriched = ""
                if results: enriched += "\n### RESULTS\n" + self.clean_text(results[0])
                if concl:   enriched += "\n### CONCLUSIONS\n" + self.clean_text(concl[0])
                
                if enriched:
                    target_article.full_text = enriched
                    logger.info("[PubMed] Successfully enriched %s from PMC", target_article.pmid)
                        
        except Exception as e:
            logger.warning("[PubMed] Full-text enrichment failed: %s", e)
            
        return articles


    # ── Internal Implementation ───────────────────────────────────────────────

    def _search_impl(
        self,
        term: str,
        max_results: int,
        sort: str,
        min_date: Optional[str],
        max_date: Optional[str],
        offset: int,
    ) -> PubMedSearchResult:
        """Execute the full esearch → efetch pipeline."""
        from Bio import Entrez

        max_results = max(1, min(max_results, 100))
        errors: list[str] = []

        # ── Check cache ───────────────────────────────────────────────────────
        cache_key = f"search:{term}:{max_results}:{sort}:{min_date}:{max_date}:{offset}"
        cached = self._cache.get(cache_key)
        if cached is not None and isinstance(cached, PubMedSearchResult):
            logger.debug("PubMed cache hit: %s", term[:60])
            return cached

        # ── Step 1: ESearch — get matching PMIDs ──────────────────────────────
        esearch_params: dict[str, Any] = {
            "db": "pubmed",
            "term": term,
            "retmax": max_results,
            "retstart": offset,
            "sort": sort,
            "retmode": "xml",
        }
        if min_date:
            esearch_params["mindate"] = min_date
            esearch_params["datetype"] = "pdat"
        if max_date:
            esearch_params["maxdate"] = max_date
            esearch_params["datetype"] = "pdat"

        self._rate_limiter.wait()
        search_handle = self._retry_entrez_call(Entrez.esearch, **esearch_params)

        if search_handle is None:
            return PubMedSearchResult(
                query=term, errors=["ESearch failed after retries"]
            )

        try:
            with search_handle:
                search_results = Entrez.read(search_handle)
        except Exception as exc:
            logger.warning("Failed to parse ESearch response: %s", exc)
            return PubMedSearchResult(
                query=term, errors=[f"ESearch parse error: {exc}"]
            )

        id_list: list[str] = search_results.get("IdList", [])
        total_count = int(search_results.get("Count", 0))

        if not id_list:
            result = PubMedSearchResult(
                query=term, total_count=total_count, returned_count=0
            )
            self._cache.set(cache_key, result)
            return result

        # ── Step 2: EFetch — get full article details ─────────────────────────
        self._rate_limiter.wait()
        fetch_handle = self._retry_entrez_call(
            Entrez.efetch,
            db="pubmed",
            id=",".join(id_list),
            rettype="xml",
            retmode="xml",
        )

        if fetch_handle is None:
            # Fallback: return PMIDs without metadata
            articles = [PubMedArticle(pmid=pid) for pid in id_list]
            errors.append("EFetch failed; returning PMIDs without metadata")
            result = PubMedSearchResult(
                query=term,
                total_count=total_count,
                returned_count=len(articles),
                articles=articles,
                errors=errors,
            )
            self._cache.set(cache_key, result)
            return result

        try:
            with fetch_handle:
                records = Entrez.read(fetch_handle)
        except Exception as exc:
            logger.warning("Failed to parse EFetch response: %s", exc)
            articles = [PubMedArticle(pmid=pid) for pid in id_list]
            errors.append(f"EFetch parse error: {exc}")
            result = PubMedSearchResult(
                query=term,
                total_count=total_count,
                returned_count=len(articles),
                articles=articles,
                errors=errors,
            )
            self._cache.set(cache_key, result)
            return result

        # ── Step 3: Parse XML records into PubMedArticle models ───────────────
        articles = self._parse_efetch_records(records, errors)

        result = PubMedSearchResult(
            query=term,
            total_count=total_count,
            returned_count=len(articles),
            articles=articles,
            errors=errors,
        )

        self._cache.set(cache_key, result)

        try:
            from ..utils.metrics import increment_api_calls
            increment_api_calls()
        except Exception:
            pass

        logger.info(
            "PubMed search complete: query='%s' total=%d returned=%d",
            term[:60], total_count, len(articles),
        )
        return result

    def _parse_efetch_records(
        self, records: Any, errors: list[str]
    ) -> list[PubMedArticle]:
        """
        Parse Biopython's Entrez.read() output from efetch into PubMedArticle list.

        The XML structure from PubMed efetch is:
          PubmedArticleSet → PubmedArticle → MedlineCitation → Article
        """
        articles: list[PubMedArticle] = []

        pubmed_articles = records.get("PubmedArticle", [])
        if not pubmed_articles:
            # Sometimes the structure is a direct list
            if isinstance(records, list):
                pubmed_articles = records
            else:
                errors.append("Unexpected EFetch response structure")
                return articles

        for entry in pubmed_articles:
            try:
                article = self._parse_single_article(entry)
                if article is not None:
                    articles.append(article)
            except Exception as exc:
                logger.debug("Failed to parse one PubMed article: %s", exc)
                errors.append(f"Article parse error: {exc}")

        return articles

    @staticmethod
    def _parse_single_article(entry: Any) -> Optional[PubMedArticle]:
        """Extract structured fields from a single PubmedArticle XML record."""
        medline = entry.get("MedlineCitation", {})
        if not medline:
            return None

        # PMID
        pmid_obj = medline.get("PMID", "")
        pmid = str(pmid_obj).strip()
        if not pmid:
            return None

        article_data = medline.get("Article", {})

        # Title
        title = str(article_data.get("ArticleTitle", "")).strip()

        # Abstract — can be a single string or structured with multiple sections
        abstract = ""
        abstract_obj = article_data.get("Abstract", {})
        if abstract_obj:
            abstract_texts = abstract_obj.get("AbstractText", [])
            if isinstance(abstract_texts, list):
                parts: list[str] = []
                for section in abstract_texts:
                    # Sections may have a .attributes dict with 'Label' key
                    label = ""
                    if hasattr(section, "attributes"):
                        label = section.attributes.get("Label", "")
                    text = str(section).strip()
                    if label and text:
                        parts.append(f"{label}: {text}")
                    elif text:
                        parts.append(text)
                abstract = " ".join(parts)
            elif isinstance(abstract_texts, str):
                abstract = abstract_texts.strip()
            else:
                abstract = str(abstract_texts).strip()

        # Authors
        authors: list[str] = []
        author_list = article_data.get("AuthorList", [])
        for author in author_list:
            last = str(author.get("LastName", "")).strip()
            fore = str(author.get("ForeName", "")).strip()
            if last:
                name = f"{last} {fore}".strip() if fore else last
                authors.append(name)

        # Journal
        journal_info = article_data.get("Journal", {})
        journal = str(journal_info.get("Title", "")).strip()

        # Publication date
        pub_date = ""
        journal_issue = journal_info.get("JournalIssue", {})
        pub_date_obj = journal_issue.get("PubDate", {})
        if pub_date_obj:
            year = str(pub_date_obj.get("Year", "")).strip()
            month = str(pub_date_obj.get("Month", "")).strip()
            day = str(pub_date_obj.get("Day", "")).strip()
            medline_date = str(pub_date_obj.get("MedlineDate", "")).strip()
            if year:
                pub_date = f"{year}"
                if month:
                    pub_date += f" {month}"
                if day:
                    pub_date += f" {day}"
            elif medline_date:
                pub_date = medline_date

        # DOI
        doi = ""
        elocation_ids = article_data.get("ELocationID", [])
        if isinstance(elocation_ids, list):
            for eid in elocation_ids:
                if hasattr(eid, "attributes") and eid.attributes.get("EIdType") == "doi":
                    doi = str(eid).strip()
                    break

        return PubMedArticle(
            pmid=pmid,
            title=title,
            abstract=abstract,
            authors=authors[:10],  # Cap to avoid massive author lists
            journal=journal,
            pub_date=pub_date,
            doi=doi,
            source="PubMed",
        )

    def _retry_entrez_call(self, func: Any, **kwargs: Any) -> Optional[Any]:
        """
        Execute an Entrez API call with exponential backoff retry.

        Returns the file handle on success, or None after all retries exhausted.
        """
        import random

        last_error: Optional[Exception] = None

        for attempt in range(self._max_retries):
            try:
                return func(**kwargs)
            except Exception as exc:
                last_error = exc
                delay = min(
                    self._retry_max_delay,
                    self._retry_base_delay * (2 ** attempt) + random.uniform(0, 0.5),
                )
                logger.warning(
                    "PubMed API call failed (attempt %d/%d): %s. Retrying in %.1fs",
                    attempt + 1, self._max_retries, exc, delay,
                )
                time.sleep(delay)

                # Re-apply rate limiter after retry delay
                self._rate_limiter.wait()

        logger.error(
            "PubMed API call exhausted %d retries. Last error: %s",
            self._max_retries, last_error,
        )

        try:
            from ..utils.metrics import increment_api_errors
            increment_api_errors()
        except Exception:
            pass

        return None


# ── Module-level convenience function ─────────────────────────────────────────

def search_pubmed(
    query: str,
    max_results: int = 15,
    email: str = "research@forgelab.bio",
) -> dict[str, Any]:
    """
    Standalone convenience function for quick PubMed searches.

    Returns a clean Python dictionary with structured article data.
    This is the entry point the user requested.

    Args:
        query: PubMed search query (e.g. 'Senolytics AND NAD+').
        max_results: Number of results to return (default 15, max 100).
        email: Required by NCBI — your contact email.

    Returns:
        Dictionary with keys:
          - query: the original search string
          - total_count: total matches in PubMed
          - returned_count: articles in this response
          - articles: list of dicts, each with pmid, title, abstract,
                      authors, journal, pub_date, doi
          - errors: list of non-fatal error strings (empty on success)

    Example:
        >>> result = search_pubmed("Senolytics AND NAD+", max_results=5)
        >>> for article in result["articles"]:
        ...     print(f"[{article['pmid']}] {article['title']}")
    """
    client = PubMedClient(email=email)
    result = client.search(term=query, max_results=max_results)
    return result.model_dump()
