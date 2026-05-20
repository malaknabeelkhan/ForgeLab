"""
Lightweight RAG store backed by ChromaDB.
Gracefully disabled when chromadb is not installed.
Used by find_cure_solution task and LiteratureSynthesisAgent.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


def _stable_doc_id(prefix: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def get_rag_store(persist_dir: str = "data/rag_chroma", enabled: bool = True) -> Optional["RAGStore"]:
    if not enabled:
        return None
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except ImportError:
        logger.debug("chromadb not installed — RAG disabled (pip install chromadb to enable)")
        return None
    persist = Path(persist_dir)
    persist.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(persist),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        "biomedical_hypothesis_docs",
        metadata={"description": "Literature and trial snippets"},
    )
    return RAGStore(collection)


class RAGStore:
    def __init__(self, collection: Any) -> None:
        self._col = collection

    def add(self, ids: List[str], documents: List[str],
            metadatas: Optional[List[dict]] = None) -> None:
        if not documents:
            return
        self._col.add(ids=ids, documents=documents,
                      metadatas=metadatas or [{}] * len(documents))

    def upsert(self, ids: List[str], documents: List[str],
               metadatas: Optional[List[dict]] = None) -> None:
        if not documents:
            return
        payload_metas = metadatas or [{}] * len(documents)
        # Chroma supports upsert in modern versions; fallback keeps compatibility.
        if hasattr(self._col, "upsert"):
            self._col.upsert(ids=ids, documents=documents, metadatas=payload_metas)
        else:
            self._col.add(ids=ids, documents=documents, metadatas=payload_metas)

    def query(self, query_text: str, n_results: int = 5) -> dict[str, Any]:
        result = self._col.query(query_texts=[query_text], n_results=n_results)
        return {
            "documents": result.get("documents", [[]])[0] or [],
            "metadatas": result.get("metadatas", [[]])[0] or [],
        }

    def retrieve_for_prompt(self, query_text: str, n_results: int = 5) -> str:
        docs = self.query(query_text, n_results).get("documents", [])
        return "\n\n".join(docs) if docs else ""


def index_from_new_data(new_data: list[dict], web_search: list[dict],
                        store: Optional[RAGStore]) -> None:
    if not store:
        return
    ids, docs, metas = [], [], []
    seen_ids: set[str] = set()
    for d in new_data[:20]:
        id_prefix = ""
        if d.get("pmid"): id_prefix = f"[PMID: {d['pmid']}] "
        elif d.get("nct_id"): id_prefix = f"[NCT: {d['nct_id']}] "
        
        text = (id_prefix + d.get("title", "") + " " +
                (d.get("snippet") or d.get("content") or str(d.get("conditions", ""))))
        if text.strip():
            doc_id = _stable_doc_id("bio", text)
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            ids.append(doc_id)
            docs.append(text[:2000])
            metas.append({"source": d.get("source", ""), "kind": "bio", "ts": str(time.time())})
    for d in web_search[:10]:
        text = (d.get("title", "") + " " + (d.get("content", "")))
        if text.strip():
            doc_id = _stable_doc_id("web", text)
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            ids.append(doc_id)
            docs.append(text[:2000])
            metas.append({"source": d.get("source", ""), "kind": "web", "ts": str(time.time())})
    if ids:
        try:
            if hasattr(store, "upsert"):
                store.upsert(ids, docs, metas)
            else:
                store.add(ids, docs, metas)
        except Exception as e:
            logger.warning("RAG upsert failed: %s", e)
