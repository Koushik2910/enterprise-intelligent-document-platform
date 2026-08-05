"""
Duplicate document detection for EIDP Layer 5 (03_ARCHITECTURE.md).

Detects when a newly-processed document is likely a duplicate of one
already in the system, using embedding-based cosine similarity.

Two implementation tiers:

1. InMemoryDuplicateStore (default, always available):
   Uses TF-IDF vectorisation (scikit-learn, already in requirements)
   with cosine similarity. No additional dependencies. Stores vectors
   in a Python dict that persists for the lifetime of the process.
   Suitable for development, testing, and batch evaluation runs.
   Not suitable for production (no persistence across restarts).

2. ChromaDBDuplicateStore (production path, optional import):
   Uses ChromaDB with a sentence-transformer embedding function.
   Persistent across restarts. Requires:
     pip install chromadb sentence-transformers
   Both have Python 3.14 compatibility concerns as of 2026-08 --
   install is attempted at import time; if it fails, the code
   automatically falls back to InMemoryDuplicateStore with a
   warning. This means the rest of the pipeline never breaks just
   because optional vector-DB dependencies aren't installed.

Why TF-IDF and not bag-of-words:
  TF-IDF down-weights common words (like "total", "date") that appear
  in nearly every document, giving more weight to distinctive terms
  (vendor names, specific amounts, addresses). For short receipt texts,
  this produces better discrimination than plain word counts.

Why cosine similarity and not L2 distance:
  Cosine similarity is length-invariant -- two documents produce the
  same similarity score whether one is longer or shorter, which matters
  because receipt text length varies considerably.

Similarity thresholds (from Teaching Contract):
  >= HARD_THRESHOLD (0.95): high-confidence duplicate -- HARD flag
  >= SOFT_THRESHOLD (0.85): possible duplicate -- SOFT warning
  < SOFT_THRESHOLD: not a duplicate

  Rationale: OCR of the same physical document twice produces
  similarity ~0.97-0.99. Genuinely similar but distinct documents
  from the same vendor produce ~0.80-0.90. The gap between those
  ranges is where the thresholds sit.
  These are starting values that should be tuned once real
  production data shows the actual similarity distribution.

Document fingerprint (what gets embedded):
  A structured string combining all extracted fields, labelled:
    "VENDOR: {vendor} DATE: {date} TOTAL: {total} ADDRESS: {address}"
  Labelling prevents a vendor name that happens to match a date
  string in another document from producing a false duplicate signal.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.validation.math_validation import Severity, ValidationFlag

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────────────────────────
HARD_THRESHOLD: float = 0.95   # >= this: definite duplicate, HARD flag
SOFT_THRESHOLD: float = 0.85   # >= this: possible duplicate, SOFT warning


# ─────────────────────────────────────────────────────────────────
# Shared data structures
# ─────────────────────────────────────────────────────────────────

@dataclass
class DuplicateMatch:
    """A single similar document found in the store."""
    document_id: str
    similarity: float
    is_hard_duplicate: bool      # similarity >= HARD_THRESHOLD
    is_soft_duplicate: bool      # similarity >= SOFT_THRESHOLD


@dataclass
class DuplicateResult:
    """
    Output of DuplicateStore.check_and_add() for one document.

    Attributes:
        document_id: the ID of the document just checked.
        matches: list of similar documents found, sorted descending
            by similarity.
        flags: ValidationFlag objects to add to the document's
            ValidationResult (one per match that exceeded a threshold).
        already_exact: True if an exact content hash match was found
            (same bytes, not just similar text). This is a stronger
            signal than embedding similarity.
    """
    document_id: str
    matches: list[DuplicateMatch] = field(default_factory=list)
    flags: list[ValidationFlag] = field(default_factory=list)
    already_exact: bool = False

    @property
    def is_duplicate(self) -> bool:
        return self.already_exact or any(m.is_hard_duplicate for m in self.matches)

    @property
    def has_soft_warning(self) -> bool:
        return any(m.is_soft_duplicate and not m.is_hard_duplicate
                   for m in self.matches)


def _make_fingerprint(
    vendor: Optional[str],
    date_str: Optional[str],
    total: Optional[str],
    address: Optional[str],
) -> str:
    """
    Build a labelled text fingerprint for embedding.
    Normalises to lowercase and strips excess whitespace so minor OCR
    capitalisation differences don't create false negatives.
    """
    parts = [
        f"VENDOR: {(vendor or '').strip().lower()}",
        f"DATE: {(date_str or '').strip().lower()}",
        f"TOTAL: {(total or '').strip().lower()}",
        f"ADDRESS: {(address or '').strip().lower()}",
    ]
    return " ".join(parts)


def _content_hash(fingerprint: str) -> str:
    """SHA-256 of the normalised fingerprint for exact-match detection."""
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()


def _build_flags(matches: list[DuplicateMatch], already_exact: bool) -> list[ValidationFlag]:
    """Convert DuplicateMatch objects into ValidationFlag objects."""
    flags = []
    if already_exact:
        flags.append(ValidationFlag(
            rule="exact_duplicate",
            severity=Severity.HARD,
            message="Exact content match found — this document has already been processed.",
        ))
        return flags  # exact match supersedes similarity flags

    for match in matches:
        if match.is_hard_duplicate:
            flags.append(ValidationFlag(
                rule="probable_duplicate",
                severity=Severity.HARD,
                message=(
                    f"High-similarity match with document '{match.document_id}' "
                    f"(similarity={match.similarity:.3f} >= {HARD_THRESHOLD}). "
                    f"Likely a duplicate submission."
                ),
            ))
        elif match.is_soft_duplicate:
            flags.append(ValidationFlag(
                rule="possible_duplicate",
                severity=Severity.SOFT,
                message=(
                    f"Moderate-similarity match with document '{match.document_id}' "
                    f"(similarity={match.similarity:.3f}, "
                    f"{SOFT_THRESHOLD}–{HARD_THRESHOLD}). "
                    f"Possible duplicate or closely related document."
                ),
            ))
    return flags


# ─────────────────────────────────────────────────────────────────
# In-memory store (TF-IDF + cosine, no extra dependencies)
# ─────────────────────────────────────────────────────────────────

class InMemoryDuplicateStore:
    """
    TF-IDF + cosine similarity duplicate store.

    Stores all document fingerprints in memory as a TF-IDF matrix,
    rebuilt incrementally on each add. Correct and fast for small-to-
    medium batch sizes (hundreds to a few thousand documents); for
    production scale, use ChromaDBDuplicateStore instead.

    Why TF-IDF is rebuilt on each add rather than updated
    incrementally: sklearn's TfidfVectorizer requires the full corpus
    to be seen at fit time to compute IDF weights. A proper online
    approach would use a fixed vocabulary or HashingVectorizer. For
    Sprint 5 batch evaluation against a few hundred SROIE test
    receipts, full rebuild per add is fast enough and simpler.
    """

    def __init__(self, top_k: int = 3):
        """
        Args:
            top_k: number of most-similar documents to return
                per query. Default 3.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",   # character n-grams, handles OCR noise
            ngram_range=(3, 5),   # trigrams to 5-grams
            min_df=1,
            max_features=5000,
            sublinear_tf=True,    # log(1+tf) instead of raw tf
        )
        self._top_k = top_k
        self._fingerprints: list[str] = []      # raw text, in insertion order
        self._ids: list[str] = []               # document IDs, parallel list
        self._hashes: dict[str, str] = {}       # hash -> document_id
        self._tfidf_matrix = None               # fitted sparse matrix or None

    def __len__(self) -> int:
        return len(self._ids)

    def check_and_add(
        self,
        document_id: str,
        vendor: Optional[str] = None,
        date_str: Optional[str] = None,
        total: Optional[str] = None,
        address: Optional[str] = None,
    ) -> DuplicateResult:
        """
        Check a new document for duplicates against all stored
        documents, then add it to the store.

        The document is ALWAYS added after checking, even if it's
        flagged as a duplicate — human review may determine it's
        legitimate, and we want it in the store either way.

        Args:
            document_id: unique identifier for this document.
            vendor, date_str, total, address: extracted fields.

        Returns:
            DuplicateResult with matches, flags, and exact-match flag.
        """
        fingerprint = _make_fingerprint(vendor, date_str, total, address)
        content_hash = _content_hash(fingerprint)

        # Exact match check (fastest, strongest signal)
        already_exact = False
        if content_hash in self._hashes:
            already_exact = True
            matches = [DuplicateMatch(
                document_id=self._hashes[content_hash],
                similarity=1.0,
                is_hard_duplicate=True,
                is_soft_duplicate=True,
            )]
            flags = _build_flags(matches, already_exact=True)
            # Still add to store (same ID might come in twice)
            self._add_to_store(document_id, fingerprint, content_hash)
            return DuplicateResult(
                document_id=document_id,
                matches=matches,
                flags=flags,
                already_exact=True,
            )

        # Similarity search against stored documents
        matches: list[DuplicateMatch] = []
        if self._tfidf_matrix is not None and len(self._ids) > 0:
            matches = self._find_similar(fingerprint)

        flags = _build_flags(matches, already_exact=False)

        # Add to store after searching (don't find yourself)
        self._add_to_store(document_id, fingerprint, content_hash)

        return DuplicateResult(
            document_id=document_id,
            matches=matches,
            flags=flags,
            already_exact=False,
        )

    def _find_similar(self, query_fingerprint: str) -> list[DuplicateMatch]:
        """Find top_k most similar stored documents to query."""
        from sklearn.metrics.pairwise import cosine_similarity
        import scipy.sparse as sp

        # Transform query using already-fitted vectoriser
        query_vec = self._vectorizer.transform([query_fingerprint])
        sims = cosine_similarity(query_vec, self._tfidf_matrix)[0]

        # Get top_k indices by similarity
        top_indices = np.argsort(sims)[::-1][:self._top_k]

        matches = []
        for idx in top_indices:
            sim = float(sims[idx])
            if sim < SOFT_THRESHOLD:
                break   # already sorted; once below threshold we're done
            matches.append(DuplicateMatch(
                document_id=self._ids[idx],
                similarity=sim,
                is_hard_duplicate=sim >= HARD_THRESHOLD,
                is_soft_duplicate=sim >= SOFT_THRESHOLD,
            ))
        return matches

    def _add_to_store(
        self, document_id: str, fingerprint: str, content_hash: str
    ) -> None:
        """Add a document to the store and refit the TF-IDF vectoriser."""
        self._fingerprints.append(fingerprint)
        self._ids.append(document_id)
        self._hashes[content_hash] = document_id
        # Refit with full corpus so IDF weights reflect all documents
        self._tfidf_matrix = self._vectorizer.fit_transform(self._fingerprints)

    def clear(self) -> None:
        """Remove all stored documents. Useful for test isolation."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._fingerprints.clear()
        self._ids.clear()
        self._hashes.clear()
        self._tfidf_matrix = None
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=5000,
            sublinear_tf=True,
        )


# ─────────────────────────────────────────────────────────────────
# ChromaDB store (production path, optional)
# ─────────────────────────────────────────────────────────────────

class ChromaDBDuplicateStore:
    """
    ChromaDB + sentence-transformers duplicate store.

    Persistent across restarts. Uses a pre-trained sentence embedding
    model (all-MiniLM-L6-v2) for richer semantic similarity than
    TF-IDF. Requires:
        pip install chromadb sentence-transformers

    Python 3.14 compatibility: as of 2026-08, both packages have
    known 3.14 issues. Wrap construction in try/except and fall back
    to InMemoryDuplicateStore if imports fail.

    Usage:
        try:
            store = ChromaDBDuplicateStore(persist_dir="ml/data/chroma")
        except ImportError:
            store = InMemoryDuplicateStore()
    """

    def __init__(
        self,
        persist_dir: str = "ml/data/chroma",
        collection_name: str = "eidp_documents",
        top_k: int = 3,
    ):
        import chromadb
        from chromadb.utils import embedding_functions

        self._top_k = top_k
        self._hashes: dict[str, str] = {}   # hash -> document_id (in-memory index)

        self._client = chromadb.PersistentClient(path=persist_dir)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDBDuplicateStore initialised at '%s', "
            "collection '%s', %d documents stored.",
            persist_dir, collection_name, self._collection.count(),
        )

    def __len__(self) -> int:
        return self._collection.count()

    def check_and_add(
        self,
        document_id: str,
        vendor: Optional[str] = None,
        date_str: Optional[str] = None,
        total: Optional[str] = None,
        address: Optional[str] = None,
    ) -> DuplicateResult:
        fingerprint = _make_fingerprint(vendor, date_str, total, address)
        content_hash = _content_hash(fingerprint)

        # Exact match check
        if content_hash in self._hashes:
            matches = [DuplicateMatch(
                document_id=self._hashes[content_hash],
                similarity=1.0,
                is_hard_duplicate=True,
                is_soft_duplicate=True,
            )]
            flags = _build_flags(matches, already_exact=True)
            self._add_to_chroma(document_id, fingerprint, content_hash)
            return DuplicateResult(
                document_id=document_id,
                matches=matches,
                flags=flags,
                already_exact=True,
            )

        # Similarity search
        matches: list[DuplicateMatch] = []
        if len(self) > 0:
            results = self._collection.query(
                query_texts=[fingerprint],
                n_results=min(self._top_k, len(self)),
                include=["distances", "metadatas"],
            )
            for dist, meta in zip(
                results["distances"][0], results["metadatas"][0]
            ):
                # ChromaDB cosine distance = 1 - similarity
                sim = float(1.0 - dist)
                if sim < SOFT_THRESHOLD:
                    continue
                matches.append(DuplicateMatch(
                    document_id=meta.get("document_id", "unknown"),
                    similarity=sim,
                    is_hard_duplicate=sim >= HARD_THRESHOLD,
                    is_soft_duplicate=sim >= SOFT_THRESHOLD,
                ))
            matches.sort(key=lambda m: m.similarity, reverse=True)

        flags = _build_flags(matches, already_exact=False)
        self._add_to_chroma(document_id, fingerprint, content_hash)

        return DuplicateResult(
            document_id=document_id,
            matches=matches,
            flags=flags,
            already_exact=False,
        )

    def _add_to_chroma(
        self, document_id: str, fingerprint: str, content_hash: str
    ) -> None:
        self._collection.upsert(
            ids=[document_id],
            documents=[fingerprint],
            metadatas=[{"document_id": document_id, "hash": content_hash}],
        )
        self._hashes[content_hash] = document_id

    def clear(self) -> None:
        self._collection.delete(where={"document_id": {"$ne": ""}})
        self._hashes.clear()


# ─────────────────────────────────────────────────────────────────
# Factory: returns best available store
# ─────────────────────────────────────────────────────────────────

def make_duplicate_store(
    prefer_chroma: bool = False,
    chroma_persist_dir: str = "ml/data/chroma",
    top_k: int = 3,
) -> InMemoryDuplicateStore | ChromaDBDuplicateStore:
    """
    Return the best available duplicate store.

    If prefer_chroma=True, attempt to create a ChromaDBDuplicateStore.
    If that fails (missing dependencies, Python 3.14 incompatibility),
    fall back to InMemoryDuplicateStore with a log warning.

    Args:
        prefer_chroma: try ChromaDB first (production path)
        chroma_persist_dir: path for ChromaDB persistence files
        top_k: number of similar documents to return per query

    Returns:
        ChromaDBDuplicateStore if available and prefer_chroma=True,
        else InMemoryDuplicateStore.
    """
    if prefer_chroma:
        try:
            store = ChromaDBDuplicateStore(
                persist_dir=chroma_persist_dir, top_k=top_k
            )
            logger.info("Using ChromaDBDuplicateStore.")
            return store
        except Exception as exc:
            logger.warning(
                "ChromaDBDuplicateStore unavailable (%s). "
                "Falling back to InMemoryDuplicateStore. "
                "Install chromadb + sentence-transformers for "
                "persistent, production-grade duplicate detection.",
                exc,
            )
    store = InMemoryDuplicateStore(top_k=top_k)
    logger.info("Using InMemoryDuplicateStore (TF-IDF + cosine).")
    return store
