# Standard library imports
import os
import csv
import time
import uuid
import logging
from typing import List, Dict, Any, Optional

# Third-party imports
import chromadb

# Local imports
from .variables import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME
from .embedding_utils import init_embedding_model

# Type aliases
Metadata = Dict[str, Any]
MetadataList = List[Metadata]
DocumentList = List[str]
IDList = List[str]


def init_chroma_client(persist_directory: str = CHROMA_PERSIST_DIR):
    """Return a Chroma client configured for local persistence (duckdb+parquet)."""
    os.makedirs(persist_directory, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_directory)
    return client


def get_or_create_collection(client, name: str = CHROMA_COLLECTION_NAME):
    """Get existing collection or create a new one."""
    try:
        collection = client.get_collection(name)
    except Exception:
        # create with default settings
        collection = client.create_collection(name)
    return collection


def load_texts_from_tsv(tsv_path: str, text_column_name: str = "text") -> List[str]:
    """
    Load 'text' column from a TSV file. Expects a header row.
    If header doesn't exist, this will try to read second column.
    """
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"TSV file not found: {tsv_path}")

    texts: List[str] = []
    with open(tsv_path, mode="r", encoding="utf-8", newline="") as f:
        # Try csv.DictReader with delimiter '\t'
        reader = csv.DictReader(f, delimiter="\t")
        # If header included with 'text' column, use it.
        if reader.fieldnames and text_column_name in reader.fieldnames:
            for row in reader:
                texts.append(row.get(text_column_name, "") or "")
        else:
            # Fallback: read as simple TSV and pick second column
            f.seek(0)
            reader2 = csv.reader(f, delimiter="\t")
            for i, row in enumerate(reader2):
                if i == 0 and row and any(h.lower() == "text" for h in row):
                    # If header row is present but different case, skip and continue
                    continue
                if len(row) >= 2:
                    texts.append(row[1])
                elif len(row) == 1:
                    texts.append(row[0])
                else:
                    texts.append("")
    return texts


# configure logger in your module once
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


def upsert_texts_to_chroma(
    client,
    collection_name: str,
    texts: List[str],
    metadatas: Optional[List[dict]] = None,
    ids: Optional[List[str]] = None,
    embed_fn: Optional[callable] = None,
    batch_size: int = 64,
    skip_existing: bool = False,
    overwrite: bool = False,
    max_retries: int = 3,
    backoff_factor: float = 2.0,
):
    """
    Upsert given texts into chroma collection using embed_fn.

    Args:
      client: chromadb client
      collection_name: target collection name
      texts: list of document texts
      metadatas: optional list of metadata dicts (one per text)
      ids: optional list of stable ids (one per text). If None, UUIDs are generated.
      embed_fn: callable(List[str]) -> List[List[float]]; if None init_embedding_model() is used
      batch_size: embed/upsert batch size
      skip_existing: if True, do not upsert documents whose id already exists in collection
      overwrite: if True and skip_existing==False, the upsert will replace existing docs
      max_retries: retries on transient errors
      backoff_factor: multiplier for retry backoff
    Returns:
      dict: {"upserted": int, "skipped": int, "failed": int}
    """
    if embed_fn is None:
        embed_fn = init_embedding_model()

    if ids is None:
        ids = [str(uuid.uuid4()) for _ in texts]

    if metadatas is None:
        metadatas = [{} for _ in texts]

    if len(texts) != len(ids) or len(texts) != len(metadatas):
        raise ValueError("Lengths of texts, ids and metadatas must match.")

    collection = get_or_create_collection(client, collection_name)

    total_upserted = 0
    total_skipped = 0
    total_failed = 0

    # Helper to check existing ids in collection for a batch (best-effort)
    def _existing_ids_in_collection(batch_ids: List[str]) -> set:
        existing = set()
        try:
            # Many Chroma clients support collection.get(ids=[...])
            # Use a safe include set that won't error
            resp = collection.get(ids=batch_ids, include=["metadatas"])
            # resp may be dict with "metadatas": [[]] shape; try to extract any metadata rows present
            metas = resp.get("metadatas") if isinstance(resp, dict) else None
            if metas and isinstance(metas, list) and len(metas) > 0:
                # metas[0] corresponds to docs for first query shape; when using get(ids=...), meta shape could be flat
                # Normalize: flatten lists of dicts to deduce which ids existed by matching id in metadata or counting non-empty entries.
                # First, try matching by metadata 'id' or 'index' fields
                for entry in metas:
                    # metas can be list-of-lists or list-of-dicts
                    if isinstance(entry, list):
                        for m in entry:
                            if isinstance(m, dict):
                                # check for id-like fields
                                for key in (
                                    "id",
                                    "uid",
                                    "uuid",
                                    "line_id",
                                    "doc_id",
                                    "index",
                                ):
                                    if key in m:
                                        existing.add(str(m[key]))
                                        break
                    elif isinstance(entry, dict):
                        for key in ("id", "uid", "uuid", "line_id", "doc_id", "index"):
                            if key in entry:
                                existing.add(str(entry[key]))
                                break
            # As fallback: if resp contains 'ids' (some versions) try that
            if isinstance(resp, dict) and "ids" in resp:
                ids_block = resp.get("ids")
                if isinstance(ids_block, list):
                    # ids_block may be list-of-lists or flat
                    if len(ids_block) > 0 and isinstance(ids_block[0], list):
                        for val in ids_block[0]:
                            existing.add(str(val))
                    else:
                        for val in ids_block:
                            existing.add(str(val))
        except Exception:
            # If collection.get isn't supported or errors, we treat as unknown and return empty set
            return set()
        return existing

    # Upsert loop with batching
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]
        batch_metas = metadatas[i : i + batch_size]

        # Ensure metadata includes stable id for every item so we can recover it from metadata later
        for j, mid in enumerate(batch_ids):
            if not isinstance(batch_metas[j], dict):
                batch_metas[j] = {}
            # prefer existing metadata id, otherwise set it
            if "id" not in batch_metas[j] and "uid" not in batch_metas[j]:
                batch_metas[j]["id"] = mid

        # If skip_existing, check which ids already exist and filter them out
        to_upsert_texts = batch_texts
        to_upsert_ids = batch_ids
        to_upsert_metas = batch_metas
        if skip_existing:
            existing_ids = _existing_ids_in_collection(batch_ids)
            if existing_ids:
                keep_indices = [
                    k for k, bid in enumerate(batch_ids) if str(bid) not in existing_ids
                ]
                if not keep_indices:
                    logger.info(
                        f"[upsert] All {len(batch_ids)} batch ids already exist; skipping batch."
                    )
                    total_skipped += len(batch_ids)
                    continue
                # filter lists
                to_upsert_texts = [batch_texts[k] for k in keep_indices]
                to_upsert_ids = [batch_ids[k] for k in keep_indices]
                to_upsert_metas = [batch_metas[k] for k in keep_indices]
                total_skipped += len(batch_ids) - len(keep_indices)

        # Embedding with retries
        embeddings = None
        attempt = 0
        while attempt < max_retries:
            try:
                embeddings = embed_fn(to_upsert_texts)
                break
            except Exception as e:
                attempt += 1
                sleep_for = backoff_factor**attempt
                logger.warning(
                    f"[upsert] embed_fn failed (attempt {attempt}/{max_retries}): {e}. Retrying in {sleep_for}s."
                )
                time.sleep(sleep_for)
        if embeddings is None:
            logger.error(
                f"[upsert] Embedding failed for batch starting at index {i}. Marking as failed."
            )
            total_failed += len(to_upsert_texts)
            continue

        # Normalize embeddings to native Python lists (Chroma is happier with lists)
        try:
            # If embeddings is numpy array or has .tolist()
            if hasattr(embeddings, "tolist"):
                embeddings = embeddings.tolist()
            # Ensure each embedding is a list of floats
            embeddings = [list(map(float, e)) for e in embeddings]
        except Exception:
            logger.exception("[upsert] Failed to normalize embeddings to lists.")
            total_failed += len(to_upsert_texts)
            continue

        # Upsert with retries/backoff
        upsert_attempt = 0
        upsert_success = False
        while upsert_attempt < max_retries and not upsert_success:
            try:
                # If overwrite is False and skip_existing is False, this upsert will still replace duplicates in Chroma.
                # To avoid accidental replacements, caller should set skip_existing=True.
                collection.upsert(
                    ids=to_upsert_ids,
                    documents=to_upsert_texts,
                    metadatas=to_upsert_metas,
                    embeddings=embeddings,
                )
                upsert_success = True
                total_upserted += len(to_upsert_ids)
            except Exception as e:
                upsert_attempt += 1
                sleep_for = backoff_factor**upsert_attempt
                logger.warning(
                    f"[upsert] collection.upsert failed (attempt {upsert_attempt}/{max_retries}): {e}. Retrying in {sleep_for}s."
                )
                time.sleep(sleep_for)

        if not upsert_success:
            logger.error(
                f"[upsert] Failed to upsert batch starting at index {i} after {max_retries} attempts."
            )
            total_failed += len(to_upsert_ids)

    # Persist at end (best-effort)
    try:
        client.persist()
    except Exception:
        logger.exception("[upsert] client.persist() failed (continuing)")

    return {
        "upserted": total_upserted,
        "skipped": total_skipped,
        "failed": total_failed,
    }


def query_chroma(
    client,
    collection_name: str,
    query_text: str,
    embed_fn: Optional[callable] = None,
    n_results: int = 5,
):
    """
    Return top-k most similar documents in a normalized shape:
    {
      "documents": [[...]],    # list per query (we only issue 1 query)
      "metadatas": [[...]],
      "distances": [[...]],
      "ids": [[...]]           # may be None for some items if unavailable
    }

    This function is robust to Chroma versions that reject "ids" in the include list.
    """
    if embed_fn is None:
        embed_fn = init_embedding_model()

    collection = get_or_create_collection(client, collection_name)
    q_embs = embed_fn([query_text])
    if not q_embs:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

    q_emb = q_embs[0]

    # Preferred include list (try with 'ids' first, fallback if server rejects it)
    preferred_include = ["documents", "metadatas", "distances", "ids"]
    fallback_include = ["documents", "metadatas", "distances"]

    try:
        res = collection.query(
            query_embeddings=[q_emb], n_results=n_results, include=preferred_include
        )
    except Exception as e:
        # If the error indicates 'ids' is not allowed, retry without it; otherwise re-raise.
        msg = str(e).lower()
        if "expected include item" in msg or "ids" in msg:
            try:
                res = collection.query(
                    query_embeddings=[q_emb],
                    n_results=n_results,
                    include=fallback_include,
                )
            except Exception as e2:
                # If the fallback also fails, raise the fallback exception
                raise
        else:
            raise

    # Normalize the typical Chroma response shapes to predictable lists-of-lists for 1 query.
    # documents/metadatas/distances often come back as lists where index 0 is our query result.
    def _unwrap_block(block_key):
        block = res.get(block_key)
        if block is None:
            return []
        # If it's already a list-of-lists (e.g. [[...]]), return first element
        if isinstance(block, list) and len(block) > 0 and isinstance(block[0], list):
            return block[0]
        # Some shapes might be a single list; return as-is
        return block

    docs = _unwrap_block("documents")
    metas = _unwrap_block("metadatas")
    dists = _unwrap_block("distances")

    # Try to get ids if present; otherwise attempt to extract from metadata
    ids_block = None
    if "ids" in res:
        ids_block = _unwrap_block("ids")
    else:
        ids_block = []
        for m in metas or []:
            found = None
            if isinstance(m, dict):
                # common metadata keys that might carry an identifier
                for k in ("id", "uid", "uuid", "line_id", "doc_id", "index"):
                    if k in m:
                        found = m[k]
                        break
                # fallback: construct from source+index if present
                if found is None and "source" in m and "index" in m:
                    found = f"{m['source']}::{m['index']}"
            ids_block.append(found)

    # Ensure lists lengths are consistent
    L = max(len(docs or []), len(metas or []), len(dists or []), len(ids_block or []))

    # pad shorter lists with None or empty values so caller can safely zip
    def _pad(lst, fill=None):
        lst = lst or []
        if len(lst) < L:
            lst = list(lst) + [fill] * (L - len(lst))
        return lst

    docs = _pad(docs, fill=None)
    metas = _pad(metas, fill={})
    dists = _pad(dists, fill=None)
    ids_block = _pad(ids_block, fill=None)

    # Return as list-of-lists matching original caller expectation (one query -> index 0)
    return {
        "documents": [docs],
        "metadatas": [metas],
        "distances": [dists],
        "ids": [ids_block],
    }
