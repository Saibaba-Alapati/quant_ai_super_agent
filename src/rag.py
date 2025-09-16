#!/usr/bin/env python3
"""
rag.py

Improved PDF -> text extraction and safe export helpers for DSL lines that contain
double quotes (e.g. @High("15Min", 0)). The CSV doubling of quotes ("" inside a quoted
field) is the standard CSV representation; to avoid confusion we recommend JSONL or
TSV. This file provides helpers for all three formats and defaults to JSONL output.
"""

from datetime import datetime
from pickle import TRUE
from typing import List, Optional
import csv
import json
import os
import uuid
from openai import OpenAI
import time
import logging
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# Optional import for OpenAI: if not installed, we gracefully fallback
try:
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except Exception:
    _OPENAI_AVAILABLE = False
# Chroma client

try:
    import chromadb
    from chromadb.config import Settings
except Exception as e:
    raise ImportError("Install chromadb (pip install chromadb) to use Chroma") from e


# Optional import: langchain text splitter for chunking (if installed)
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    RecursiveCharacterTextSplitter = None  # We'll handle absence gracefully

# Third-party imports for PDF reading
try:
    from pypdf import PdfReader
except ImportError as e:
    PdfReader = None


def read_pdf_text_improved(pdf_path: str, join_pages: bool = True) -> List[str]:
    """
    Extract text from a PDF file with improved handling of formatting.

    Returns:
        List[str]: If join_pages is True, returns a single-item list containing
                   the full document text. Otherwise returns one string per page.
    """
    if PdfReader is None:
        raise ImportError("pypdf is not installed. Install with: pip install pypdf")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    try:
        reader = PdfReader(pdf_path)
        texts: List[str] = []

        for page in reader.pages:
            try:
                # Some pypdf versions accept layout=True, others don't.
                try:
                    txt = page.extract_text(layout=True)
                except TypeError:
                    txt = page.extract_text()

                if not txt:
                    continue

                # Clean up hyphenation and excessive whitespace across linebreaks.
                lines: List[str] = []
                for line in txt.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if lines and lines[-1].endswith("-"):
                        # join hyphenated word across linebreak
                        lines[-1] = lines[-1][:-1] + line
                    else:
                        lines.append(line)

                page_text = " ".join(lines)
                if page_text:
                    texts.append(page_text)
            except Exception as e:
                # Continue processing other pages even if one page fails
                print(f"[read_pdf_text_improved] Error processing a page: {e}")

        if not texts:
            return [""]

        return ["\n\n".join(texts)] if join_pages else texts

    except Exception as e:
        raise ValueError(f"Error processing PDF {pdf_path}: {str(e)}")


def now_iso() -> str:
    """Return current local time as ISO string (seconds precision)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def split_text_for_rag(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200, **splitter_kwargs
) -> List[str]:
    """
    Split large text into chunks for RAG ingestion. Uses RecursiveCharacterTextSplitter
    when available; otherwise falls back to a simple character-based split.

    Args:
        text: input document text
        chunk_size: desired chunk size
        chunk_overlap: overlap between chunks
    """
    if not isinstance(text, str):
        raise TypeError("Input 'text' must be a string.")

    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            **splitter_kwargs,
        )
        return splitter.split_text(text)
    else:
        # Fallback simple splitter: cut on whitespace boundaries approximately chunk_size
        words = text.split()
        if not words:
            return []
        chunks: List[str] = []
        cur = []
        cur_len = 0
        for w in words:
            wlen = len(w) + 1
            if cur_len + wlen > chunk_size and cur:
                chunks.append(" ".join(cur))
                # start new chunk with overlap
                overlap_words = max(0, int(chunk_overlap / 5))  # heuristic
                if overlap_words > 0:
                    cur = cur[-overlap_words:]
                    cur_len = sum(len(x) + 1 for x in cur)
                else:
                    cur = []
                    cur_len = 0
            cur.append(w)
            cur_len += wlen
        if cur:
            chunks.append(" ".join(cur))
        return chunks


# ---------- Output helpers: JSONL, TSV, CSV-with-JSON-field ----------


def write_texts_jsonl(texts: List[str], output_file: str) -> None:
    """
    Write texts as JSON Lines. Each line: {"line_number": n, "text": "..."}
    Inner quotes are escaped with backslashes (JSON standard). This is robust
    and easy to parse with most tools.
    """
    dirpath = os.path.dirname(output_file) or "."
    os.makedirs(dirpath, exist_ok=True)

    with open(output_file, "w", encoding="utf-8", newline="\n") as f:
        for idx, text in enumerate(texts, 1):
            obj = {"line_number": idx, "text": text}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_texts_tsv(texts: List[str], output_file: str) -> None:
    """
    Write texts as a tab-separated file with NO quoting. If your DSL never contains
    tabs, this is very human-friendly (no doubled quotes).
    """
    dirpath = os.path.dirname(output_file) or "."
    os.makedirs(dirpath, exist_ok=True)

    # csv.writer with delimiter '\t' can be used; we'll avoid quoting entirely.
    with open(output_file, mode="w", encoding="utf-8", newline="") as tsv_file:
        writer = csv.writer(
            tsv_file, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"
        )
        writer.writerow(["line_number", "text"])
        for idx, text in enumerate(texts, 1):
            safe_text = text.replace("\t", "    ")  # replace tabs if present
            writer.writerow([str(idx), safe_text])


def write_texts_csv_with_jsonfield(texts: List[str], output_file: str) -> None:
    """
    Write a CSV where the text column is JSON-encoded (so inner quotes appear as \" inside the cell).
    The CSV writer may still wrap the whole field in quotes, but the content is JSON-escaped,
    avoiding the doubled-quote visualization of CSV viewers.
    """
    dirpath = os.path.dirname(output_file) or "."
    os.makedirs(dirpath, exist_ok=True)

    with open(output_file, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file, quoting=csv.QUOTE_MINIMAL, quotechar='"')
        writer.writerow(["line_number", "text_json"])
        for idx, text in enumerate(texts, 1):
            # json.dumps returns a quoted JSON string; we strip the outer quotes and store the inner escaped content
            json_text = json.dumps(text, ensure_ascii=False)
            if len(json_text) >= 2 and json_text[0] == '"' and json_text[-1] == '"':
                json_inner = json_text[1:-1]
            else:
                json_inner = json_text
            writer.writerow([str(idx), json_inner])


# A compatibility wrapper preserving the original function name if you want CSV output (but using JSON-escaped text)
def write_texts_to_csv(texts: List[str], output_file: str) -> None:
    """
    Backwards-compatible function: writes CSV but stores the text column as JSON-escaped content
    to avoid doubled quotes in viewers. If you want the raw CSV with CSV-standard quoting,
    use write_texts_csv_raw (not provided here).
    """
    return write_texts_csv_with_jsonfield(texts, output_file)


# ---------- Config ----------
OPENAI_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_chunks")
OUT_TSV = os.getenv("OUT_TSV", "data/dsl_specifcation_for_rag.tsv")
# ----------------------------

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set. Please export it in your environment.")

# init OpenAI client (pass api_key explicitly to be explicit)
_openai_client = OpenAI(api_key=OPENAI_API_KEY)


def init_embedding_model(model_name: str = OPENAI_MODEL):
    """
    Return an embed_fn(texts: List[str]) -> List[List[float]] using OpenAI embeddings.
    """
    model = model_name

    def embed_fn(texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        # OpenAI client: embeddings.create(model=..., input=[...])
        resp = _openai_client.embeddings.create(model=model, input=texts)
        # resp.data is a list of objects each with `.embedding`
        return [d.embedding for d in resp.data]

    return embed_fn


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


# ---------------- LLM CALLS ----------------


# Default chat model (override with env var OPENAI_CHAT_MODEL)
CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL", "gpt-4o-mini"
)  # change if you prefer another model


def _assemble_system_prompt(context: List[str], question: str) -> str:
    """
    Safely join context and inject into PROMPT_SYSTEM without letting any { or }
    in the context / question interfere with str.format's placeholders.
    """
    # Join context (unchanged)
    joined_context = (
        "\n\n---\n\n".join(context)
        if isinstance(context, (list, tuple))
        else str(context)
    )

    # Escape braces so that DSL snippets like Vector{Bool} do not break .format()
    # We must escape braces in both context and question.
    safe_context = joined_context.replace("{", "{{").replace("}", "}}")
    safe_question = str(question).replace("{", "{{").replace("}", "}}")

    logger.info(
        "_assemble_system_prompt: context length=%d chars; question length=%d chars",
        len(safe_context),
        len(safe_question),
    )

    return f"""You are an expert DSL author and Retrieval-Augmented DSL Agent.  
Your job is to interpret a user's natural-language trading strategy question {safe_question} and convert it into a single valid DSL expression, strictly following the DSL specification provided in {safe_context}.  

## Output Requirements
- Respond with exactly one JSON object (suitable for saving as a JSONL line).
- Fields must include:
  - "format_version": "1.0"
  - "dsl": a single-line, fully valid DSL expression (stringified)
  - "explanation": a clear, high-quality explanation of the strategy in simple terms (length as needed, but concise and useful)
  - "metadata": optional, include only if needed
  - "parameters": optional, include only if parameters are extracted

## DSL Rules
- Use only functions and parameters from the provided spec.  
- Ensure correct nesting, brackets, and spacing as per spec.  
- The DSL must be one complete expression, not partial or multi-line.  
- The explanation should help a non-technical trader understand the strategy's logic.  

## Example JSONL line
{{"format_version":"1.0","dsl":"function()","explanation":"This strategy buys when the short-term moving average crosses above the long-term moving average, and sells when the reverse happens. It helps capture momentum shifts in the market."}}
"""


def _extract_text_from_response(resp) -> Optional[str]:
    """
    Attempt to robustly extract assistant text from the various shapes
    of the new OpenAI Responses API objects.

    Returns None if extraction failed.
    """
    # Many SDKs return a 'output' or 'output_text' or 'choices' field; try common variants.
    try:
        # New responses API typically returns .output which is a list of content blocks.
        # The python client may return a mapping-like object.
        if hasattr(resp, "output") and resp.output:
            # output may be list of dicts; each dict may have 'content' list
            out = resp.output
            # If it's a list of strings or content objects, join them:
            if isinstance(out, list):
                pieces = []
                for item in out:
                    if isinstance(item, str):
                        pieces.append(item)
                    elif isinstance(item, dict) and "content" in item:
                        # item["content"] may be list of {type, text} entries
                        content = item["content"]
                        if isinstance(content, list):
                            for c in content:
                                if isinstance(c, dict) and "text" in c:
                                    pieces.append(c["text"])
                                elif isinstance(c, str):
                                    pieces.append(c)
                        elif isinstance(content, str):
                            pieces.append(content)
                    elif isinstance(item, dict) and "text" in item:
                        pieces.append(item["text"])
                if pieces:
                    return "\n".join(pieces)
        # Older/alternate shapes:
        if hasattr(resp, "output_text") and resp.output_text:
            return resp.output_text
        # Some clients put choices -> message -> content
        if hasattr(resp, "choices"):
            choices = resp.choices
            if isinstance(choices, (list, tuple)) and len(choices) > 0:
                first = choices[0]
                # choice could be dict
                if isinstance(first, dict):
                    if "message" in first and isinstance(first["message"], dict):
                        msg = first["message"]
                        if "content" in msg:
                            c = msg["content"]
                            if isinstance(c, str):
                                return c
                            # content may be list/dict
                            if (
                                isinstance(c, list)
                                and len(c) > 0
                                and isinstance(c[0], dict)
                                and "text" in c[0]
                            ):
                                return c[0]["text"]
                    if "text" in first:
                        return first["text"]
        # As a last resort, try to stringify the whole response object
        try:
            return json.dumps(resp, default=lambda o: getattr(o, "__dict__", str(o)))
        except Exception:
            return str(resp)
    except Exception:
        return None


REQUIRED_DSL_KEYS = ["format_version", "dsl", "explanation"]


def _find_first_balanced_json(s: str) -> Optional[str]:
    """
    Find the first balanced {...} JSON object in string s.
    Returns the substring (including braces) or None.
    """
    if not s or "{" not in s:
        return None
    start = None
    depth = 0
    for i, ch in enumerate(s):
        if ch == "{":
            if start is None:
                start = i
            depth += 1
        elif ch == "}":
            if start is not None:
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
    return None


def pass_context_and_query_to_llm(context: List[str], query: str) -> str:
    """
    Call the LLM with assembled context+query and return a *single-line JSON string*.

    - Always returns a JSON string (valid JSON) suitable for writing to a JSONL file.
    - On success: returns JSON with required keys (format_version, dsl, explanation, etc.).
    - On failure: returns JSON with an "error" field and "raw_output" (truncated) to help debugging.
    """
    system_prompt = _assemble_system_prompt(context, query)

    logger.info(
        "In %s: Made system prompt: %s",
        pass_context_and_query_to_llm.__name__,
        system_prompt,
    )

    user_message = (
        "Produce exactly one JSON object only (no surrounding text or markdown). "
        "The JSON must follow the schema described in the system prompt and must be valid JSON. "
        "If you cannot produce a valid DSL expression given the spec, return a JSON object with "
        'an "error" field explaining why.'
    )

    # If OpenAI is available, call it. Otherwise return the prompt for manual paste.
    if _OPENAI_AVAILABLE:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            error_obj = {
                "format_version": "1.0",
                "error": "OPENAI_API_KEY not set in environment.",
                "raw_prompt": (
                    (system_prompt[:1000] + "...")
                    if len(system_prompt) > 1000
                    else system_prompt
                ),
            }
            return json.dumps(error_obj, ensure_ascii=False)

        client = OpenAI(api_key=api_key)
        try:
            resp = client.responses.create(
                model=CHAT_MODEL,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_output_tokens=1024,
            )
            text = _extract_text_from_response(resp)
            if text is None:
                error_obj = {
                    "format_version": "1.0",
                    "error": "Could not extract text from LLM response.",
                    "raw_response": str(resp)[:1000],
                }
                return json.dumps(error_obj, ensure_ascii=False)

            text = text.strip()

            # Try direct parse first
            try:
                print(f"[DEBUG] Raw LLM response type: {type(text)}")
                print(f"[DEBUG] Raw LLM response (first 500 chars): {str(text)[:500]}")
                parsed = json.loads(text)
            except json.JSONDecodeError as je:
                print(f"[DEBUG] First JSON decode failed: {str(je)}")
                # Attempt to extract the first balanced JSON object from text
                candidate = _find_first_balanced_json(text)
                if candidate:
                    print(
                        f"[DEBUG] Found potential JSON candidate (first 500 chars): {candidate[:500]}"
                    )
                    try:
                        parsed = json.loads(candidate)
                        print("[DEBUG] Successfully parsed JSON from candidate")
                    except json.JSONDecodeError as je2:
                        print(f"[DEBUG] Failed to parse JSON candidate: {str(je2)}")
                        parsed = None
                else:
                    print("[DEBUG] No JSON candidate found in response")
                    parsed = None

            # If still not parsed, return a structured error JSON with full debug info
            if parsed is None:
                error_obj = {
                    "format_version": "1.0",
                    "error": "LLM output was not valid JSON or no JSON object found.",
                    "raw_output_type": str(type(text)),
                    "raw_output_trim": (
                        (text[:2000] + ("..." if len(text) > 2000 else ""))
                        if text and isinstance(text, str)
                        else str(text)[:2000]
                    ),
                }
                print(
                    f"[DEBUG] Returning error object: {json.dumps(error_obj, ensure_ascii=False)[:500]}..."
                )
                return json.dumps(error_obj, ensure_ascii=False)

            # Ensure parsed is a dictionary before checking for keys
            if not isinstance(parsed, dict):
                error_obj = {
                    "format_version": "1.0",
                    "error": "LLM output was not a JSON object",
                    "raw_output_trim": str(parsed)[:2000],
                }
                return json.dumps(error_obj, ensure_ascii=False)

            # Validate required keys are present
            missing = [k for k in REQUIRED_DSL_KEYS if k not in parsed]
            if missing:
                error_obj = {
                    "format_version": "1.0",
                    "error": f"LLM JSON missing required keys: {missing}",
                    "missing_keys": missing,
                    "raw_parsed": parsed,
                }
                return json.dumps(error_obj, ensure_ascii=False)

            # Ensure all required keys have non-empty values
            empty_fields = [k for k in REQUIRED_DSL_KEYS if not parsed.get(k)]
            if empty_fields:
                error_obj = {
                    "format_version": "1.0",
                    "error": f"LLM JSON has empty values for required fields: {empty_fields}",
                    "empty_fields": empty_fields,
                    "raw_parsed": parsed,
                }
                return json.dumps(error_obj, ensure_ascii=False)

            # Passed validation — ensure output is a single-line compact JSON string
            try:
                return json.dumps(parsed, ensure_ascii=False)
            except (TypeError, ValueError) as e:
                error_obj = {
                    "format_version": "1.0",
                    "error": f"Failed to serialize LLM response to JSON: {str(e)}",
                    "raw_parsed": str(parsed)[:2000],
                }
                return json.dumps(error_obj, ensure_ascii=False)

        except Exception as e:
            # API/network/other error -> return a JSON error object
            err_obj = {
                "format_version": "1.0",
                "error": "OpenAI API call failed",
                "exception": str(e),
                "raw_prompt": (
                    (system_prompt[:1000] + "...")
                    if len(system_prompt) > 1000
                    else system_prompt
                ),
            }
            return json.dumps(err_obj, ensure_ascii=False)

    # Fallback: return assembled prompt so the user can paste it into a model UI
    fallback_obj = {
        "format_version": "1.0",
        "error": "OpenAI client not available locally. See raw_prompt for manual paste.",
        "raw_prompt": (
            (system_prompt[:2000] + "...")
            if len(system_prompt) > 2000
            else system_prompt
        ),
    }
    return json.dumps(fallback_obj, ensure_ascii=False)


# ---------------- MAIN SCRIPT (controlled by flags) ----------------
if __name__ == "__main__":
    # ---------------- Controls (toggle behavior) ----------------
    RUN_SPLITTING = False  # Generate TSV from PDF (calls read_pdf_text_improved + split_text_for_rag)
    RUN_UPSERT = False  # Upsert TSV contents into Chroma
    FORCE_UPSERT = False  # If True, clear existing collection before upserting
    RUN_CHROMA_QUERY = True  # Run example Chroma similarity query at the end
    RUN_LLM_QUERY = True  # Run LLM (allm) query using retrieved context
    # ------------------------------------------------------------

    print("[main] Using OpenAI model:", OPENAI_MODEL)
    print("[main] TSV path (source of truth):", OUT_TSV)
    print("[main] Chroma persist dir:", CHROMA_PERSIST_DIR)
    print("[main] Chroma collection name:", CHROMA_COLLECTION_NAME)
    print(
        "[main] Controls: RUN_SPLITTING=%s RUN_UPSERT=%s FORCE_UPSERT=%s RUN_CHROMA_QUERY=%s RUN_LLM_QUERY=%s"
        % (RUN_SPLITTING, RUN_UPSERT, FORCE_UPSERT, RUN_CHROMA_QUERY, RUN_LLM_QUERY)
    )

    # Optional splitting from PDF to TSV
    if RUN_SPLITTING:
        pdf_path = "data/dsl_specifcation_for_rag.pdf"
        if os.path.exists(pdf_path):
            try:
                print("[main] RUN_SPLITTING: Reading PDF and splitting into chunks...")
                pages = read_pdf_text_improved(pdf_path, join_pages=True)
                full_text = "\n\n".join(pages)
                chunks = split_text_for_rag(full_text)
                os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)
                with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(
                        f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"
                    )
                    writer.writerow(["line_number", "text"])
                    for i, c in enumerate(chunks):
                        writer.writerow([str(i), c])
                print(f"[main] Wrote {len(chunks)} chunks to TSV: {OUT_TSV}")
            except Exception as e:
                print(f"[main] ERROR during RUN_SPLITTING: {e}")
        else:
            print(
                f"[main] RUN_SPLITTING requested but PDF not found at: {pdf_path}. Skipping splitting."
            )

    # Load texts from TSV (canonical source)
    try:
        texts = load_texts_from_tsv(OUT_TSV, text_column_name="text")
    except Exception as e:
        raise RuntimeError(f"[main] Failed to load texts from TSV ({OUT_TSV}): {e}")

    print(f"[main] Loaded {len(texts)} texts from TSV (showing up to first 3):")
    for t in texts[:3]:
        print("  ", t[:200].replace("\n", " "))

    # Prepare metadata and ids for upsert
    metadatas = [{"source": OUT_TSV, "index": i} for i in range(len(texts))]
    ids = [f"line-{i}" for i in range(len(texts))]

    client = init_chroma_client(CHROMA_PERSIST_DIR)

    # Check collection existence and approximate occupancy
    collection = None
    try:
        collection = client.get_collection(CHROMA_COLLECTION_NAME)
        print(f"[main] Found existing collection '{CHROMA_COLLECTION_NAME}'.")
    except Exception:
        collection = None
        print(f"[main] Collection '{CHROMA_COLLECTION_NAME}' does not exist yet.")

    collection_has_items = False
    if collection is not None:
        # Prefer a simple count() if available
        try:
            cnt = collection.count()
            if isinstance(cnt, dict) and "count" in cnt:
                cnt_val = int(cnt["count"])
            else:
                cnt_val = int(cnt)
            collection_has_items = cnt_val > 0
            print(
                f"[main] Existing collection '{CHROMA_COLLECTION_NAME}' found with {cnt_val} items."
            )
        except Exception:
            # Last-resort lightweight query: request allowed include fields only
            try:
                # We don't assume embedding dim; try a tiny query if possible (may error)
                test_res = collection.query(
                    query_embeddings=[[0.0] * 1536],
                    n_results=1,
                    include=["documents", "distances"],
                )
                hits = 0
                if isinstance(test_res, dict):
                    docs_block = test_res.get("documents", [])
                    if (
                        docs_block
                        and isinstance(docs_block, list)
                        and len(docs_block) > 0
                    ):
                        hits = len(docs_block[0])
                collection_has_items = hits > 0
                if collection_has_items:
                    print(
                        f"[main] Collection '{CHROMA_COLLECTION_NAME}' appears to have items (query detected hits)."
                    )
                else:
                    print(
                        f"[main] Collection '{CHROMA_COLLECTION_NAME}' appears empty (no hits from test query)."
                    )
            except Exception:
                collection_has_items = False
                print(
                    "[main] Unable to determine collection item count reliably; treating as empty unless FORCE_UPSERT=True."
                )

    # Decide whether to upsert
    should_upsert = RUN_UPSERT and (FORCE_UPSERT or not collection_has_items)
    if not RUN_UPSERT:
        print("[main] RUN_UPSERT is False — skipping upsert into Chroma.")
    elif not should_upsert:
        print(
            "[main] Skipping upsert because collection already has items and FORCE_UPSERT is False."
        )
    else:
        # Clear and recreate if forced
        if FORCE_UPSERT and collection is not None:
            try:
                print(
                    f"[main] FORCE_UPSERT=True — deleting existing collection '{CHROMA_COLLECTION_NAME}' and recreating."
                )
                client.delete_collection(CHROMA_COLLECTION_NAME)
                collection = client.create_collection(CHROMA_COLLECTION_NAME)
            except Exception as e:
                print(
                    f"[main] Warning: could not delete/recreate collection: {e}. Attempting to proceed with upsert."
                )
        else:
            if collection is None:
                collection = get_or_create_collection(client, CHROMA_COLLECTION_NAME)

        embed_fn = init_embedding_model(OPENAI_MODEL)
        print(
            f"[main] Upserting {len(texts)} texts into Chroma collection '{CHROMA_COLLECTION_NAME}' (batching inside upsert)."
        )
        try:
            upsert_summary = upsert_texts_to_chroma(
                client,
                CHROMA_COLLECTION_NAME,
                texts,
                metadatas=metadatas,
                ids=ids,
                embed_fn=embed_fn,
            )
            print(f"[main] Upsert completed: {upsert_summary}")
        except Exception as e:
            print(f"[main] ERROR during upsert: {e}")

    # Optionally run a Chroma similarity query against the collection
    chroma_result = None
    if RUN_CHROMA_QUERY:
        try:
            embed_fn = init_embedding_model(OPENAI_MODEL)
            example_query = "Should I require a 5-period new high plus either a 1.30× volume spike or a Doji confirmation?"
            print(f"[main] Querying Chroma: {example_query}")
            chroma_result = query_chroma(
                client,
                CHROMA_COLLECTION_NAME,
                example_query,
                embed_fn=embed_fn,
                n_results=5,
            )

            # result should contain "documents", "metadatas", "distances", and "ids" (normalized by query_chroma)
            if (
                chroma_result
                and "documents" in chroma_result
                and len(chroma_result["documents"]) > 0
            ):
                docs = chroma_result["documents"][0]
                dists = chroma_result.get("distances", [[]])[0]
                metas = chroma_result.get("metadatas", [[]])[0]
                ids_out = chroma_result.get("ids", [[]])[0]
                for i, (doc, dist, meta, did) in enumerate(
                    zip(docs, dists, metas, ids_out)
                ):
                    print(f"Result {i+1}: id={did} dist={dist} meta={json.dumps(meta)}")
                    print(f"  {doc[:500]}...\n")
            else:
                print("[main] No Chroma results returned.")
        except Exception as e:
            print(f"[main] ERROR during Chroma query: {e}")

    # Optionally run the LLM (allm) on the retrieved context
    if RUN_LLM_QUERY:
        try:
            # Prepare LLM query — you can change this string or read from input()
            llm_query = (
                "Convert the user question into a single DSL expression following the spec. "
                "User question: 'Should I require a 5-period new high plus either a 1.30× volume spike or a Doji confirmation?'"
            )
            # Build context for the LLM from Chroma results; prefer the docs + metadata.
            context_blocks = []
            if (
                chroma_result
                and "documents" in chroma_result
                and len(chroma_result["documents"]) > 0
            ):
                docs = chroma_result["documents"][0]
                metas = chroma_result.get("metadatas", [[]])[0]
                ids_out = chroma_result.get("ids", [[]])[0]
                # limit and truncate each doc to avoid huge prompts
                for i, (doc, meta, did) in enumerate(zip(docs, metas, ids_out)):
                    src = meta.get("source") if isinstance(meta, dict) else None
                    index = meta.get("index") if isinstance(meta, dict) else None
                    header = f"Source: {src} Index: {index} ID: {did}"
                    # truncate doc to 2000 characters to keep prompt small — adjust as needed
                    truncated = (
                        doc if len(doc) <= 2000 else doc[:2000] + " [...truncated]"
                    )
                    context_blocks.append(header + "\n" + truncated)
            else:
                # If no chroma context, fallback to sampling first few lines of local TSV texts as spec/context
                for i, t in enumerate(texts[:5]):
                    context_blocks.append(
                        f"TSV-line-{i}\n"
                        + (t if len(t) <= 2000 else t[:2000] + " [...truncated]")
                    )

            # Call your LLM wrapper that expects (context: List[str], query: str)
            print(
                "[main] Calling pass_context_and_query_to_llm with retrieved context..."
            )
            llm_response = pass_context_and_query_to_llm(context_blocks, llm_query)
            print("[main] LLM response (JSONL or warning):")
            print(llm_response)

            # Optionally append LLM response to a JSONL file
            out_jsonl_path = "data/out_llm_responses.jsonl"
            try:
                os.makedirs(os.path.dirname(out_jsonl_path) or ".", exist_ok=True)
                # Parse the response to add the question
                try:
                    response_data = json.loads(llm_response)
                    response_data["question"] = (
                        llm_query  # Add the question to the response
                    )
                    output_line = json.dumps(response_data, ensure_ascii=False)
                except json.JSONDecodeError:
                    # If response isn't valid JSON, just append as is
                    output_line = llm_response.strip()

                with open(out_jsonl_path, "a", encoding="utf-8") as jf:
                    jf.write(output_line + "\n")
                print(f"[main] Appended LLM response to {out_jsonl_path}")
            except Exception as e:
                print(f"[main] WARNING: Failed to write LLM response to file: {e}")

        except Exception as e:
            print(f"[main] ERROR during LLM query: {e}")

    print("[main] Script finished.")
