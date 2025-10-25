# Standard library imports
import os
import logging
from typing import List, Dict, Any, Optional, Callable

# Third-party imports with graceful fallbacks
try:
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    OpenAI = None

try:
    import chromadb
    from chromadb.config import Settings

    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    chromadb = None
    Settings = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    RecursiveCharacterTextSplitter = None

try:
    from pypdf import PdfReader

    _PYPDF_AVAILABLE = True
except ImportError:
    _PYPDF_AVAILABLE = False
    PdfReader = None

# Local imports
from .variables import (
    OPENAI_EMBEDDING_MODEL,
    OPENAI_API_KEY,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    OUT_TSV,
)

# Import core functionality from local modules
from .chroma_utils import (
    init_chroma_client,
    get_or_create_collection,
    load_texts_from_tsv,
    upsert_texts_to_chroma,
    query_chroma,
)

from .single_call_llm_utils import pass_context_and_query_to_llm
from .file_io import write_texts_to_csv, write_texts_tsv, write_texts_jsonl
from .pdf_utils import read_pdf_text_improved
from .text_processing import split_text_for_rag
from .embedding_utils import init_embedding_model

# Configure logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Runtime dependency checks
if not _CHROMA_AVAILABLE:
    logger.warning("ChromaDB is not available. Install with: pip install chromadb")
if not _OPENAI_AVAILABLE:
    logger.warning("OpenAI is not available. Install with: pip install openai")
if not _LANGCHAIN_AVAILABLE:
    logger.warning(
        "LangChain is not available. Some text splitting features may be limited."
    )
if not _PYPDF_AVAILABLE:
    logger.warning(
        "PyPDF is not available. PDF processing will not work. Install with: pip install pypdf"
    )

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY not set. Please set it in your environment variables or .env file."
    )

# Module version
__version__ = "0.1.0"

# Public API
__all__ = [
    # Core functions
    "init_chroma_client",
    "get_or_create_collection",
    "load_texts_from_tsv",
    "upsert_texts_to_chroma",
    "query_chroma",
    "pass_context_and_query_to_llm",
    # File I/O
    "write_texts_to_csv",
    "write_texts_tsv",
    "write_texts_jsonl",
    # Text processing
    "read_pdf_text_improved",
    "split_text_for_rag",
    # Embedding
    "init_embedding_model",
    # Configuration
    "OPENAI_EMBEDDING_MODEL",
    "CHROMA_PERSIST_DIR",
    "CHROMA_COLLECTION_NAME",
    "OUT_TSV",
    # Clients (for advanced usage)
    "OpenAI",
    "chromadb",
]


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
