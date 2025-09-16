# RAG-powered DSL Generator (Gemini 2.5 Pro)

This project generates valid DSL responses for user questions using Retrieval-Augmented Generation (RAG) over a DSL specification PDF. Responses are emitted in ChatGPT fine-tuning JSONL format (one JSON object per line).

## Features

- PDF ingestion and semantic chunking of the DSL spec (`data/dsl_specifcation_for_rag.pdf`).
- Embeddings with Gemini `text-embedding-004` and retrieval via cosine similarity.
- Generation with Gemini `gemini-2.5-pro` to synthesize:
  - `dsl`
  - `explanation`
  - optional `tuned_dsl`
  - optional `suggestions`, `parameters`
  - `metadata` with confidence and timestamp
- Outputs JSONL at `outputs/rag_responses.jsonl`.

## Setup

1) Create and activate a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Set your Gemini API key (required)

```bash
export GEMINI_API_KEY=YOUR_API_KEY_HERE
```

## Usage

Process the first 5 rows from the CSV and write results to JSONL:

```bash
python main.py \
  --pdf "data/dsl_specifcation_for_rag.pdf" \
  --csv "data/user_question - user_questions_explanations.csv" \
  --out "outputs/rag_responses.jsonl" \
  --model "gemini-2.5-pro" \
  --embed_model "text-embedding-004" \
  --topk 6 \
  --limit 5
```

- `--limit` controls how many CSV rows to process (default: 5).
- `--topk` controls how many spec chunks are retrieved (default: 6).
- Change `--model` if needed.

## Output Format (one JSON per line)

Each line conforms to:

```json
{
  "format_version": "1.0",
  "dsl": "...",
  "explanation": "...",
  "tuned_dsl": "... (optional)",
  "suggestions": ["..."],
  "parameters": {"...": "..."},
  "metadata": {
    "created_by": "assistant",
    "created_at": "<ISO8601>",
    "confidence": 0.0
  }
}
```

## Notes

- The script validates that each generated line is valid JSON and includes required fields.
- If the model returns non-JSON content, the script will attempt to extract the JSON payload.
- For larger runs (all rows), omit `--limit`.
