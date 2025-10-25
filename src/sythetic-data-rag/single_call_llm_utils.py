# Standard library imports
import os
import json
import logging
from typing import List, Optional

# Third-party imports
from openai import OpenAI

# Local imports
from .variables import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL

# Configure logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Initialize OpenAI client
try:
    _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    _OPENAI_AVAILABLE = True
except Exception as e:
    logger.warning(f"Failed to initialize OpenAI client: {e}")
    _OPENAI_AVAILABLE = False
    _openai_client = None

# Default chat model (override with env var OPENAI_CHAT_MODEL)
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

REQUIRED_DSL_KEYS = ["format_version", "dsl", "explanation"]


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
