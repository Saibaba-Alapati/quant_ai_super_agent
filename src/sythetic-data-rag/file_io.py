# Standard library imports
import os
import json
import csv
from typing import List, Union

# Configure logger
import logging

logger = logging.getLogger(__name__)

# Type aliases
TextList = List[str]
PathLike = Union[str, os.PathLike]


def write_texts_jsonl(texts: TextList, output_file: PathLike) -> None:
    """
    Write texts as JSON Lines. Each line: {"line_number": n, "text": "..."}
    Inner quotes are escaped with backslashes (JSON standard). This is robust
    and easy to parse with most tools.

    Args:
        texts: List of text strings to write
        output_file: Path to the output JSONL file

    Raises:
        OSError: If there's an error writing to the file
    """
    dirpath = os.path.dirname(output_file) or "."
    os.makedirs(dirpath, exist_ok=True)

    try:
        with open(output_file, "w", encoding="utf-8", newline="\n") as f:
            for idx, text in enumerate(texts, 1):
                obj = {"line_number": idx, "text": text}
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except (IOError, OSError) as e:
        logger.error(f"Error writing to {output_file}: {e}")
        raise


def write_texts_tsv(texts: TextList, output_file: PathLike) -> None:
    """
    Write texts as a tab-separated file with NO quoting. If your DSL never contains
    tabs, this is very human-friendly (no doubled quotes).

    Args:
        texts: List of text strings to write
        output_file: Path to the output TSV file

    Raises:
        OSError: If there's an error writing to the file
    """
    dirpath = os.path.dirname(output_file) or "."
    os.makedirs(dirpath, exist_ok=True)

    try:
        with open(output_file, "w", encoding="utf-8", newline="") as tsv_file:
            writer = csv.writer(
                tsv_file,
                delimiter="\t",
                quoting=csv.QUOTE_NONE,
                escapechar="\\",
                lineterminator="\n",
            )
            writer.writerow(["line_number", "text"])
            for idx, text in enumerate(texts, 1):
                safe_text = text.replace("\t", "    ")  # replace tabs if present
                writer.writerow([str(idx), safe_text])
    except (IOError, OSError) as e:
        logger.error(f"Error writing to {output_file}: {e}")
        raise


def write_texts_csv_with_jsonfield(texts: TextList, output_file: PathLike) -> None:
    """
    Write a CSV where the text column is JSON-encoded.

    Args:
        texts: List of text strings to write
        output_file: Path to the output CSV file

    Raises:
        OSError: If there's an error writing to the file
    """
    dirpath = os.path.dirname(output_file) or "."
    os.makedirs(dirpath, exist_ok=True)

    try:
        with open(output_file, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(
                csv_file, quoting=csv.QUOTE_MINIMAL, quotechar='"', lineterminator="\n"
            )
            writer.writerow(["line_number", "text_json"])
            for idx, text in enumerate(texts, 1):
                json_text = json.dumps(text, ensure_ascii=False)
                json_inner = (
                    json_text[1:-1]
                    if len(json_text) >= 2
                    and json_text[0] == '"'
                    and json_text[-1] == '"'
                    else json_text
                )
                writer.writerow([str(idx), json_inner])
    except (IOError, OSError) as e:
        logger.error(f"Error writing to {output_file}: {e}")
        raise


def write_texts_to_csv(texts: TextList, output_file: PathLike) -> None:
    """
    Backwards-compatible function that writes CSV with JSON-escaped text.

    Args:
        texts: List of text strings to write
        output_file: Path to the output CSV file

    Note:
        This is a compatibility wrapper around write_texts_csv_with_jsonfield.
    """
    write_texts_csv_with_jsonfield(texts, output_file)
