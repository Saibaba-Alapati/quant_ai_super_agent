# Standard library imports
import os
from typing import List

# Third-party imports
from pypdf import PdfReader

# Configure logger
import logging

logger = logging.getLogger(__name__)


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
