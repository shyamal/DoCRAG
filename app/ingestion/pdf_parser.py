"""
PDF Parser - Extract raw text from PDF files.

We use pdfplumber (more robust than PyPDF2 for complex layouts).
Key concept: Text extraction quality directly affects RAG quality.
"""

import logging
from pathlib import Path

import pdfplumber

logger = logging.getLogger(__name__)


class PDFParser:
    """Extracts text from PDF files, page by page."""

    def extract_text(self, file_path: str) -> list[dict]:
        """
        Extract text from a PDF, returning a list of page dicts.

        Returns:
            List of dicts: [{"page": 1, "text": "...", "char_count": 123}, ...]

        Why page-by-page?
            - Preserves page metadata for citations ("see page 3")
            - Makes debugging easier (you can pinpoint bad extractions)
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        pages = []

        with pdfplumber.open(file_path) as pdf:
            logger.info(f"Parsing PDF: {path.name} ({len(pdf.pages)} pages)")

            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()

                if not text or not text.strip():
                    logger.warning(f"Page {page_num} has no extractable text (may be image/scan)")
                    continue

                # Clean up common PDF artifacts
                text = self._clean_text(text)

                pages.append({
                    "page": page_num,
                    "text": text,
                    "char_count": len(text),
                })

        if not pages:
            raise ValueError(f"No text could be extracted from {path.name}. Is it a scanned image PDF?")

        total_chars = sum(p["char_count"] for p in pages)
        logger.info(f"Extracted {len(pages)} pages, {total_chars} total characters from {path.name}")

        return pages

    def _clean_text(self, text: str) -> str:
        """
        Clean common PDF extraction artifacts.

        Common issues:
        - Extra whitespace/newlines
        - Ligature characters (ﬁ, ﬂ)
        - Hyphenated line breaks
        """
        import re

        # Replace multiple spaces/tabs with single space
        text = re.sub(r"[ \t]+", " ", text)

        # Replace 3+ newlines with 2 (preserve paragraph breaks, remove excess)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Fix hyphenated line breaks (word- \n word -> word word)
        text = re.sub(r"-\n(\w)", r"\1", text)

        # Replace common ligatures
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")

        return text.strip()
