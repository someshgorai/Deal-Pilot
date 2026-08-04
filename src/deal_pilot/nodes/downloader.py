"""Downloader node — downloads filtered PDFs to data/raw/.

Validates that downloads are actual PDF files (checks magic bytes).
"""

import logging
import os
from urllib.parse import urlparse, unquote

import requests

from deal_pilot.state import RFPState

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

SAVE_DIR = os.path.join("data", "raw")
PDF_MAGIC = b"%PDF"


def _derive_filename(url: str, index: int) -> str:
    """Get a reasonable filename from the URL, or fall back to rfp_N.pdf."""
    path = unquote(urlparse(url).path)
    basename = os.path.basename(path).strip()

    if basename and len(basename) > 4:
        if not basename.lower().endswith(".pdf"):
            basename += ".pdf"
        return basename

    return f"rfp_{index}.pdf"


def download_pdfs(state: RFPState) -> dict:
    """Download every PDF in *filtered_links* and return their local paths."""
    links = state.get("filtered_links") or []

    if not links:
        logger.warning("No PDFs to download.")
        return {"downloaded_paths": []}

    os.makedirs(SAVE_DIR, exist_ok=True)
    paths: list[str] = []

    for i, entry in enumerate(links, 1):
        url = entry["url"]
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
            resp.raise_for_status()

            # Validate it's actually a PDF
            content_type = resp.headers.get("content-type", "").lower()
            is_pdf = (
                "pdf" in content_type
                or resp.content[:4] == PDF_MAGIC
                or url.lower().endswith(".pdf")
            )

            if not is_pdf:
                logger.warning("Skipping non-PDF: %s (content-type: %s)", url, content_type)
                continue

            filename = _derive_filename(url, i)
            filepath = os.path.join(SAVE_DIR, filename)

            with open(filepath, "wb") as fh:
                fh.write(resp.content)

            size_kb = len(resp.content) / 1024
            paths.append(filepath)
            logger.info("⬇  [%d/%d] %s (%.0f KB)", i, len(links), filename, size_kb)

        except Exception as exc:
            logger.error("Failed to download %s: %s", url, exc)

    logger.info("Downloaded %d / %d PDFs", len(paths), len(links))
    return {"downloaded_paths": paths}
