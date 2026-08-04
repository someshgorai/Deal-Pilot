"""Scraper node — discovers PDF links on a URL and filters by recency.

Flow:
  1. Fetch the page (static first, Playwright fallback for JS-rendered sites)
  2. Find all links pointing to PDFs (multiple detection strategies)
  3. Extract date context from surrounding HTML (parent row / div)
  4. Filter to only recent PDFs (within `days_threshold`)
"""

import logging
import re
from datetime import datetime
from urllib.parse import urljoin, urlparse, parse_qs

import requests
from bs4 import BeautifulSoup

from deal_pilot.state import RFPState

logger = logging.getLogger(__name__)

# Date extraction config

DATE_PATTERNS = [
    r"\b(\d{1,2}[-/.]\d{1,2}[-/.]\d{4})\b",
    r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})\b",
    r"\b((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})\b",
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
]

DATE_FORMATS = [
    "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y",
    "%d.%m.%Y", "%Y-%m-%d", "%Y/%m/%d",
    "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y",
    "%d %B %Y", "%d %b %Y",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Keywords that indicate a link points to a downloadable document
PDF_INDICATORS = (".pdf", "/pdf", "download", "document", "tender", "rfp", "upload")


# Helpers


def _get_link_context(tag) -> str:
    """Walk up from an <a> tag to grab surrounding text for date detection."""
    for parent_tag in ("tr", "li", "div", "td", "p", "article", "section"):
        parent = tag.find_parent(parent_tag)
        if parent:
            return parent.get_text(separator=" ", strip=True)
    return tag.get_text(strip=True)


def _extract_dates(text: str) -> list[str]:
    """Return ISO-format date strings found in *text*."""
    results: list[str] = []
    seen: set[str] = set()
    for pattern in DATE_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1).strip()
            for fmt in DATE_FORMATS:
                try:
                    dt = datetime.strptime(raw, fmt)
                    if 2000 <= dt.year <= 2030:
                        iso = dt.strftime("%Y-%m-%d")
                        if iso not in seen:
                            seen.add(iso)
                            results.append(iso)
                        break
                except ValueError:
                    continue
    return results


def _looks_like_pdf_link(href: str, link_text: str) -> bool:
    """Broad check: does this link likely point to a PDF / document?"""
    href_lower = href.lower()
    text_lower = link_text.lower()

    # Direct .pdf extension
    if href_lower.endswith(".pdf"):
        return True

    # URL path or query params contain pdf indicators
    parsed = urlparse(href_lower)
    full = parsed.path + parsed.query
    for indicator in PDF_INDICATORS:
        if indicator in full:
            return True

    # Link text mentions download / pdf / document
    for kw in ("pdf", "download", "view", "open", "click here", "document"):
        if kw in text_lower:
            return True

    return False


def _filter_by_days(entries: list[dict], days_threshold: int) -> list[dict]:
    """Keep entries whose most-recent date is within *days_threshold* of today.

    Entries with **no** parseable dates are included by default (safer).
    """
    now = datetime.now()
    kept: list[dict] = []
    for entry in entries:
        date_strs = entry.get("dates", [])
        if not date_strs:
            kept.append(entry)
            continue
        dates = [datetime.strptime(d, "%Y-%m-%d") for d in date_strs]
        age = (now - max(dates)).days
        if age <= days_threshold:
            kept.append(entry)
        else:
            logger.info("Skipped (age %d d): %s", age, entry["url"])
    return kept


# Static scraping

def _scrape_static(url: str) -> list[dict]:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return _parse_html(resp.content, url)


# Dynamic (Playwright) scraping


def _scrape_dynamic(url: str) -> list[dict]:
    """Full Playwright scrape: renders JS, captures network PDF requests too."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.warning("Playwright not installed — skipping dynamic scrape")
        return []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()

            # Track any PDF URLs that fly by in network requests
            network_pdfs: set[str] = set()

            def _on_response(response):
                ct = response.headers.get("content-type", "")
                req_url = response.url
                if "pdf" in ct.lower() or req_url.lower().endswith(".pdf"):
                    network_pdfs.add(req_url)

            page.on("response", _on_response)
            page.goto(url, wait_until="networkidle", timeout=60_000)

            # Give extra time for lazy-loaded content
            page.wait_for_timeout(3000)

            html = page.content()

            # Also grab PDF links via JS evaluation (catches href, onclick, etc.)
            js_pdf_links = page.evaluate("""() => {
                const links = [];
                document.querySelectorAll('a[href]').forEach(a => {
                    const href = a.href || '';
                    const text = a.innerText || '';
                    links.push({href, text});
                });
                return links;
            }""")

            browser.close()

        # Parse the rendered HTML normally
        entries = _parse_html(html.encode(), url)
        existing_urls = {e["url"] for e in entries}

        # Add any PDF links found via JS evaluation
        for js_link in js_pdf_links:
            href = js_link.get("href", "")
            text = js_link.get("text", "").strip()
            abs_url = urljoin(url, href)
            if abs_url not in existing_urls and _looks_like_pdf_link(href, text):
                existing_urls.add(abs_url)
                entries.append({
                    "url": abs_url,
                    "link_text": text[:200],
                    "context": text[:300],
                    "dates": _extract_dates(text),
                })

        # Add any network-intercepted PDF URLs
        for net_url in network_pdfs:
            if net_url not in existing_urls:
                existing_urls.add(net_url)
                entries.append({
                    "url": net_url,
                    "link_text": net_url.rsplit("/", 1)[-1],
                    "context": "",
                    "dates": [],
                })

        return entries

    except Exception as exc:
        logger.error("Playwright scraping failed: %s", exc)
        return []


# Shared HTML parser

def _parse_html(raw_html: bytes, base_url: str) -> list[dict]:
    soup = BeautifulSoup(raw_html, "html.parser")
    entries: list[dict] = []
    seen: set[str] = set()

    for link in soup.find_all("a", href=True):
        href = link["href"]
        link_text = link.get_text(strip=True)

        if not _looks_like_pdf_link(href, link_text):
            continue

        abs_url = urljoin(base_url, href)
        if abs_url in seen:
            continue
        seen.add(abs_url)

        context = _get_link_context(link)
        dates = _extract_dates(context)

        entries.append({
            "url": abs_url,
            "link_text": link_text[:200],
            "context": context[:300],
            "dates": dates,
        })
    return entries


# LangGraph node

def scrape_url(state: RFPState) -> dict:
    """Scrape *target_url* for PDF links, filter to last *days_threshold* days."""
    url = state["target_url"]
    days = state["days_threshold"]

    logger.info("🔍 Scraping %s  (last %d days)", url, days)

    # Static first
    entries = _scrape_static(url)

    # Playwright fallback (always try for JS-heavy sites)
    if not entries:
        logger.info("No static PDF links — trying Playwright …")
        entries = _scrape_dynamic(url)

    logger.info("Found %d PDF link(s) total", len(entries))

    filtered = _filter_by_days(entries, days)
    logger.info("After date filter: %d recent PDF(s)", len(filtered))

    return {
        "pdf_links": entries,
        "filtered_links": filtered,
    }
