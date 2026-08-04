"""LangGraph state definition for the RFP analysis pipeline."""

from typing import TypedDict


class RFPState(TypedDict):
    """State that flows through every node in the graph.

    All values are plain serializable types (str, int, list, dict)
    so they survive LangGraph state transitions cleanly.
    """

    # Inputs
    target_url: str          # URL to scrape for RFP PDF links
    days_threshold: int      # Only include RFPs from the last N days

    # Scraper output
    pdf_links: list          # All PDF entries found on the page
    filtered_links: list     # Entries that passed the date filter

    # Downloader output
    downloaded_paths: list   # Local file paths of downloaded PDFs

    # RAG output
    rfp_contexts: list[dict] # list of {"path": str, "context": str}

    # Analyzer output
    rfp_analyses: list[dict] # list of {"path": str, "analysis": str}

    # Formatter output
    report: str              # Final markdown report
