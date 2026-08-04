"""Deal Pilot — CLI entry point.
"""

import argparse
import logging
import os
import sys

from dotenv import load_dotenv


def _setup_logging():
    os.makedirs("data/logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler("data/logs/deal_pilot.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def run(url: str, days: int = 30) -> str:
    """Run the full Deal Pilot pipeline and return the report."""
    load_dotenv()
    _setup_logging()
    logger = logging.getLogger(__name__)

    # Validate env
    if not os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY") == "your_openrouter_api_key_here":
        logger.error("❌ Set OPENROUTER_API_KEY in your .env file")
        logger.error("   Get a free key at https://openrouter.ai/keys")
        sys.exit(1)

    # Build + invoke graph
    from deal_pilot.graph import create_graph

    logger.info("🚀 Deal Pilot starting")
    logger.info("   URL  : %s", url)
    logger.info("   Days : %d", days)

    graph = create_graph()

    result = graph.invoke({
        "target_url": url,
        "days_threshold": days,
        "pdf_links": [],
        "filtered_links": [],
        "downloaded_paths": [],
        "rfp_contexts": [],
        "rfp_analyses": [],
        "report": "",
    })

    report = result.get("report", "")
    print("\n" + report)
    return report


def cli():
    """CLI entry point (registered in pyproject.toml)."""
    parser = argparse.ArgumentParser(
        prog="deal-pilot",
        description="🚀 Deal Pilot — RFP Analyzer (LangChain + LangGraph)",
    )
    parser.add_argument("url", help="URL to scrape for RFP documents")
    parser.add_argument(
        "--days", type=int, default=30,
        help="Only include RFPs from the last N days (default: 30)",
    )
    args = parser.parse_args()
    run(args.url, args.days)


if __name__ == "__main__":
    cli()
