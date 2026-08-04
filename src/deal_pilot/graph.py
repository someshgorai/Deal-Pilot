"""LangGraph pipeline — wires the five nodes into a sequential state graph.

    scrape_url -> download_pdfs -> build_rag -> analyze_rfps -> format_report

"""

from langgraph.graph import END, START, StateGraph

from deal_pilot.nodes.analyzer import analyze_rfps
from deal_pilot.nodes.downloader import download_pdfs
from deal_pilot.nodes.formatter import format_report
from deal_pilot.nodes.rag_builder import build_rag
from deal_pilot.nodes.scraper import scrape_url
from deal_pilot.state import RFPState


def create_graph():
    """Build and compile the Deal Pilot state graph."""
    graph = StateGraph(RFPState)

    # Add nodes
    graph.add_node("scrape_url", scrape_url)
    graph.add_node("download_pdfs", download_pdfs)
    graph.add_node("build_rag", build_rag)
    graph.add_node("analyze_rfps", analyze_rfps)
    graph.add_node("format_report", format_report)

    # Wire edges (sequential)
    graph.add_edge(START, "scrape_url")
    graph.add_edge("scrape_url", "download_pdfs")
    graph.add_edge("download_pdfs", "build_rag")
    graph.add_edge("build_rag", "analyze_rfps")
    graph.add_edge("analyze_rfps", "format_report")
    graph.add_edge("format_report", END)

    return graph.compile()
