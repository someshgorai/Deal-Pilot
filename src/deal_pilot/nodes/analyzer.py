"""Analyzer node — sends retrieved context to OpenRouter LLM for structured analysis."""

import logging
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from deal_pilot.state import RFPState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an expert RFP (Request for Proposal) analyst. Your job is to produce a
comprehensive, well-structured summary of RFP documents.

Analyze the provided RFP content and extract **every** piece of important
information organized under these headings (skip any heading that has no data):

## 📌 Executive Summary
A concise 2-3 sentence overview of what this RFP is about.

## 📋 Key Requirements
Bulleted list of all major requirements, deliverables, and scope items.

## 📅 Important Dates & Deadlines
Table with columns: Event | Date | Notes

## 📜 Required Certificates & Compliance
All certifications, licenses, registrations, or compliance requirements.

## 💰 Budget & Financial Information
Budget range, payment terms, financial guarantees, EMD/bid security details.

## 🏢 Eligibility & Qualifications
Who can apply, minimum experience, turnover requirements, past performance.

## 🔧 Technical Specifications
Key technical requirements, standards, or specifications.

## 📝 Submission Details
How, where, and when to submit. Formats required, number of copies, etc.

## 📞 Contact Information
Point-of-contact names, emails, phone numbers, addresses.

## ⚠️ Terms, Conditions & Penalties
Warranty, penalty clauses, termination conditions, dispute resolution.

## 🔑 Other Important Information
Anything else a bidder absolutely must know.

Be thorough. Miss nothing. Use bullet points for clarity. Quote exact figures,
dates, and names from the source documents when available.\
"""

USER_PROMPT = """\
Here is the extracted content from the RFP document(s). Analyze it completely:

{context}\
"""


def analyze_rfps(state: RFPState) -> dict:
    """Run each retrieved context through the LLM for structured analysis."""
    contexts = state.get("rfp_contexts") or []

    if not contexts:
        return {"rfp_analyses": []}

    # Build OpenRouter-backed LLM
    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://deal-pilot.local",
            "X-Title": "Deal Pilot RFP Analyzer",
        },
        temperature=0.1,        # low temp → factual extraction
        max_tokens=4096,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])

    chain = prompt | llm | StrOutputParser()
    
    rfp_analyses = []

    for item in contexts:
        path = item["path"]
        context = item["context"]
        
        if not context or context.startswith("No PDF") or context.startswith("Could not"):
            rfp_analyses.append({
                "path": path,
                "analysis": "No context retrieved for this document."
            })
            continue

        filename = os.path.basename(path)
        logger.info("🤖 Sending %d chars to LLM for analysis of %s …", len(context), filename)
        try:
            analysis = chain.invoke({"context": context})
            logger.info("✅ Analysis complete for %s (%d chars)", filename, len(analysis))
            rfp_analyses.append({
                "path": path,
                "analysis": analysis
            })
        except Exception as exc:
            logger.error("❌ LLM analysis failed for %s: %s", filename, exc)
            rfp_analyses.append({
                "path": path,
                "analysis": f"Analysis failed: {exc}"
            })

    return {"rfp_analyses": rfp_analyses}
