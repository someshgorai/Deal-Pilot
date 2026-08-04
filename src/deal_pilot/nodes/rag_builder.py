"""RAG builder node — PyPDFLoader → TextSplitter → FAISS → Retriever.

This is the core RAG pipeline:
  1. Load every downloaded PDF with PyPDFLoader
  2. Split into overlapping chunks with RecursiveCharacterTextSplitter
  3. Embed with local HuggingFaceEmbeddings (all-MiniLM-L6-v2)
  4. Build a separate FAISS vector store for each PDF
  5. Retrieve the most relevant chunks for targeted RFP queries
"""

import logging
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from deal_pilot.state import RFPState

logger = logging.getLogger(__name__)

# Targeted queries to pull every angle of important RFP information
RETRIEVAL_QUERIES = [
    "key requirements qualifications and eligibility criteria",
    "submission deadline due date and important dates schedule",
    "required certificates certifications and compliance",
    "budget financial information cost and pricing",
    "scope of work deliverables and objectives",
    "contact information submission details and address",
    "technical specifications and standards",
    "terms and conditions penalties and warranties",
]


def build_rag(state: RFPState) -> dict:
    """Build a FAISS vector store for each downloaded PDF, retrieve key chunks per document."""
    paths = state.get("downloaded_paths") or []

    if not paths:
        logger.warning("No PDFs to process.")
        return {"rfp_contexts": []}

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    rfp_contexts = []

    for path in paths:
        try:
            # 1. Load PDF
            loader = PyPDFLoader(path)
            docs = loader.load()
            if not docs:
                logger.warning("Could not extract text from %s", path)
                continue
            logger.info("📄 Loaded %d page(s) from %s", len(docs), os.path.basename(path))
            
            # 2. Split into chunks
            chunks = splitter.split_documents(docs)
            logger.info("✂  Split into %d chunks for %s", len(chunks), os.path.basename(path))

            # 3. Embed + build FAISS index
            vectorstore = FAISS.from_documents(chunks, embeddings)
            logger.info("🧠 FAISS index built (%d vectors)", vectorstore.index.ntotal)

            # 4. Retrieve relevant chunks
            # k=10 is plenty per document since we're not competing with other docs
            retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

            collected: list[str] = []
            seen: set[str] = set()

            for query in RETRIEVAL_QUERIES:
                results = retriever.invoke(query)
                for doc in results:
                    fingerprint = doc.page_content[:120]
                    if fingerprint not in seen:
                        seen.add(fingerprint)
                        page = doc.metadata.get("page", "?")
                        collected.append(
                            f"[p.{page}]\n{doc.page_content}"
                        )

            context = "\n\n---\n\n".join(collected)
            logger.info("🔎 Retrieved %d unique chunks for %s", len(collected), os.path.basename(path))
            
            rfp_contexts.append({
                "path": path,
                "context": context
            })
            
        except Exception as exc:
            logger.error("Failed to process RAG for %s: %s", path, exc)

    return {"rfp_contexts": rfp_contexts}
