"""
Library RAG Pipeline Orchestration
====================================
Strict pipeline for library-only research queries.
"""

import logging
from typing import List, Optional, Dict
from pathlib import Path

# Robust import handling for different execution environments
try:
    from .loader import load_documents, chunk_documents
    from .embedder import get_embedder
    from .retriever import create_vectorstore, load_vectorstore, get_retriever
    from .generator import get_llm, create_rag_prompt, create_qa_chain, generate_response
except ImportError:
    from src.loader import load_documents, chunk_documents
    from src.embedder import get_embedder
    from src.retriever import create_vectorstore, load_vectorstore, get_retriever
    from src.generator import get_llm, create_rag_prompt, create_qa_chain, generate_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """
    Library RAG Pipeline class.
    Configured specifically for research accuracy and citation tracking.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        embedder_provider: str = "huggingface",
        embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_provider: str = "ollama",
        llm_model: str = "phi3",
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        retrieval_k: int = 3,
        persist_dir: Optional[str] = "library_vectorstore"
    ):
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_k = retrieval_k
        self.persist_dir = persist_dir

        # Initialize components for factual retrieval
        logger.info("Initializing library embedder...")
        self.embedder = get_embedder(
            provider=embedder_provider,
            model_name=embedder_model
        )

        logger.info("Initializing library LLM (Deterministic Mode)...")
        self.llm = get_llm(
            provider=llm_provider,
            model_name=llm_model,
            temperature=0.0  # Force zero creativity for research accuracy
        )

        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None

    def load_and_index(self, force_rebuild: bool = False):
        """
        Load library documents and create/load the vector index.
        """
        persist_path = Path(self.persist_dir) if self.persist_dir else None
        
        if persist_path and persist_path.exists() and not force_rebuild:
            logger.info(f"Loading existing library vectorstore from {self.persist_dir}...")
            self.vectorstore = load_vectorstore(
                self.embedder,
                persist_dir=self.persist_dir
            )
        else:
            logger.info("Loading and chunking library documents...")
            documents = load_documents(self.data_dir)
            if not documents:
                logger.warning(f"No documents found in {self.data_dir}!")
                
            chunks = chunk_documents(
                documents,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            logger.info(f"Created {len(chunks)} chunks from {len(documents)} library documents.")

            logger.info("Creating new library vector index...")
            self.vectorstore = create_vectorstore(
                chunks,
                self.embedder,
                persist_dir=self.persist_dir
            )

        logger.info(f"Setting up retriever (k={self.retrieval_k})...")
        self.retriever = get_retriever(
            self.vectorstore,
            k=self.retrieval_k
        )

        logger.info("Creating library QA chain with strict context...")
        prompt = create_rag_prompt()
        self.qa_chain = create_qa_chain(self.llm, self.retriever, prompt)

    def query(self, question: str, return_sources: bool = True) -> Dict:
        """
        Query the library RAG pipeline.
        Only answers based on content present in the library data.
        """
        if self.qa_chain is None:
            raise RuntimeError("Library pipeline not initialized. Call load_and_index() first.")

        logger.info(f"Processing library query: {question}")
        # Uses the updated generator response logic
        response = generate_response(self.qa_chain, question, return_sources)
        return response

def main():
    """Main entry point for testing library agent independently."""
    pipeline = RAGPipeline()
    pipeline.load_and_index()

    # Example test query
    test_query = "Summarize the available research in the library."
    response = pipeline.query(test_query)
    
    print("\n" + "="*30)
    print(f"QUERY: {test_query}")
    print(f"ANSWER: {response['answer']}")
    if "sources" in response:
        print(f"SOURCES: {len(response['sources'])} snippets used.")
    print("="*30)

if __name__ == "__main__":
    main()