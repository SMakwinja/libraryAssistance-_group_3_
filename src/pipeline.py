"""
Library RAG Pipeline Orchestration
====================================
Strict pipeline with similarity thresholding to prevent out-of-scope answers.
Ensures only data from the data directory is used.
"""

import logging
import os
from typing import List, Optional, Dict
from pathlib import Path

# Import strict components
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
    Library RAG Pipeline.
    Uses score thresholding to ignore queries not related to local documents.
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
        # Adjust threshold: 0.0 (match anything) to 1.0 (perfect match)
        # 0.4 to 0.5 is usually the "sweet spot" for MiniLM embeddings
        score_threshold: float = 0.3, 
        persist_dir: Optional[str] = "library_vectorstore"
    ):
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_k = retrieval_k
        self.score_threshold = score_threshold
        self.persist_dir = persist_dir

        # Initialize components with zero temperature for deterministic output[cite: 2, 4]
        logger.info("Initializing library components...")
        self.embedder = get_embedder(provider=embedder_provider, model_name=embedder_model)
        self.llm = get_llm(provider=llm_provider, model_name=llm_model, temperature=0.0)

        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None

    def load_and_index(self, force_rebuild: bool = False):
        """
        Load library documents and create/load the vector index.
        """
        persist_path = Path(self.persist_dir) if self.persist_dir else None
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        if persist_path and persist_path.exists() and not force_rebuild:
            logger.info(f"Loading library vectorstore from {self.persist_dir}...")
            self.vectorstore = load_vectorstore(self.embedder, persist_dir=self.persist_dir)
        else:
            logger.info(f"Scanning data directory: {self.data_dir}...")
            documents = load_documents(self.data_dir)
            
            if not documents:
                logger.error(f"No documents found in {self.data_dir}.")
                return
                
            chunks = chunk_documents(documents, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
            self.vectorstore = create_vectorstore(chunks, self.embedder, persist_dir=self.persist_dir)

        # STRICT RETRIEVER: Uses similarity_score_threshold
        # This will return 0 documents if the match score is below self.score_threshold
        logger.info(f"Configuring strict retriever (Threshold: {self.score_threshold})...")
        self.retriever = get_retriever(
            self.vectorstore,
            search_type="similarity_score_threshold",
            k=self.retrieval_k,
            score_threshold=self.score_threshold
        )

        prompt = create_rag_prompt()
        self.qa_chain = create_qa_chain(self.llm, self.retriever, prompt)

    def query(self, question: str, return_sources: bool = True) -> Dict:
        """
        Query the library. 
        If the question is out-of-scope, the retriever returns an empty list, 
        triggering the 'not available' response.
        """
        if self.qa_chain is None:
            return {"answer": "The library does not contain that information.", "sources": []}

        logger.info(f"Processing Library Query: {question}")
        response = generate_response(self.qa_chain, question, return_sources)
        return response

if __name__ == "__main__":
    pipeline = RAGPipeline()
    pipeline.load_and_index()
    
    # This should return the "not available" message because it isn't in your PDFs
    test_query = "who is the current president of malawi?"
    response = pipeline.query(test_query)
    
    print("\n" + "="*30)
    print(f"QUERY: {test_query}")
    print(f"ANSWER: {response['answer']}")
    print("="*30)