"""
Library Research Assistant - CLI Interface
==========================================
Final integrated CLI for the specialized Library RAG pipeline.
"""

import argparse
import sys
import logging
import os
from src.pipeline import RAGPipeline

def interactive_mode(pipeline: RAGPipeline):
    """Run the Library Assistant in interactive research mode."""
    print("\n" + "=" * 60)
    print("LIBRARY RESEARCH AGENT")
    print("=" * 60)
    print("Commands: 'quit' to exit | 'rebuild' to re-index documents\n")

    while True:
        try:
            query = input("Research Query > ").strip()

            if query.lower() in ["quit", "exit", "q"]:
                print("Ending research session. Goodbye!")
                break

            if query.lower() == "rebuild":
                print("Re-indexing library collection...")
                # This forces the loader.py logic to run again
                pipeline.load_and_index(force_rebuild=True)
                continue

            if not query:
                continue

            # Execute the query through the pipeline
            response = pipeline.query(query, return_sources=True)

            print(f"\nAssistant: {response['answer']}")

            # Specialized metadata display for research purposes
            if "sources" in response and response["sources"]:
                print("\n--- Document Evidence ---")
                for i, source in enumerate(response["sources"], 1):
                    meta = source.get('metadata', {})
                    # Pulls from your loader.py metadata logic[cite: 1]
                    source_name = meta.get('source', 'Unknown File')
                    page_info = f" (Page {meta.get('page')})" if 'page' in meta else ""
                    file_ext = meta.get('file_type', 'txt').upper()
                    
                    print(f"[{i}] {source_name}{page_info} [{file_ext}]")
                    # Show a small snippet of the evidence
                    snippet = source['content'].replace('\n', ' ')[:120]
                    print(f"    Context: \"{snippet}...\"")
            print("-" * 60)

        except KeyboardInterrupt:
            print("\nSession interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n[Error]: {e}\n")

def main():
    parser = argparse.ArgumentParser(description="Library RAG Assistant CLI")
    
    # Modes
    parser.add_argument("--mode", choices=["interactive", "demo"], default="interactive")
    
    # Data & Indexing - Ensure these folders exist in your project
    parser.add_argument("--data-dir", default="data/", help="Path to research docs")
    parser.add_argument("--persist-dir", default="library_vectorstore", help="Vector DB storage")
    
    # Model Configurations
    parser.add_argument("--embedder", default="huggingface", choices=["huggingface", "ollama"])
    parser.add_argument("--llm", default="ollama", choices=["ollama"])
    parser.add_argument("--llm-model", default="phi3", help="LLM model (e.g., phi3, llama3)")
    
    # RAG Hyperparameters specialized for research
    parser.add_argument("--k", type=int, default=3, help="Number of source chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=400, help="Size of document snippets")

    args = parser.parse_args()

    # Suppress verbose logging for a cleaner CLI experience
    logging.getLogger("langchain").setLevel(logging.ERROR)

    print("System: Initializing Library Pipeline...")
    
    try:
        pipeline = RAGPipeline(
            data_dir=args.data_dir,
            embedder_provider=args.embedder,
            llm_provider=args.llm,
            llm_model=args.llm_model,
            retrieval_k=args.k,
            chunk_size=args.chunk_size,
            persist_dir=args.persist_dir
        )

        # Check if index already exists to avoid slow re-loading
        if os.path.exists(args.persist_dir):
            print(f"System: Found existing index in '{args.persist_dir}'. Skipping document load.")
            pipeline.load_and_index(force_rebuild=False)
        else:
            print("System: No index found. Starting document ingestion (this may take a moment)...")
            pipeline.load_and_index(force_rebuild=True)

        if args.mode == "interactive":
            interactive_mode(pipeline)
        else:
            # Simple demo query
            print("\nRunning Demo Query...")
            res = pipeline.query("What are the key findings in these documents?")
            print(f"Answer: {res['answer']}")

    except Exception as e:
        print(f"Critical Initialization Failure: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()