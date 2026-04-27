# """
# Document Loader and Chunker
# ===========================
# """

# from pathlib import Path
# from typing import List, Optional
# from langchain_community.document_loaders import (
#     TextLoader,
#     PyPDFLoader,
#     WebBaseLoader,
#     DirectoryLoader
# )
# from langchain.text_splitter import (
#     RecursiveCharacterTextSplitter,
#     MarkdownHeaderTextSplitter,
#     TokenTextSplitter
# )


# def load_documents(data_dir: str = "data/") -> List:
#     """
#     Load documents from the data directory.
#     TODO: Extend to support more file types (PDF, HTML, etc.)
#     """
#     path = Path(data_dir)
#     documents = []

#     # Basic text file loading - extend this for your scenario
#     for file_path in path.glob("*.txt"):
#         loader = TextLoader(str(file_path), encoding="utf-8")
#         documents.extend(loader.load())

#     # TODO: Add PDF loader
#     # for pdf_path in path.glob("*.pdf"):
#     #     loader = PyPDFLoader(str(pdf_path))
#     #     documents.extend(loader.load())

#     return documents


# def chunk_documents(
#     documents: List,
#     chunk_size: int = 500,
#     chunk_overlap: int = 50,
#     chunking_strategy: str = "recursive"
# ) -> List:
#     """
#     Split documents into chunks.

#     Students MUST modify this function:
#     - Experiment with different chunk sizes
#     - Try different text splitters (Markdown, Token-based)
#     - Add metadata to chunks (source, page number, etc.)
#     """
#     if chunking_strategy == "recursive":
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=chunk_size,
#             chunk_overlap=chunk_overlap,
#             separators=["\n\n", "\n", " ", ""]
#         )
#     elif chunking_strategy == "markdown":
#         headers_to_split_on = [
#             ("#", "Header 1"),
#             ("##", "Header 2"),
#             ("##", "Header 3"),
#         ]
#         splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
#     elif chunking_strategy == "token":
#         splitter = TokenTextSplitter(
#             chunk_size=chunk_size,
#             chunk_overlap=chunk_overlap
#         )
#     else:
#         raise ValueError(f"Unknown chunking strategy: {chunking_strategy}")

#     chunks = splitter.split_documents(documents)

#     # TODO: Add custom chunk metadata
#     # for i, chunk in enumerate(chunks):
#     #     chunk.metadata["chunk_id"] = i

#     return chunks


# if __name__ == "__main__":
#     docs = load_documents()
#     chunks = chunk_documents(docs)
#     print(f"Loaded {len(docs)} documents, created {len(chunks)} chunks")

"""
Library Document Loader and Chunker
====================================
"""

from pathlib import Path
from typing import List, Optional
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_documents(data_dir: str = "data/library/") -> List:
    """
    Load library documents from the specified directory.
    Supports .txt, .md, .pdf files with metadata preservation.
    """
    path = Path(data_dir)
    documents = []

    # Load text files
    for file_path in path.glob("*.txt"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_type"] = "library"
            doc.metadata["file_type"] = "txt"
        documents.extend(docs)

    # Load markdown files
    for file_path in path.glob("*.md"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_type"] = "library"
            doc.metadata["file_type"] = "md"
        documents.extend(docs)

    # Load PDF files
    for file_path in path.glob("*.pdf"):
        loader = PyPDFLoader(str(file_path))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_type"] = "library"
            doc.metadata["file_type"] = "pdf"
            doc.metadata["page"] = doc.metadata.get("page", 0)
        documents.extend(docs)

    return documents


def chunk_documents(
    documents: List,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    chunking_strategy: str = "recursive"
) -> List:
    """
    Split library documents into chunks with metadata preservation.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    # Preserve and add metadata
    for chunk in chunks:
        if "source" not in chunk.metadata:
            chunk.metadata["source"] = "library"

    return chunks


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} library documents, created {len(chunks)} chunks")
