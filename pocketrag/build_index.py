from __future__ import annotations

import os
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
SUCCESS_PROMOS_DIR = BASE_DIR / "success_promos"
PROMO_INDEX_DIR = BASE_DIR / "promo_index"
COLLECTION_NAME = "success_promos"


def load_promo_documents() -> list[Document]:
    """Load all promo .txt files from the success_promos folder."""
    promo_files = sorted(SUCCESS_PROMOS_DIR.glob("*.txt"))

    if not promo_files:
        raise FileNotFoundError(
            f"No .txt files found in {SUCCESS_PROMOS_DIR}. "
            "Add your successful promos first."
        )

    documents: list[Document] = []
    for file_path in promo_files:
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            print(f"Skipping empty file: {file_path.name}")
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={"source": file_path.name},
            )
        )

    if not documents:
        raise ValueError("All promo files are empty. Add non-empty promo text files.")

    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split promo documents into embedding-friendly chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_index() -> None:
    """Build and persist the local Chroma index for successful promos."""
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is missing. Set it in your environment and try again."
        )

    documents = load_promo_documents()
    chunks = chunk_documents(documents)

    if PROMO_INDEX_DIR.exists():
        shutil.rmtree(PROMO_INDEX_DIR)
    PROMO_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PROMO_INDEX_DIR),
        collection_name=COLLECTION_NAME,
    )

    # Older versions expose persist(); newer ones auto-persist.
    if hasattr(vector_store, "persist"):
        vector_store.persist()

    print("Index build complete.")
    print(f"Promo files indexed: {len(documents)}")
    print(f"Total chunks stored: {len(chunks)}")
    print(f"Index path: {PROMO_INDEX_DIR}")


if __name__ == "__main__":
    build_index()
