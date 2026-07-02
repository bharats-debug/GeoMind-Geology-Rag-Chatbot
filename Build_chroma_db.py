"""
build_chroma_db.py — ONE-TIME LOCAL SCRIPT

Run this on your own machine (not on Streamlit Cloud) to build the
chroma_db/ folder from the PDFs in textbooks/. Once built, zip chroma_db/
and upload the zip to Google Drive — that's what app.py downloads at
runtime, so production never needs the PDFs or this script.

Usage:
    1. Put your textbook PDFs in a ./textbooks/ folder next to this script.
    2. pip install langchain-community langchain-text-splitters langchain-huggingface langchain-chroma pymupdf
    3. python build_chroma_db.py
    4. A chroma_db/ folder appears next to this script. Zip THAT folder
       (see deployment guide for the exact zip command) and upload it.
"""

from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Keep these identical to the values in app.py — the embedding model in
# particular MUST match, or similarity search will silently return garbage.
TEXTBOOKS_DIR = Path("textbooks")
CHROMA_DIR    = Path("chroma_db")
EMBED_MODEL   = "all-MiniLM-L6-v2"
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150


def main():
    pdfs = sorted(TEXTBOOKS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {TEXTBOOKS_DIR.resolve()}. Add your textbook "
              f"PDFs there first.")
        return

    print(f"Found {len(pdfs)} PDF(s):")
    for p in pdfs:
        print(f"  - {p.name}")

    print(f"\nLoading embedding model '{EMBED_MODEL}' (downloads on first run)\u2026")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    all_docs = []
    for pdf in pdfs:
        print(f"Processing {pdf.name}\u2026")
        try:
            chunks = splitter.split_documents(PyMuPDFLoader(str(pdf)).load())
            for d in chunks:
                d.metadata["source_name"] = pdf.stem
                d.metadata["source_type"] = "textbook"
            all_docs.extend(chunks)
            print(f"  -> {len(chunks)} chunks")
        except Exception as e:
            print(f"  !! FAILED: {e}")

    if not all_docs:
        print("\nNo chunks were produced — nothing to build. Check the errors above.")
        return

    print(f"\nEmbedding {len(all_docs)} chunks into Chroma at {CHROMA_DIR.resolve()}\u2026")
    print("(This can take a few minutes for large textbooks.)")

    Chroma.from_documents(
        all_docs, embedding=embeddings, persist_directory=str(CHROMA_DIR)
    )

    print(f"\nDone. chroma_db/ is ready at {CHROMA_DIR.resolve()}")
    print("Next: zip the chroma_db/ folder and upload it to Google Drive.")


if __name__ == "__main__":
    main()