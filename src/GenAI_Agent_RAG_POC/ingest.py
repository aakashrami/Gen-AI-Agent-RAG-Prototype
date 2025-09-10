import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- CONFIGURATION ---
DATA_PATH = "data"
CHROMA_DB_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def main():
    """Main function to ingest data and create the vector database."""
    print("Starting data ingestion...")

    # --- LOAD DOCUMENTS ---
    print(f"Loading documents from: {DATA_PATH}")
    loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    if not documents:
        print("No documents found. Please add some PDFs to the 'data' directory.")
        return

    # --- SPLIT DOCUMENTS INTO CHUNKS ---
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    text_chunks = text_splitter.split_documents(documents)
    print(f"Created {len(text_chunks)} text chunks.")

    # --- LOAD EMBEDDING MODEL ---
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # --- CREATE AND PERSIST VECTOR DATABASE ---
    print(f"Creating and persisting vector database to: {CHROMA_DB_PATH}")
    vector_db = Chroma.from_documents(
        documents=text_chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DB_PATH
    )
    print("Data ingestion complete.")


if __name__ == "__main__":
    main()
