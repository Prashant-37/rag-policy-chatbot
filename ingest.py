import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings



DATASET_DIR = "Dataset"
CHROMA_DIR = "chroma_db"

def load_markdown_docs():
    # Load all .md files from dataset/
    loader = DirectoryLoader(
        DATASET_DIR,
        glob="**/*.md",
        loader_cls=TextLoader,  # treats all as text
        show_progress=True,
    )
    docs = loader.load()
    return docs

def split_docs(docs):
    # For policies, slightly bigger chunks are fine
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)

def build_vectorstore(chunks):
    # Use a well-known embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vectordb.persist()
    return vectordb

if __name__ == "__main__":
    print("Loading markdown docs...")
    docs = load_markdown_docs()
    print(f"Loaded {len(docs)} documents.")

    print("Splitting into chunks...")
    chunks = split_docs(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Building and saving vector store...")
    _ = build_vectorstore(chunks)

    print("✅ Ingestion complete. Vector DB saved to:", CHROMA_DIR)
