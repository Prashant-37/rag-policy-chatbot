# app.py

import os
import streamlit as st

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from pypdf import PdfReader  # remove if you don't want PDF support

CHROMA_DIR = "chroma_db"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


# ---------- RAG CORE (cached) ----------

@st.cache_resource
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    return vectordb


def build_prompt():
    template = """
You are an assistant that answers questions about internal policies.

Rules:
- Answer ONLY using the information in the context.
- If the answer is not clearly in the context, say:
  "I’m not sure based on the current policies I have access to."
- Be concise and practical.
- Prefer quoting or paraphrasing the policy text when possible.

Context:
{context}

Question:
{question}

Answer:
"""
    return PromptTemplate(
        input_variables=["context", "question"],
        template=template,
    )


@st.cache_resource
def get_qa_chain():
    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    llm = Ollama(
        model=OLLAMA_MODEL,
        temperature=0.2,
    )

    prompt = build_prompt()

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return qa_chain


# ---------- HELPERS FOR UPLOAD ----------

def extract_text_from_pdf(file) -> str:
    """Read a PDF file-like object and return all text."""
    reader = PdfReader(file)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pass
    return "\n".join(pages)


def file_to_documents(uploaded_file) -> list[Document]:
    """Convert one uploaded file into a list of chunked Documents."""
    filename = uploaded_file.name
    name_lower = filename.lower()

    # Read raw text based on file type
    if name_lower.endswith(".txt") or name_lower.endswith(".md"):
        raw_bytes = uploaded_file.read()
        text = raw_bytes.decode("utf-8", errors="ignore")
    elif name_lower.endswith(".pdf"):
        text = extract_text_from_pdf(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    base_doc = Document(
        page_content=text,
        metadata={
            "source": filename,
            "uploaded": True,
        },
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents([base_doc])
    return chunks


def add_uploaded_files_to_vectordb(files):
    """Take uploaded files, convert to docs, add to Chroma, and persist."""
    if not files:
        return 0

    vectordb = get_vectorstore()

    all_chunks = []
    for f in files:
        try:
            docs = file_to_documents(f)
            all_chunks.extend(docs)
        except ValueError as e:
            st.warning(str(e))

    if not all_chunks:
        return 0

    vectordb.add_documents(all_chunks)
    vectordb.persist()
    return len(all_chunks)


# ---------- STREAMLIT CHAT UI ----------

def main():
    st.set_page_config(page_title="Policy RAG Assistant", page_icon="📚")

    # Sidebar: upload documents
    st.sidebar.header("📂 Upload Documents")
    uploaded_files = st.sidebar.file_uploader(
        "Upload policy / internal docs",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("➕ Add to knowledge base") and uploaded_files:
        with st.spinner("Processing and indexing uploaded files..."):
            num_chunks = add_uploaded_files_to_vectordb(uploaded_files)
        if num_chunks > 0:
            st.sidebar.success(f"Added {num_chunks} chunks to the vector store.")
        else:
            st.sidebar.info("No valid documents were added.")

    st.title("📚 Policy RAG Assistant (Chat)")

    qa_chain = get_qa_chain()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! Ask me anything about your policies or uploaded documents.",
            }
        ]

    # Display past messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("Ask a question about your policies...")

    if user_input:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get answer from RAG
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = qa_chain({"query": user_input})
                answer = result["result"]
                sources = result.get("source_documents", [])

                # Build a nice answer string with optional sources text
                st.markdown(answer)

                if sources:
                    st.markdown("**Sources:**")
                    for i, doc in enumerate(sources, start=1):
                        source_name = doc.metadata.get("source", "unknown")
                        with st.expander(f"Source {i}: {source_name}"):
                            st.write(doc.page_content)

        # Save assistant message (only the answer text) to history
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )


if __name__ == "__main__":
    main()
