# rag_cli.py  -- Ollama-based RAG

import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

CHROMA_DIR = "chroma_db"
# You can change this to any model you pulled: llama3.2, mistral, etc.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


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


def create_qa_chain():
    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    # 🔥 Local LLM via Ollama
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


def main():
    print(f"🚀 Loading RAG QA chain with Ollama model: {OLLAMA_MODEL} ...")
    qa_chain = create_qa_chain()
    print("✅ Ready! Ask questions about your policies.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ")
        if query.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        result = qa_chain({"query": query})
        answer = result["result"]
        sources = result.get("source_documents", [])

        print("\nAssistant:", answer)
        print("\nSources:")
        for i, doc in enumerate(sources):
            print(f"  [{i+1}] {doc.metadata.get('source', 'unknown')}")
        print("-" * 60)


if __name__ == "__main__":
    main()
