# backend/rag.py
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

DOCS = [
    "AUTOSAR is a standardized automotive software architecture.",
    "RAG stands for Retrieval-Augmented Generation.",
    "LangChain helps build LLM-powered applications."
]

llm: Ollama = None
retriever = None

def init_rag():
    global llm, retriever

    documents = [Document(page_content=d) for d in DOCS]

    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    docs = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(docs, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = Ollama(model="llama3") 
    print("RAG system initialized.")


def answer_question(query: str) -> str:
    global llm, retriever

    if llm is None or retriever is None:
        raise RuntimeError("RAG system not initialized. Call init_rag() first.")

    docs = retriever.invoke(query)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""Answer the question using the context below.

{context}

Question: {query}
"""
    return llm.invoke(prompt)
