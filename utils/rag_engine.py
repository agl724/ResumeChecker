import os
import time
from itertools import islice
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage


# ─────────────────────────────────────────────
# Text chunking helper
# ─────────────────────────────────────────────
def get_text_chunks(text: str) -> list[str]:
    """Split raw resume text into overlapping chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_text(text)


# ─────────────────────────────────────────────
# Vector Store initialisation
# ─────────────────────────────────────────────
def initialize_rag_pipeline(resume_text: str):
    """
    Chunk the resume, embed every chunk with Gemini Embeddings,
    and return a FAISS in-memory vector store.
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty – cannot build vector store.")

    chunks = get_text_chunks(resume_text)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    store = FAISS.from_texts(chunks, embedding=embeddings)
    return store


# ─────────────────────────────────────────────
# LLM wrapper
# ─────────────────────────────────────────────
class ChatBot_Agent:
    """
    Thin wrapper around ChatGoogleGenerativeAI with built-in
    retry logic for 429 RESOURCE_EXHAUSTED errors.
    """

    def __init__(self):
        self.llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, groq_api_key=os.getenv("GROQ_API_KEY"))

    def invoke_with_retry(self, messages: list, max_retries: int = 3) -> str:
        """
        Call the LLM, sleeping and retrying on 429 quota errors.
        Falls back gracefully after max_retries attempts.
        """
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke(messages)
                return response.content
            except Exception as exc:
                err = str(exc)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    wait = 2 ** attempt          # exponential back-off: 1 s, 2 s, 4 s
                    time.sleep(wait)
                    continue                      # retry
                # For any other error, re-raise immediately
                raise
        # exhausted all retries
        return (
            "⚠️ The Gemini API quota is currently exhausted. "
            "Please wait a moment and try again, or upgrade your Google API plan."
        )

    def generate_subquestions(self, question: str) -> list[str]:
        """
        Adapted from llm_agent.py in Repo 3.
        Breaks the user's question into 3 focused sub-queries for RAG Fusion.
        Falls back to returning just the original question on failure.
        """
        system_message = SystemMessage(content="""
          You are an expert in applicant evaluation. Separate this query into 3 more focused 
          aspects for efficient resume retrieval.
          Only use the information provided in the initial query.
          Put each result on one line, separated by a linebreak.
          """)
        user_message = HumanMessage(
            content=f"Generate 3 sub-queries based on: {question}"
        )
        result = self.invoke_with_retry([system_message, user_message])
        # If it's an error/quota message, skip sub-queries
        if result.startswith("⚠️"):
            return []
        return [q for q in result.split("\n") if q.strip()]


# ─────────────────────────────────────────────
# RAG Retriever with Reciprocal Rank Fusion
# ─────────────────────────────────────────────
class RAGRetriever:
    """
    Adapted from retriever.py in Repo 3.
    Implements Reciprocal Rank Fusion across multiple sub-queries.
    """

    def __init__(self, vectorstore_db):
        self.vectorstore = vectorstore_db

    def _reciprocal_rank_fusion(self, ranked_lists: list[dict], k: int = 50) -> dict:
        """Merge multiple ranked doc lists via RRF scoring."""
        fused: dict[str, float] = {}
        for doc_scores in ranked_lists:
            for rank, doc in enumerate(doc_scores.keys()):
                fused[doc] = fused.get(doc, 0.0) + 1.0 / (rank + k)
        return dict(sorted(fused.items(), key=lambda x: x[1], reverse=True))

    def _retrieve_docs(self, question: str, k: int = 5) -> dict[str, float]:
        """Similarity search the FAISS store, returning {chunk_text: score}."""
        results = self.vectorstore.similarity_search_with_score(question, k=k)
        return {doc.page_content: float(score) for doc, score in results}

    def retrieve_and_rerank(self, queries: list[str]) -> list[str]:
        """
        Run similarity search for every query, fuse with RRF,
        and return the top-5 unique chunks ordered by relevance.
        """
        ranked_lists = [self._retrieve_docs(q) for q in queries]
        fused = self._reciprocal_rank_fusion(ranked_lists)
        return list(islice(fused.keys(), 5))


# ─────────────────────────────────────────────
# Public answer function (called from app.py)
# ─────────────────────────────────────────────
def answer_question(question: str, vector_store, chat_history: list) -> str:
    """
    Full RAG-Fusion pipeline:
      1. Generate sub-queries via LLM
      2. Retrieve & rerank resume chunks
      3. Generate grounded answer with chat-history context
    """
    if not vector_store:
        return "Vector Store not initialized! Please analyze a resume first."

    llm_agent = ChatBot_Agent()
    retriever = RAGRetriever(vector_store)

    # ── Step 1: build sub-query list (RAG Fusion) ─────────────────
    subquestions = llm_agent.generate_subquestions(question)
    all_queries = [question] + subquestions          # original + sub-queries

    # ── Step 2: retrieve and fuse ─────────────────────────────────
    top_chunks = retriever.retrieve_and_rerank(all_queries)
    context = "\n\n".join(top_chunks)

    # ── Step 3: build history string ──────────────────────────────
    history_text = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in chat_history
    )

    # ── Step 4: generate final answer ────────────────────────────
    system_message = SystemMessage(content="""
        You are an expert HR assistant. Answer the user's question based ONLY on the
        provided resume context. If the answer is not in the context, say
        "I cannot find this information in the candidate's resume."
        Do NOT invent information. Use the chat history naturally to understand
        follow-up questions without explicitly mentioning it.
        """)

    user_message = HumanMessage(
        content=f"Chat History:\n{history_text}\n\nResume Context:\n{context}\n\nQuestion:\n{question}"
    )

    return llm_agent.invoke_with_retry([system_message, user_message])
