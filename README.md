# AI Resume Screening & RAG Chatbot 🚀

An advanced Applicant Tracking System (ATS) dashboard and AI-powered Resume Screening Tool. This application allows recruiters and hiring managers to instantly evaluate a candidate's resume against a job description, and features a powerful Retrieval-Augmented Generation (RAG) chatbot for interactive questioning.

## ✨ Core Features
1. **Instant ATS Analysis:** Extracts text from uploaded PDF resumes and evaluates it against the provided Job Description using **Llama 3 (70B)** (via Groq).
2. **Match Dashboard:** Automatically generates a comprehensive Match Score, Strengths, Missing Skills, and an Overall Fit assessment.
3. **RAG Fusion Conversational Chatbot:** Allows recruiters to ask natural-language questions about the candidate's experience. Uses Reciprocal Rank Fusion to dissect queries into 3 sub-queries, search a FAISS vector database (created via Google Embeddings), and synthesize the highly-relevant chunks into accurate answers.
4. **Session-Safe Concurrency:** Vector databases and chat histories are completely isolated in `st.session_state`, ensuring multi-recruiter safety without data leakage.
5. **Robust Error Handling:** Features exponential back-off retries to elegantly handle LLM rate limits without server crashes.

## ⚙️ Tech Stack
* **Frontend:** Streamlit 🎈
* **Core Language:** Python 3
* **LLM Engine:** Groq API (`llama-3.3-70b-versatile`)
* **Vector Embeddings:** Google Generative AI (`models/gemini-embedding-001`)
* **Vector Store:** FAISS (Facebook AI Similarity Search)
* **Framework:** LangChain (`langchain-groq`, `langchain-google-genai`, `langchain-community`)

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/agl724/ResumeChecker.git
   cd ResumeChecker
   ```
2. **Set up a Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure Environment Variables:**
   Create a `.env` file in the root directory and add your API Keys:
   ```env
   GOOGLE_API_KEY="your_google_ai_studio_api_key_here"
   GROQ_API_KEY="your_groq_api_key_here"
   ```
5. **Run the Application locally:**
   ```bash
   streamlit run app.py
   ```

## 🧠 Architecture Overview

### 1. Overall System Architecture
![System Architecture](images/system_architecture.jpeg)

### 2. RAG Fusion Mechanism
![RAG Fusion](images/rag_fusion_architecture.jpeg)

### 3. API Key Routing & Security
![API Security](images/api_key_routing.jpeg)

This project merges methodologies from several cutting-edge RAG repos:
* **The Analyzer:** Performs single-pass prompting over the raw text extraction to return structural ATS insight.
* **The RAG Engine:** The resume text is chunked into overlapping segments (1000 char size, 200 char overlap) and stored in FAISS. When a recruiter queries the chatbot, the question is factored by an LLM into multiple explicit sub-queries. The engine retrieves the top chunks for all sub-queries, fuses the ranks mathematically, and delivers the precisely grounded context to Llama-3 to generate the answer.
