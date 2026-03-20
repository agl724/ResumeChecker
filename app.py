import streamlit as st
import os
from dotenv import load_dotenv
from utils.document_processor import get_pdf_text
from utils.analyzer import analyze_resume
from utils.rag_engine import initialize_rag_pipeline, answer_question

load_dotenv()

st.set_page_config(page_title="AI Resume Screening Tool", layout="wide", page_icon="📝")

# Apple-inspired design CSS from ATS repo references
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f7;
        color: #1d1d1f;
        font-family: -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stButton>button {
        background-color: #0071e3;
        color: white;
        border-radius: 20px;
        font-weight: bold;
    }
    .stTextInput>div>div>input {
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("AI Resume Screening Tool")
st.markdown("Evaluate candidate fit rapidly and ask natural questions about their resume.")

st.sidebar.header("Job Details")
job_description = st.sidebar.text_area("Job Description", height=200, placeholder="Paste the full job description here...")

st.sidebar.header("Resume Upload")
uploaded_file = st.sidebar.file_uploader("Upload candidate resume (PDF)", type=["pdf"])

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "rag_setup_done" not in st.session_state:
    st.session_state.rag_setup_done = False

analyze_btn = st.sidebar.button("Analyze Candidate")

if analyze_btn:
    if not job_description or not uploaded_file:
        st.sidebar.error("Please provide both a Job Description and a Resume.")
    else:
        with st.spinner("Extracting text from resume..."):
            st.session_state.resume_text = get_pdf_text(uploaded_file)
        
        with st.spinner("Analyzing match and detecting gaps..."):
            st.session_state.analysis_result = analyze_resume(st.session_state.resume_text, job_description)
            
        with st.spinner("Initializing Vector DB for RAG Q&A..."):
            st.session_state.vector_store = initialize_rag_pipeline(st.session_state.resume_text)
            st.session_state.rag_setup_done = True
            st.session_state.chat_history = []  # Reset chat on new analysis

if st.session_state.analysis_result:
    # Display the Analysis Dashboard
    st.header("Candidate Screening Dashboard")
    st.markdown(st.session_state.analysis_result)
    
    # RAG Chat Interface
    st.divider()
    st.header("Interrogate the Candidate's Resume")
    st.markdown("Ask evidence-based questions using our strict RAG pipeline.")
    
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Input for new question
    if prompt := st.chat_input("E.g., Does this candidate know React?"):
        # Add to history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            with st.spinner("Searching resume embeddings..."):
                response = answer_question(
                    prompt, 
                    st.session_state.vector_store,
                    st.session_state.chat_history
                )
                st.markdown(response)
        
        st.session_state.chat_history.append({"role": "assistant", "content": response})
