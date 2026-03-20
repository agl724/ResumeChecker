import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

def analyze_resume(resume_text: str, job_description: str) -> str:
    """Uses Gemini API to compare the resume and job description, returning a structured summary."""
    prompt = f"""
    You are an expert technical recruiter and Applicant Tracking System (ATS).
    Compare the following resume against the job description.
    
    Provide your output in exactly this Markdown format to be rendered on a dashboard:
    
    ### Match Score: [0-100]%
    
    ### 🌟 Key Strengths
    * [Strength 1]
    * [Strength 2]
    
    ### ⚠️ Missing Skills & Gaps
    * [Missing requirement 1]
    * [Weak area 2]
    
    ### 📋 Overall Fit Assessment
    [A brief paragraph summarizing whether they fit the role or not]
    
    ---
    **Job Description:**
    {job_description}
    
    **Resume Statement (Text Extract):**
    {resume_text}
    """
    
    try:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, groq_api_key=os.getenv("GROQ_API_KEY"))
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content
    except Exception as e:
        err_str = str(e)
        if "429" in err_str or "quota" in err_str.lower():
            return (
                "⚠️ **Groq API Quota Exhausted**\n\n"
                "You have exceeded your rate limit on Groq. Please wait a minute and try again."
            )
        return f"⚠️ An error occurred during analysis: {err_str}"
