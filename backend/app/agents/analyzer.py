from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os

class ResumeAnalyzer:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
            temperature=float(os.getenv("TEMPERATURE", "0.3"))
        )
    
    def analyze(self, resume_text: str, job_description: str) -> dict:
        """Analyze resume against job description"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert resume analyzer. Extract structured information from the resume.
Focus on: skills, experience, education, certifications, and projects.
Be objective and thorough."""),
            ("user", """Job Description:
{job_description}

Resume:
{resume_text}

Analyze this resume and extract:
1. Candidate name (if available)
2. Key skills mentioned
3. Years of experience
4. Relevant experience areas
5. Education background
6. Notable achievements or projects

Return as structured JSON.""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            job_description=job_description,
            resume_text=resume_text
        ))
        
        return {"analysis": response.content, "resume_text": resume_text}

