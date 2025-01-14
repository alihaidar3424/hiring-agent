from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
from dotenv import load_dotenv

from .agents.orchestrator import LangGraphOrchestrator
from .utils.parser import parse_resume
from .models.schemas import AnalysisResult

load_dotenv()

app = FastAPI(title="AI Hiring Agent")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = LangGraphOrchestrator()

@app.get("/")
def root():
    return {"message": "AI Hiring Agent API", "status": "running"}

@app.post("/analyze", response_model=AnalysisResult)
async def analyze_candidates(
    job_description: str = Form(...),
    resumes: List[UploadFile] = File(...)
):
    """Analyze candidates against job description"""
    
    results = []
    
    for resume_file in resumes:
        # Parse resume
        content = await resume_file.read()
        resume_text = parse_resume(resume_file.filename, content)
        
        # Process through agent pipeline
        candidate_result = orchestrator.process_candidate(resume_text, job_description)
        results.append(candidate_result)
    
    # Extract job title from description (simple heuristic)
    job_title = job_description.split('\n')[0][:50] if job_description else "Position"
    
    return AnalysisResult(
        job_title=job_title,
        total_candidates=len(results),
        results=results
    )
