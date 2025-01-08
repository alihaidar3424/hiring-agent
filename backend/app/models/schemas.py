from pydantic import BaseModel
from typing import List, Optional

class CandidateScore(BaseModel):
    candidate_name: str
    score: int  # 0-100
    reasoning: str
    strengths: List[str]
    gaps: List[str]
    inconsistencies: Optional[List[str]] = []
    interview_questions: List[str]

class AnalysisResult(BaseModel):
    job_title: str
    total_candidates: int
    results: List[CandidateScore]
