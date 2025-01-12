from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
import json

class CandidateScorer:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
            temperature=float(os.getenv("TEMPERATURE", "0.3"))
        )
    
    def score(self, analysis: str, job_description: str, resume_text: str) -> dict:
        """Score candidate based on job-resume alignment"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert hiring evaluator. Score candidates objectively based on job fit.

Scoring criteria (0-100):
- Skills Match (40%): Required vs actual skills, semantic understanding not just keywords
- Experience Relevance (30%): Years + domain alignment
- Education Fit (15%): Degree requirements
- Additional Factors (15%): Certifications, projects, achievements

IMPORTANT: Detect keyword stuffing by checking context. Don't reward repetitive mentions without substance.
Be consistent - similar candidates should get similar scores."""),
            ("user", """Job Description:
{job_description}

Resume Analysis:
{analysis}

Provide a JSON response with:
{{
  "candidate_name": "Name or 'Unknown'",
  "score": <0-100>,
  "reasoning": "Clear explanation of score",
  "strengths": ["strength1", "strength2", ...],
  "gaps": ["gap1", "gap2", ...],
  "inconsistencies": ["any suspicious patterns or keyword stuffing detected"]
}}""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            job_description=job_description,
            analysis=analysis
        ))
        
        try:
            content = response.content.strip()
            # Try to extract JSON from markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
            
            # Ensure all required fields exist
            return {
                "candidate_name": result.get("candidate_name", "Unknown"),
                "score": int(result.get("score", 50)),
                "reasoning": result.get("reasoning", "No reasoning provided"),
                "strengths": result.get("strengths", []),
                "gaps": result.get("gaps", []),
                "inconsistencies": result.get("inconsistencies", [])
            }
        except Exception as e:
            return {
                "candidate_name": "Unknown",
                "score": 50,
                "reasoning": f"Error parsing response: {str(e)}. Raw content: {response.content[:200]}",
                "strengths": [],
                "gaps": [],
                "inconsistencies": []
            }
