from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
import json

class InterviewQuestionGenerator:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
            temperature=float(os.getenv("TEMPERATURE", "0.3"))
        )
    
    def generate_questions(self, scoring_result: dict, job_description: str) -> list:
        """Generate targeted interview questions based on gaps and strengths"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert interviewer. Generate 5-7 targeted interview questions.

Focus on:
1. Probing identified gaps or unclear areas
2. Validating claimed skills with depth
3. Understanding experience context
4. Exploring potential red flags or inconsistencies

Make questions specific, behavioral, and technical where appropriate."""),
            ("user", """Job Description:
{job_description}

Candidate Evaluation:
Score: {score}
Strengths: {strengths}
Gaps: {gaps}
Inconsistencies: {inconsistencies}

Generate 5-7 targeted interview questions as a JSON array of strings.""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            job_description=job_description,
            score=scoring_result.get("score", 0),
            strengths=", ".join(scoring_result.get("strengths", [])),
            gaps=", ".join(scoring_result.get("gaps", [])),
            inconsistencies=", ".join(scoring_result.get("inconsistencies", []))
        ))
        
        try:
            content = response.content.strip()
            # Try to extract JSON from markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            questions = json.loads(content)
            if isinstance(questions, list):
                return [str(q) for q in questions[:7]]
            else:
                return [str(questions)]
        except:
            # Fallback: extract questions from numbered list
            lines = [q.strip() for q in response.content.split('\n') if q.strip()]
            questions = []
            for line in lines:
                # Remove numbering like "1.", "Q1:", etc.
                cleaned = line.lstrip('0123456789.:-) ').strip('"\'')
                if len(cleaned) > 10:  # Filter out very short lines
                    questions.append(cleaned)
            return questions[:7] if questions else ["Could you describe your experience relevant to this role?"]
