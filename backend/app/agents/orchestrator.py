from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from .analyzer import ResumeAnalyzer
from .scorer import CandidateScorer
from .interviewer import InterviewQuestionGenerator
from ..models.schemas import CandidateScore

class AgentState(TypedDict):
    """State shared between agents in the workflow"""
    resume_text: str
    job_description: str
    analysis: str
    scoring_result: dict
    interview_questions: list
    final_result: CandidateScore

class LangGraphOrchestrator:
    """LangGraph-based agent orchestration with state management"""
    
    def __init__(self):
        self.analyzer = ResumeAnalyzer()
        self.scorer = CandidateScorer()
        self.interviewer = InterviewQuestionGenerator()
        self.workflow = self._build_workflow()
    
    def _analyze_node(self, state: AgentState) -> AgentState:
        """Analyzer agent node"""
        result = self.analyzer.analyze(state["resume_text"], state["job_description"])
        state["analysis"] = result["analysis"]
        return state
    
    def _score_node(self, state: AgentState) -> AgentState:
        """Scorer agent node"""
        result = self.scorer.score(
            state["analysis"],
            state["job_description"],
            state["resume_text"]
        )
        state["scoring_result"] = result
        return state
    
    def _interview_node(self, state: AgentState) -> AgentState:
        """Interview question generator node"""
        questions = self.interviewer.generate_questions(
            state["scoring_result"],
            state["job_description"]
        )
        state["interview_questions"] = questions
        return state
    
    def _finalize_node(self, state: AgentState) -> AgentState:
        """Combine results into final output"""
        state["final_result"] = CandidateScore(
            candidate_name=state["scoring_result"].get("candidate_name", "Unknown"),
            score=state["scoring_result"].get("score", 0),
            reasoning=state["scoring_result"].get("reasoning", ""),
            strengths=state["scoring_result"].get("strengths", []),
            gaps=state["scoring_result"].get("gaps", []),
            inconsistencies=state["scoring_result"].get("inconsistencies", []),
            interview_questions=state["interview_questions"][:7]
        )
        return state
    
    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow with agent nodes"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("score", self._score_node)
        workflow.add_node("interview", self._interview_node)
        workflow.add_node("finalize", self._finalize_node)
        
        # Define edges (sequential flow)
        workflow.set_entry_point("analyze")
        workflow.add_edge("analyze", "score")
        workflow.add_edge("score", "interview")
        workflow.add_edge("interview", "finalize")
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    def process_candidate(self, resume_text: str, job_description: str) -> CandidateScore:
        """Execute the LangGraph workflow for one candidate"""
        initial_state = {
            "resume_text": resume_text,
            "job_description": job_description,
            "analysis": "",
            "scoring_result": {},
            "interview_questions": [],
            "final_result": None
        }
        
        final_state = self.workflow.invoke(initial_state)
        return final_state["final_result"]
