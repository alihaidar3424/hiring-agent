# AI Hiring Agent

An intelligent, agentic AI system that automates candidate evaluation by analyzing resumes against job descriptions. Built with LangGraph for multi-agent orchestration and powered by Groq's fast LLM inference.

## Overview

This project addresses a common challenge faced by small teams and solopreneurs: evaluating dozens or hundreds of job applications without the time or resources for thorough manual review. The system uses three specialized AI agents working together to provide consistent, unbiased candidate evaluation with transparent reasoning.

## Architecture & Technology Stack

### Agent Framework (LangGraph + LangChain)

This project uses **LangGraph** for agent orchestration combined with **LangChain** for structured LLM interactions.

**Why LangGraph?**
- Provides stateful multi-agent workflows with explicit state management
- Allows agents to pass data between each other through a shared state object
- Enables complex agent coordination patterns with graph-based orchestration
- Offers more control and flexibility compared to higher-level frameworks

**How LangChain Fits In:**
- `langchain-groq`: Integrates Groq's LLM API with LangChain's interface
- `langchain_core.prompts`: Provides structured prompt templates for consistent agent behavior
- Works seamlessly with LangGraph for building the agent workflow

### The Three-Agent System

The system implements a sequential workflow where each agent has a specific responsibility:

1. **Analyzer Agent** (`analyzer.py`)
   - Extracts structured information from resumes
   - Identifies skills, experience, education, and achievements
   - Returns analysis in a consistent format for downstream agents

2. **Scorer Agent** (`scorer.py`)
   - Evaluates candidates against job requirements
   - Assigns scores (0-100) based on weighted criteria:
     - Skills Match (40%)
     - Experience Relevance (30%)
     - Education Fit (15%)
     - Additional Factors (15%)
   - Detects keyword stuffing through semantic analysis
   - Provides transparent reasoning for scores

3. **Interviewer Agent** (`interviewer.py`)
   - Generates 5-7 targeted interview questions
   - Focuses on identified gaps and unclear areas
   - Validates claimed skills with depth-probing questions
   - Explores potential inconsistencies

### LangGraph Orchestration

The `orchestrator.py` file implements the LangGraph workflow:

```python
# State definition shared across all agents
class AgentState(TypedDict):
    resume_text: str
    job_description: str
    analysis: str
    scoring_result: dict
    interview_questions: list
    final_result: CandidateScore

# Workflow graph
workflow = StateGraph(AgentState)
workflow.add_node("analyze", self._analyze_node)
workflow.add_node("score", self._score_node)
workflow.add_node("interview", self._interview_node)
workflow.add_node("finalize", self._finalize_node)

# Sequential flow: analyze → score → interview → finalize
workflow.add_edge("analyze", "score")
workflow.add_edge("score", "interview")
workflow.add_edge("interview", "finalize")
```

This creates a directed graph where:
- Each node is an agent function
- State flows automatically between nodes
- Data from previous agents is available to subsequent ones
- The workflow is deterministic and traceable

## How It Works: Input to Output

### 1. User Input (Frontend)

The user provides two inputs through the web interface:
- **Job Description**: Text describing the role, requirements, and responsibilities
- **Resume Files**: One or more PDF or text files containing candidate resumes

### 2. API Request (FastAPI)

The frontend sends a POST request to `/analyze` with:
```
POST http://localhost:8000/analyze
Content-Type: multipart/form-data

job_description: <text>
resumes: <file1.pdf>, <file2.pdf>, ...
```

### 3. File Processing

The `parser.py` utility extracts text from uploaded files:
- PDF files: Uses PyPDF2 to extract text content
- Text files: Reads directly with UTF-8 encoding
- Returns clean text for agent processing

### 4. Agent Workflow Execution

For each resume, the LangGraph orchestrator runs the workflow:

**Step 1: Analyzer Agent**
```
Input: resume_text, job_description
Process: LLM extracts structured information
Output: Adds 'analysis' to state
```

**Step 2: Scorer Agent**
```
Input: analysis, job_description (from state)
Process: LLM evaluates fit and assigns score
Output: Adds 'scoring_result' to state
```

**Step 3: Interviewer Agent**
```
Input: scoring_result, job_description (from state)
Process: LLM generates targeted questions
Output: Adds 'interview_questions' to state
```

**Step 4: Finalize**
```
Input: All previous state data
Process: Combines into CandidateScore object
Output: Returns final_result
```

### 5. Response Generation

The API aggregates all candidate results and returns:
```json
{
  "job_title": "Senior Full-Stack Developer",
  "total_candidates": 3,
  "results": [
    {
      "candidate_name": "Sarah Chen",
      "score": 85,
      "reasoning": "Strong technical background...",
      "strengths": ["6+ years experience", "React/Node.js expertise"],
      "gaps": ["Limited GraphQL experience"],
      "inconsistencies": [],
      "interview_questions": [...]
    }
  ]
}
```

### 6. Frontend Display

The frontend receives the JSON and displays:
- Candidates ranked by score (highest first)
- Color-coded score badges (green/orange/red)
- Structured cards showing reasoning, strengths, gaps
- Warning sections for detected inconsistencies
- Recommended interview questions

## Environment Configuration

The `.env` file contains configuration for the LLM and API:

```env
# Groq API Key (get from https://console.groq.com/keys)
GROQ_API_KEY=

# Model selection (llama-3.3-70b-versatile is recommended)
MODEL_NAME=llama-3.3-70b-versatile

# Temperature for LLM responses (0.3 for consistent scoring)
TEMPERATURE=0.3
```

**Why these settings?**
- **Groq API**: Free, fast inference with excellent Llama models
- **llama-3.3-70b-versatile**: Latest Llama model with strong reasoning
- **Temperature 0.3**: Low temperature ensures consistent scoring across similar candidates

## Setup Instructions

### Prerequisites
- Python 3.10 or higher
- Groq API key (free at https://console.groq.com)

### Installation

1. **Clone the repository**
```bash
cd AI-Hiring-Agent
```

2. **Create environment file**
```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:
```
GROQ_API_KEY=your_actual_api_key_here
```

3. **Install dependencies**
```bash
cd backend
pip install -r requirements.txt
```

### Running the Application

1. **Start the backend server**
```bash
cd backend
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

2. **Open the frontend**

Simply open `frontend/index.html` in your web browser, or use a local server:
```bash
cd frontend
python -m http.server 8080
```

Then navigate to `http://localhost:8080`

## Project Structure

```
AI-Hiring-Agent/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application entry point
│   │   ├── agents/
│   │   │   ├── orchestrator.py  # LangGraph workflow coordination
│   │   │   ├── analyzer.py      # Resume analysis agent
│   │   │   ├── scorer.py        # Candidate scoring agent
│   │   │   └── interviewer.py   # Question generation agent
│   │   ├── utils/
│   │   │   └── parser.py        # PDF/text file parsing
│   │   └── models/
│   │       └── schemas.py       # Pydantic data models
│   └── requirements.txt         # Python dependencies
├── frontend/
│   └── index.html               # Single-page web interface
├── samples/
│   ├── job_description.txt      # Sample job posting
│   └── resumes/                 # Sample candidate resumes
├── .env.example                 # Environment template
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Testing the System

Sample data is provided in the `samples/` directory for quick testing:

**Job Description**: Senior Full-Stack Developer role with React/Node.js requirements

**Sample Resumes**:
1. `candidate1_strong.txt` - Strong match (expected score: 80-90)
2. `candidate2_medium.txt` - Medium match (expected score: 60-70)
3. `candidate3_weak.txt` - Weak match with keyword stuffing (expected score: 30-50)

The third resume intentionally contains keyword stuffing to demonstrate the system's ability to detect and penalize such tactics.

**To test quickly:**
1. Open the frontend in your browser
2. Copy the content from `samples/job_description.txt` and paste it into the Job Description field
3. Upload all three resume files from `samples/resumes/` folder
4. Click "Analyze Candidates" to see the AI agents in action
5. Download the PDF report to see the formatted evaluation

## Key Features

### Keyword Stuffing Detection

The scorer agent uses semantic analysis rather than simple keyword matching:
- Checks context around claimed skills
- Cross-references with experience descriptions
- Flags repetitive patterns without substance
- Doesn't reward keyword repetition

### Consistent Scoring

Achieved through:
- Clear, weighted scoring criteria (40/30/15/15 breakdown)
- Low temperature (0.3) for deterministic outputs
- Explicit instructions to treat similar candidates similarly
- Semantic understanding over keyword counting

### Transparent Reasoning

Every score includes:
- Clear explanation of the evaluation
- Specific strengths identified
- Gaps or missing qualifications
- Any detected inconsistencies or red flags

## Design Decisions

**No Database**: In-memory processing keeps the system simple and stateless.

**Synchronous Processing**: Sequential agent execution ensures consistent evaluation and makes the workflow easy to understand and debug.

**Groq over OpenAI**: Free API with fast inference and excellent open-source models (Llama 3.3 70B).

**LangGraph over CrewAI**: More control and flexibility for custom agent workflows, better suited for this specific use case.

**Simple Frontend**: Focus on functionality with a clean and professional interface.

## Dependencies Explained

```
fastapi              # Modern Python web framework
uvicorn[standard]    # ASGI server for FastAPI
python-multipart     # File upload support
pypdf2               # PDF text extraction
groq                 # Groq API client
langchain            # LLM framework core
langchain-groq       # Groq integration for LangChain
langgraph            # Agent orchestration framework
python-dotenv        # Environment variable management
pydantic             # Data validation and schemas
```

## Future Enhancements

Potential improvements include:
- Support for additional file formats (DOCX, etc.)
- Batch processing with progress tracking
- Export results to PDF or CSV
- Candidate comparison view
- Custom scoring weight configuration
- Multi-language support

---

**Built with LangGraph, LangChain, and Groq** | Powered by Llama 3.3 70B
