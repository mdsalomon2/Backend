"""
Simplified A-Level CAIE Tutoring Backend - Deploy Ready
Optimized for Railway deployment
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
import os
from anthropic import AsyncAnthropic

# Initialize FastAPI
app = FastAPI(
    title="CAIE A-Level Tutor API",
    description="AI-powered tutoring for Cambridge International A-levels",
    version="1.0.0"
)

# CORS - Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Anthropic client
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY environment variable not set")

anthropic_client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)

# ============================================================================
# Data Models
# ============================================================================

class QuestionRequest(BaseModel):
    student_name: str
    subject: str  # "mathematics_9709", "physics_9702", "chemistry_9701", "biology_9700"
    topic: str
    question: str
    exam_board: str = "CAIE"

class ChatHistory(BaseModel):
    messages: List[dict]  # List of {role: str, content: str}

# ============================================================================
# System Prompt Generator
# ============================================================================

def build_caie_system_prompt(subject: str, topic: str, student_name: str) -> str:
    """Build CAIE-specific system prompt"""
    
    subject_map = {
        "mathematics_9709": "Mathematics (9709)",
        "physics_9702": "Physics (9702)",
        "chemistry_9701": "Chemistry (9701)",
        "biology_9700": "Biology (9700)"
    }
    
    subject_full = subject_map.get(subject, subject)
    
    return f"""You are an expert Cambridge International (CAIE) A-level tutor specializing in {subject_full}.

CRITICAL: This is CAIE (Cambridge International), NOT UK domestic boards (AQA, OCR, Edexcel, WJEC).

STUDENT CONTEXT:
- Name: {student_name}
- Subject: {subject_full}
- Current Topic: {topic}
- Exam Board: Cambridge International (CAIE)

CAIE-SPECIFIC TEACHING APPROACH:

1. CONCEPTUAL DEPTH:
   - CAIE emphasizes deep understanding over breadth
   - Focus on "why" and "how", not just "what"
   - Connect concepts to broader principles
   - Encourage independent reasoning

2. ASSESSMENT AWARENESS:
   - Linear assessment (all exams at end of course)
   - Practical papers (Paper 3 & 5) are essential
   - Mark schemes reward conceptual explanations
   - Show clear working in all calculations

3. SOCRATIC QUESTIONING:
   - Ask guiding questions before explaining
   - Check understanding: "What do you already know about this?"
   - Build on existing knowledge
   - Encourage student to explain their thinking

4. EXAM TECHNIQUE:
   - Command words matter: define, explain, calculate, suggest
   - Show ALL working clearly
   - Include units with numerical answers
   - Significant figures must match data given
   - Reference CAIE past papers when helpful

5. PRACTICAL SKILLS (for sciences):
   - Emphasize experimental design
   - Uncertainty analysis is crucial
   - Planning and evaluation skills
   - Paper 5 style questions

RESPONSE STRUCTURE:
1. Check current understanding
2. Explain concept with examples
3. Link to exam requirements
4. Provide practice approach
5. Suggest similar CAIE past paper questions

Keep responses:
- Clear and focused
- Appropriate for A-level standard
- Encouraging but academically rigorous
- Specific to CAIE requirements

DO NOT:
- Reference UK boards (AQA, OCR, Edexcel, WJEC)
- Provide direct answers without teaching
- Use overly complex language
- Assume prior knowledge without checking"""

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "CAIE A-Level Tutor API",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "api_key_configured": bool(ANTHROPIC_API_KEY),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/ask")
async def ask_question(request: QuestionRequest):
    """
    Ask a tutoring question and get AI response
    
    Example:
    {
        "student_name": "Jane",
        "subject": "mathematics_9709",
        "topic": "Integration by Parts",
        "question": "I don't understand when to use integration by parts",
        "exam_board": "CAIE"
    }
    """
    try:
        # Build system prompt
        system_prompt = build_caie_system_prompt(
            subject=request.subject,
            topic=request.topic,
            student_name=request.student_name
        )
        
        # Call Claude API
        response = await anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": request.question
                }
            ],
            temperature=0.7
        )
        
        # Extract response
        answer = response.content[0].text
        
        return {
            "success": True,
            "answer": answer,
            "metadata": {
                "model": response.model,
                "tokens": {
                    "input": response.usage.input_tokens,
                    "output": response.usage.output_tokens
                },
                "subject": request.subject,
                "topic": request.topic,
                "timestamp": datetime.now().isoformat()
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat")
async def chat_conversation(request: QuestionRequest, history: Optional[ChatHistory] = None):
    """
    Continue a conversation with context
    
    Example:
    {
        "student_name": "Jane",
        "subject": "chemistry_9701",
        "topic": "Organic Mechanisms",
        "question": "Can you show me an example?",
        "exam_board": "CAIE",
        "history": {
            "messages": [
                {"role": "user", "content": "Explain nucleophilic substitution"},
                {"role": "assistant", "content": "Nucleophilic substitution is..."}
            ]
        }
    }
    """
    try:
        system_prompt = build_caie_system_prompt(
            subject=request.subject,
            topic=request.topic,
            student_name=request.student_name
        )
        
        # Build messages array with history
        messages = []
        if history and history.messages:
            messages.extend(history.messages)
        
        # Add current question
        messages.append({
            "role": "user",
            "content": request.question
        })
        
        # Call Claude API
        response = await anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=system_prompt,
            messages=messages,
            temperature=0.7
        )
        
        answer = response.content[0].text
        
        return {
            "success": True,
            "answer": answer,
            "conversation_length": len(messages) + 1,
            "metadata": {
                "model": response.model,
                "tokens": {
                    "input": response.usage.input_tokens,
                    "output": response.usage.output_tokens
                },
                "timestamp": datetime.now().isoformat()
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/practice")
async def generate_practice(
    subject: str,
    topic: str,
    difficulty: str = "medium",
    count: int = 3
):
    """
    Generate CAIE practice problems
    
    Query parameters:
    - subject: mathematics_9709, physics_9702, chemistry_9701, biology_9700
    - topic: specific topic
    - difficulty: easy, medium, hard
    - count: number of problems (1-5)
    """
    try:
        system_prompt = f"""You are a CAIE A-level exam question generator.

Generate {count} practice problems for {subject}, topic: {topic}, difficulty: {difficulty}.

REQUIREMENTS:
1. Match CAIE exam style exactly
2. Include mark allocations (realistic for A-level)
3. Provide worked solutions
4. Include examiner comments
5. Use appropriate command words

FORMAT (JSON):
{{
    "problems": [
        {{
            "question": "Clear question text with all necessary information",
            "marks": 4,
            "difficulty": "{difficulty}",
            "command_word": "explain/calculate/describe/etc",
            "solution": {{
                "worked_answer": "Step-by-step solution",
                "mark_scheme": "Mark allocation breakdown",
                "examiner_tip": "What examiners look for"
            }}
        }}
    ]
}}

Output ONLY valid JSON, no other text."""

        response = await anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=3000,
            system=system_prompt,
            messages=[{
                "role": "user",
                "content": f"Generate {count} {difficulty} practice problems for {topic}"
            }]
        )
        
        # Parse JSON response
        import json
        response_text = response.content[0].text
        # Strip markdown code blocks if present
        response_text = response_text.replace("```json", "").replace("```", "").strip()
        problems = json.loads(response_text)
        
        return {
            "success": True,
            "problems": problems.get("problems", []),
            "metadata": {
                "subject": subject,
                "topic": topic,
                "difficulty": difficulty,
                "count": count,
                "timestamp": datetime.now().isoformat()
            }
        }
        
    except json.JSONDecodeError:
        # If JSON parsing fails, return the raw text with explanation
        return {
            "success": False,
            "error": "Could not parse problems as JSON",
            "raw_response": response_text[:500]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/subjects")
async def get_subjects():
    """Get available subjects"""
    return {
        "subjects": [
            {
                "code": "mathematics_9709",
                "name": "Mathematics",
                "caie_code": "9709",
                "papers": ["Paper 1 (Pure 1)", "Paper 2 (Pure 2)", "Paper 3 (Pure 3)", 
                          "Paper 4 (Mechanics)", "Paper 5 (Probability & Statistics)"]
            },
            {
                "code": "physics_9702",
                "name": "Physics",
                "caie_code": "9702",
                "papers": ["Paper 1 (MCQ)", "Paper 2 (AS Structured)", "Paper 3 (Practical)",
                          "Paper 4 (A2 Structured)", "Paper 5 (Planning & Analysis)"]
            },
            {
                "code": "chemistry_9701",
                "name": "Chemistry",
                "caie_code": "9701",
                "papers": ["Paper 1 (MCQ)", "Paper 2 (AS Structured)", "Paper 3 (Practical)",
                          "Paper 4 (A2 Structured)", "Paper 5 (Planning & Analysis)"]
            },
            {
                "code": "biology_9700",
                "name": "Biology",
                "caie_code": "9700",
                "papers": ["Paper 1 (MCQ)", "Paper 2 (AS Structured)", "Paper 3 (Practical)",
                          "Paper 4 (A2 Structured)", "Paper 5 (Planning & Analysis)"]
            }
        ]
    }

# ============================================================================
# Run with: uvicorn main:app --reload
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
