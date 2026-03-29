"""
JOELS Layer 4 — GPT Query Router
Exposes POST /api/v2/gpt/query to the frontend.
"""
from __future__ import annotations
import sys, os, time
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

# Make sure layer4 modules are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from layer4.rag.engine import build_rag_context
from layer4.prompt_engineering.department_prompts import get_system_prompt
from layer4.claude_api.client import query_claude

router = APIRouter(prefix="/api/v2/gpt", tags=["JOELS GPT"])

VALID_DEPARTMENTS = {
    "manager", "operations", "commercial",
    "ground_control", "network", "customer", "meteo"
}


class GPTQueryRequest(BaseModel):
    department: str                        # e.g. "dispatch", "fuel", "finance"
    question: str                          # the user's natural language question
    flight_params: Optional[dict] = None  # optional: pass a specific flight for deeper context


class GPTQueryResponse(BaseModel):
    department: str
    question: str
    answer: str
    model: str
    usage: dict
    processing_ms: float
    rag_tokens_approx: int


@router.post("/query", response_model=GPTQueryResponse)
def gpt_query(req: GPTQueryRequest):
    """
    Main JOELS GPT endpoint.
    - Validates department
    - Builds RAG context from live API data
    - Fetches department system prompt
    - Calls Claude and returns the answer
    """
    t0 = time.time()

    # Validate department
    dept = req.department.lower().strip()
    if dept not in VALID_DEPARTMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid department '{req.department}'. "
                   f"Valid options: {sorted(VALID_DEPARTMENTS)}"
        )

    # Validate question
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(question) > 2000:
        raise HTTPException(status_code=400, detail="Question too long. Max 2,000 characters.")

    try:
        # Step 1: Build RAG context from live JOELS data
        rag_context = build_rag_context(
            department=dept,
            query=question,
            flight_params=req.flight_params,
        )

        # Step 2: Get department system prompt
        system_prompt = get_system_prompt(dept)

        # Step 3: Query Claude
        result = query_claude(
            system_prompt=system_prompt,
            rag_context=rag_context,
            user_question=question,
        )

        processing_ms = round((time.time() - t0) * 1000, 2)
        rag_tokens_approx = len(rag_context) // 4  # rough estimate: 4 chars per token

        return GPTQueryResponse(
            department=dept,
            question=question,
            answer=result["answer"],
            model=result["model"],
            usage=result["usage"],
            processing_ms=processing_ms,
            rag_tokens_approx=rag_tokens_approx,
        )

    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@router.get("/departments")
def list_departments():
    """Returns the list of valid departments for the frontend dropdown."""
    return {
        "departments": sorted(VALID_DEPARTMENTS),
        "count": len(VALID_DEPARTMENTS),
    }


@router.get("/health")
def gpt_health():
    """Quick health check for the GPT layer."""
    api_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))
    return {
        "status": "ready" if api_key_set else "missing_api_key",
        "api_key_configured": api_key_set,
        "model": "claude-sonnet-4-6",
        "departments_available": len(VALID_DEPARTMENTS),
    }
