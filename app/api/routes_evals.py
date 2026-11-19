"""AI-generated route shell; implement authentication before enabling data access."""

from fastapi import APIRouter, HTTPException

from app.api.schemas import EvaluationRequest

router = APIRouter()


@router.post("/v1/evaluations/run", status_code=501)
async def run_evaluation(payload: EvaluationRequest) -> None:
    # TODO(learner): authentication, validation, lifecycle and application behavior.
    raise HTTPException(status_code=501, detail="Not implemented: learner milestone pending")


@router.get("/v1/evaluations/{run_id}", status_code=501)
async def get_evaluation(run_id: str) -> None:
    # TODO(learner): authentication, validation, lifecycle and application behavior.
    raise HTTPException(status_code=501, detail="Not implemented: learner milestone pending")
