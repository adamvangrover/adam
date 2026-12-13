from typing import Any

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from src.api.pdil_service import evaluate_request

router = APIRouter()


@router.post("/v1/pdil/evaluate")
def evaluate(payload: Any = Body(...)) -> JSONResponse:
    status, body = evaluate_request(payload)
    return JSONResponse(status_code=status, content=body)
