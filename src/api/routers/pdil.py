import json
import os

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from src.api.pdil_service import evaluate_request

router = APIRouter()
MAX_BODY_BYTES = int(os.environ.get("ADAM_QUANT_MAX_BODY_BYTES") or 1 << 20)


@router.post("/v1/pdil/evaluate")
async def evaluate(request: Request) -> JSONResponse:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": f"body exceeds {MAX_BODY_BYTES} bytes"})
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return JSONResponse(status_code=400, content={"detail": "body must be JSON"})
    status, reply = await run_in_threadpool(evaluate_request, payload)
    return JSONResponse(status_code=status, content=reply)
