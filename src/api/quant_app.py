"""``system3_quant`` app: health and PDIL evaluation only.

Separate from ``src.api.main`` so the quant container needs only the ``async-web`` extra (no redis/celery
ingestion router) and publishes no upload route or CORS policy.
"""

from fastapi import FastAPI

from .routers import pdil

app = FastAPI(title="system3_quant", description="PDIL evaluation for the live ComputeKernelPort profile.")
app.include_router(pdil.router, tags=["pdil"])


@app.get("/health")
def health_check():
    return {"status": "healthy"}
