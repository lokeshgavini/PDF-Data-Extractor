from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from constants import (
    ALLOWED_CONTENT_TYPES,
    DEFAULT_MODEL,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    OPENAI_API_KEY,
)
from utils import InvoiceData, extract_invoice_from_pdf

app = FastAPI(title="Invoice Extraction API", version="1.0.0")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract-invoice", response_model=InvoiceData)
def extract_invoice(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
) -> InvoiceData:
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your-api-key-here":
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured.")

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Only PDF files are supported.")

    raw_bytes = file.file.read(MAX_FILE_SIZE_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_FILE_SIZE_MB} MB limit.")

    try:
        return extract_invoice_from_pdf(
            file_bytes=raw_bytes,
            filename=file.filename or "invoice.pdf",
            model=model,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc