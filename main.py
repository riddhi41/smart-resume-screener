"""Resume screening with a transparent keyword fallback and optional classifier."""
from contextlib import asynccontextmanager
from pathlib import Path
import io
import logging
import os
import re

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from pypdf import PdfReader
from docx import Document

logger = logging.getLogger(__name__)
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 100_000
scorer = None
positive_label = os.getenv("MODEL_POSITIVE_LABEL", "")


@asynccontextmanager
async def lifespan(app):
    global scorer
    model_id = os.getenv("MODEL_ID", "")
    if model_id and positive_label:
        try:
            from transformers import pipeline
            scorer = await run_in_threadpool(
                pipeline, "text-classification", model=model_id
            )
            labels = scorer.model.config.id2label.values()
            if positive_label not in labels or len(labels) < 2:
                raise ValueError("MODEL_POSITIVE_LABEL must name a class in a multi-class classifier")
        except Exception:
            logger.exception("Model unavailable; using keyword scoring")
            scorer = None
    elif model_id:
        logger.warning("MODEL_POSITIVE_LABEL is required; using keyword scoring")
    yield
    scorer = None


app = FastAPI(lifespan=lifespan)
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse({"success": False, "error": exc.detail}, status_code=exc.status_code)


def extract_text(content: bytes, filename: str) -> str:
    try:
        if filename.endswith(".pdf"):
            return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages).strip()
        if filename.endswith(".docx"):
            document = Document(io.BytesIO(content))
            parts = [p.text for p in document.paragraphs]
            parts.extend(cell.text for table in document.tables for row in table.rows for cell in row.cells)
            return "\n".join(parts).strip()
        return content.decode("utf-8-sig").strip()
    except Exception as exc:
        raise HTTPException(400, "Could not read file. Upload a valid PDF, DOCX, or UTF-8 TXT file.") from exc


async def read_input(file: UploadFile | None, text: str | None, label: str) -> str:
    if file and file.filename:
        filename = file.filename.lower()
        if Path(filename).suffix not in {".pdf", ".docx", ".txt"}:
            raise HTTPException(400, "Unsupported file format. Please upload PDF, DOCX, or TXT.")
        content = await file.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(413, "Files must be 5 MB or smaller.")
        value = await run_in_threadpool(extract_text, content, filename)
    else:
        value = (text or "").strip()
    if not value:
        raise HTTPException(400, f"{label} is empty. Provide text or a file with selectable text; scanned PDFs require OCR.")
    if len(value) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"{label} must contain at most {MAX_TEXT_CHARS:,} characters.")
    return value


STOP_WORDS = set("a an and are as at be by for from in is it of on or that the this to with you your we our will have has".split())


def keywords(text: str) -> set[str]:
    # Keep technical tokens such as C++, C#, .NET, and Node.js intact.
    return {word.rstrip(".") for word in re.findall(r"(?:[^\W_]+(?:[.+#-][^\W_]+)*[+#]*|\.[^\W_]+)", text.casefold())} - STOP_WORDS


def calculate_fit_score(resume_text: str, job_description: str) -> dict:
    job_words = keywords(job_description)
    matched = sorted(job_words & keywords(resume_text))
    mode = "keyword"
    ratio = len(matched) / max(len(job_words), 1)
    explanation = f"Matched {len(matched)} of {len(job_words)} distinct job keywords. This is word overlap, not a semantic assessment."
    if scorer is not None:
        try:
            predictions = scorer(
                {"text": resume_text, "text_pair": job_description},
                truncation=True, max_length=512, top_k=None,
            )
            if predictions and isinstance(predictions[0], list):
                predictions = predictions[0]
            ratio = next(float(item["score"]) for item in predictions if item["label"] == positive_label)
            if not 0 <= ratio <= 1:
                raise ValueError("Invalid classifier probability")
            mode = "model"
            explanation = "Score uses the configured match-class probability. Long inputs may be truncated to the model token limit."
        except Exception:
            logger.exception("Model scoring failed; using keyword scoring")
            ratio = len(matched) / max(len(job_words), 1)
            explanation = "Model unavailable for this request. " + explanation
    fit_score = round(ratio * 10, 1)
    rating, color = (
        ("Excellent Match", "#10b981") if fit_score >= 8 else
        ("Good Match", "#3b82f6") if fit_score >= 6 else
        ("Fair Match", "#f59e0b") if fit_score >= 4 else
        ("Poor Match", "#ef4444")
    )
    return dict(fit_score=fit_score, rating=rating, color=color,
                scoring_mode=mode, explanation=explanation, matched_keywords=matched)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.post("/score_resume")
async def score_resume(
    resume_file: UploadFile | None = File(None),
    job_file: UploadFile | None = File(None),
    resume_text: str | None = Form(None),
    job_description: str | None = Form(None),
):
    resume = await read_input(resume_file, resume_text, "Resume")
    job = await read_input(job_file, job_description, "Job description")
    result = await run_in_threadpool(calculate_fit_score, resume, job)
    return {"success": True, "resume_text": resume[:500] + ("..." if len(resume) > 500 else ""),
            "job_description": job[:500] + ("..." if len(job) > 500 else ""), **result}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": scorer is not None,
            "scoring_mode": "model" if scorer is not None else "keyword"}
