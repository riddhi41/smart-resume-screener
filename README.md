# Smart Resume Screener

A FastAPI web app that compares a resume with a job description. Paste text or upload PDF, DOCX, and UTF-8 TXT files. Results include a 0-10 score, previews, and an explanation of the scoring method.

## Setup

Use Python 3.11 or 3.12 (recommended, especially for optional PyTorch support).

```powershell
git clone https://github.com/riddhi41/smart-resume-screener.git
cd smart-resume-screener
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn main:app --reload
```

On macOS/Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.
Open http://127.0.0.1:8000. `GET /health` reports whether a model is loaded.
The old `requirments.txt` filename is retained as a compatibility alias.

## Scoring

The default **keyword overlap** mode works without Transformers, Torch, a model download, or credentials. It compares distinct case-insensitive words, ignores common stop words, normalizes punctuation, and preserves technical tokens such as C++, C#, .NET, and Node.js. The score is the fraction of job keywords found in the resume, multiplied by ten. It is a simple heuristic, not an assessment of a person's qualifications or a calibrated confidence estimate.

Optional AI scoring requires a compatible Hugging Face text-pair classification model and its documented positive match label:

```powershell
.venv\Scripts\python -m pip install -r requirements-model.txt
$env:MODEL_ID = "your-account/your-resume-classifier"
$env:MODEL_POSITIVE_LABEL = "MATCH"
.venv\Scripts\python -m uvicorn main:app --reload
```

Replace both settings with values from your trained model. Do not guess the meaning of labels such as `LABEL_0`. The original project referenced `riddhii29/results`; its availability and label meanings have not been verified. The app uses the configured positive class probability, rather than the confidence of whichever class wins. The model must support paired resume/job inputs and a 512-token limit. Long inputs are truncated by the tokenizer. Scores still require validation against labeled examples before being relied upon.

Missing dependencies, a failed model load, or inference errors fall back to keyword scoring. The result UI identifies the actual method used. Downloads occur only when a model is explicitly configured; a first model startup may take time.

## Uploads and limits

- PDF, DOCX (paragraphs and tables), and UTF-8 TXT are supported.
- Each file may be up to 5 MB; extracted or pasted text may be up to 100,000 characters per input.
- Scanned/image-only PDFs need OCR before upload; this app does not perform OCR.
- An uploaded file takes precedence over pasted text for the same input.
- Files and results are not intentionally persisted by the application.

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
```

Tests exercise HTTP routes, TXT/PDF/DOCX uploads, invalid and oversized inputs, punctuation, negative model classifications, model failures, and template resolution from a different working directory. Model tests use controlled responses and do not verify a downloaded model's accuracy.
