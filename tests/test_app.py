import io
import sys
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.setattr(main, "scorer", None)
    with TestClient(main.app) as client:
        yield client


def test_home_and_health(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Analyze Resume Fit" in response.text
    assert "Keyword" in response.text
    assert client.get("/health").json()["scoring_mode"] == "keyword"


@pytest.mark.parametrize("resume,job,expected", [
    ("Python, SQL.", "Python SQL", 10),
    ("cooking baking", "Python SQL", 0),
    ("Python", "Python SQL", 5),
    ("C++ C# .NET Node.js", "C++, C#, .NET, Node.js.", 10),
])
def test_text_scoring(client, resume, job, expected):
    response = client.post("/score_resume", data={"resume_text": resume, "job_description": job})
    assert response.status_code == 200
    result = response.json()
    assert result["fit_score"] == expected
    assert result["scoring_mode"] == "keyword"
    assert "not a semantic assessment" in result["explanation"]


@pytest.mark.parametrize("data", [{}, {"resume_text": "Python"},
    {"resume_text": "  ", "job_description": "Python"}])
def test_missing_text(client, data):
    response = client.post("/score_resume", data=data)
    assert response.status_code == 400
    assert response.json()["success"] is False


def make_pdf(text=None):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    if text:
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 250 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize("extension", ["txt", "docx", "pdf"])
def test_uploads(client, extension):
    content = b"Python SQL"
    if extension == "docx":
        document = Document()
        document.add_paragraph("Python")
        document.add_table(rows=1, cols=1).cell(0, 0).text = "SQL"
        output = io.BytesIO()
        document.save(output)
        content = output.getvalue()
    elif extension == "pdf":
        content = make_pdf("Python SQL")
    response = client.post("/score_resume", files={
        "resume_file": (f"resume.{extension}", content),
        "job_file": ("job.txt", b"Python SQL"),
    })
    assert response.status_code == 200, response.text
    assert response.json()["fit_score"] == 10


@pytest.mark.parametrize("filename,content", [
    ("resume.exe", b"Python"), ("resume.pdf", b"broken"),
    ("resume.docx", b"broken"), ("resume.txt", b"\xff"),
    ("resume.txt", b""), ("resume.pdf", make_pdf()),
])
def test_invalid_uploads(client, filename, content):
    response = client.post("/score_resume", files={"resume_file": (filename, content)},
                           data={"job_description": "Python"})
    assert response.status_code == 400
    assert response.json()["success"] is False


def test_size_limits(client):
    response = client.post("/score_resume", files={"resume_file": ("large.txt", b"x" * (main.MAX_FILE_BYTES + 1))},
                           data={"job_description": "Python"})
    assert response.status_code == 413
    response = client.post("/score_resume", data={"resume_text": "x" * (main.MAX_TEXT_CHARS + 1), "job_description": "Python"})
    assert response.status_code == 413


def test_negative_model_prediction(client, monkeypatch):
    model = Mock(return_value=[{"label": "NO_MATCH", "score": .99}, {"label": "MATCH", "score": .01}])
    monkeypatch.setattr(main, "scorer", model)
    monkeypatch.setattr(main, "positive_label", "MATCH")
    result = client.post("/score_resume", data={"resume_text": "cooking", "job_description": "Python"}).json()
    assert result["fit_score"] == .1
    assert result["scoring_mode"] == "model"
    assert model.call_args.args[0] == {"text": "cooking", "text_pair": "Python"}


def test_model_inference_failure(client, monkeypatch):
    monkeypatch.setattr(main, "scorer", Mock(side_effect=RuntimeError("unavailable")))
    result = client.post("/score_resume", data={"resume_text": "Python", "job_description": "Python"}).json()
    assert result["success"]
    assert result["scoring_mode"] == "keyword"
    assert "Model unavailable" in result["explanation"]


def test_template_path_independent_of_working_directory(client, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert client.get("/").status_code == 200


def test_model_load_failure(monkeypatch):
    import types
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(main, "positive_label", "MATCH")
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=Mock(side_effect=RuntimeError("offline"))))
    with TestClient(main.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.get("/").status_code == 200
