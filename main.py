"""
Legal Document Analyzer - FastAPI Backend
POST /api/analyze  -> accepts .txt/.pdf/.docx
GET  /api/health   -> liveness probe
"""
import io, os, re
from typing import List, Dict, Any

import spacy
import networkx as nx
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

app = FastAPI(title="Legal Document Analyzer", version="1.0.0")

origins = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins,
                   allow_methods=["*"], allow_headers=["*"])

print("Loading models...")
nlp           = spacy.load("en_core_web_sm")
embedder      = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
sentiment_clf = pipeline("sentiment-analysis",
                         model="distilbert-base-uncased-finetuned-sst-2-english",
                         truncation=True, max_length=512)
print("All models ready.")


def extract_text(file_bytes: bytes, filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore")
    elif ext == "pdf":
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    elif ext == "docx":
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError(f"Unsupported type: {ext}")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> List[str]:
    doc = nlp(text)
    return [s.text.strip() for s in doc.sents if len(s.text.strip()) > 10]


def extract_entities(text: str) -> List[Dict[str, str]]:
    doc = nlp(text[:1_000_000])
    seen, result = set(), []
    for ent in doc.ents:
        k = (ent.text.strip(), ent.label_)
        if k not in seen:
            seen.add(k)
            result.append({"text": ent.text.strip(), "label": ent.label_})
    return result


def textrank_summarize(sentences: List[str], top_n: int = 6) -> str:
    if len(sentences) <= top_n:
        return " ".join(sentences)
    emb = embedder.encode(sentences, show_progress_bar=False)
    sim = cosine_similarity(emb)
    np.fill_diagonal(sim, 0)
    scores = nx.pagerank(nx.from_numpy_array(sim), max_iter=200)
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return " ".join(sentences[i] for i in sorted(ranked))


def analyze_sentiment(text: str) -> Dict[str, Any]:
    r = sentiment_clf(text[:512])[0]
    return {"label": r["label"], "score": round(r["score"], 4)}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in {"txt", "pdf", "docx"}:
        raise HTTPException(400, "Allowed: .txt .pdf .docx")
    raw = await file.read()
    try:
        text = clean_text(extract_text(raw, file.filename))
    except Exception as e:
        raise HTTPException(422, str(e))
    if len(text) < 50:
        raise HTTPException(422, "Document too short.")
    sentences = split_sentences(text)
    entities  = extract_entities(text)
    summary   = textrank_summarize(sentences)
    sentiment = analyze_sentiment(summary)
    counts    = {}
    for e in entities:
        counts[e["label"]] = counts.get(e["label"], 0) + 1
    return {
        "filename": file.filename,
        "word_count": len(text.split()),
        "sentence_count": len(sentences),
        "summary": summary,
        "sentiment": sentiment,
        "entities": entities,
        "entity_counts": counts,
    }
