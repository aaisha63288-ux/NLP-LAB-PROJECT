# ⚖️ Legal Document Analyzer

NLP pipeline: Named Entity Recognition · Extractive Summarization (MPNet+TextRank) · Sentiment (DistilBERT)

## Project Structure
```
legal_doc_analyzer/
├── backend/
│   ├── main.py
│   └── requirements.txt
└── frontend/
    ├── package.json
    ├── public/index.html
    └── src/
        ├── App.js / App.css
        ├── index.js / index.css
        └── components/
            ├── Header.js/.css
            ├── UploadSection.js/.css
            ├── ResultsDashboard.js/.css
            ├── StatsBar.js/.css
            ├── SummaryCard.js
            ├── SentimentCard.js/.css
            ├── EntityTable.js/.css
            ├── EntityChart.js
            └── Card.css
```

## Backend Setup
```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

## Frontend Setup
```bash
cd frontend
npm install
npm start
```
App: http://localhost:3000

## Models Used
| Component | Model |
|---|---|
| NER | spaCy en_core_web_sm |
| Summarization | all-mpnet-base-v2 + TextRank |
| Sentiment | distilbert-base-uncased-finetuned-sst-2-english |

## Deploy
- Backend → DigitalOcean / Railway
- Frontend → Vercel (npm run build)
