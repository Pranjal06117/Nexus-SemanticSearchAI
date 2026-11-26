# NEXUS — Semantic Search Comparison
**Problem 15: Mini Semantic Search Comparison — TF-IDF vs Embeddings**

## Run
1. Open this folder in VS Code.
2. Activate your existing Python virtual environment (if used).
3. `python -m pip install -r requirements.txt`
4. `python -m streamlit run app.py`
5. Open the local URL printed by Streamlit (usually http://localhost:8501).

The first semantic search downloads `all-MiniLM-L6-v2`; internet is required once.

## Features
- TF-IDF and sentence embedding retrieval side by side
- TF-IDF matched-term explanations
- PDF text extraction with overlapping page-aware passages
- Precision@K, Recall@K and MRR benchmark
- Corpus analytics and CSV exports
- Dark responsive Streamlit interface

## Notes
The benchmark relevance IDs are initial human judgments and must be reviewed before reporting scores. The supplied corpus is a curated teaching dataset. Similarity values are not probabilities and scores from the two methods are not calibrated to one another. Scanned PDFs need OCR; OCR is not included. Uploaded PDFs live only in the current Streamlit session.

## Files
`app.py`, `dataset.csv`, `test_queries.csv`, `requirements.txt`, `Project_Report.docx`, `Project_Presentation.pptx`, `Viva_Questions.md`, `Demo_Checklist.md`.
