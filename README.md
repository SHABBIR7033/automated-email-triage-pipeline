# Automated Document & Email Triage Pipeline

An end-to-end **Cognitive Process Automation (CPA)** service built with **Python**, **Scikit-learn**, and **FastAPI** that converts unstructured incoming emails and documents into structured JSON payloads and routes them automatically.

## Key Features
- **NLP Intent Classification:** Multi-class TF-IDF + Logistic Regression pipeline categorizing incoming communications into `BILLING`, `TECHNICAL_SUPPORT`, or `SALES_INQUIRY`.
- **Entity Extraction:** Automatically extracts structured invoice/order/ticket IDs (`INV-xxxx`, `ORD-xxxx`, `TKT-xxxx`) and monetary amounts.
- **Automated Queue Routing & Persistence:** Maps classified intents to target department queues and logs structured audit records in SQLite/MySQL.

## Quick Start
```bash
pip install -r requirements.txt
uvicorn triage_api:app --reload
```
Open `http://127.0.0.1:8000/docs` in your browser to test the endpoints interactively.

## Sample Request (`POST /triage`)
```json
{
  "sender": "client@acme.com",
  "subject": "Overdue Invoice INV-4021",
  "body": "Hi team, please check payment status for INV-4021 totaling $4,500."
}
```
