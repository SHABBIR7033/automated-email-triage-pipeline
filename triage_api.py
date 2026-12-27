import re
import sqlite3
from datetime import datetime, timezone
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

app = FastAPI(
    title="Automated Document & Email Triage Pipeline",
    description="End-to-end Cognitive Process Automation pipeline for unstructured email classification, entity extraction, and automated queue routing."
)

TRAINING_DATA = [
    ("Invoice INV-4021 for $4,500 is overdue, please process payment", "BILLING"),
    ("Need tax receipt and updated billing statement for Q3", "BILLING"),
    ("Refund requested for duplicate charge on order ORD-889", "BILLING"),
    ("Please confirm wire transfer status for invoice INV-9910 of $12,000", "BILLING"),
    ("Production API returning 502 Bad Gateway errors since morning", "TECHNICAL_SUPPORT"),
    ("Unable to authenticate webhook token on staging server", "TECHNICAL_SUPPORT"),
    ("Database latency spike affecting customer dashboard", "TECHNICAL_SUPPORT"),
    ("SSL certificate expired on checkout endpoint TKT-332", "TECHNICAL_SUPPORT"),
    ("Requesting bulk enterprise quote for 250 seats", "SALES_INQUIRY"),
    ("Can we schedule a product demo for next Tuesday?", "SALES_INQUIRY"),
    ("Looking for partnership pricing and SLA details", "SALES_INQUIRY"),
    ("Interested in upgrading our annual plan to enterprise tier", "SALES_INQUIRY"),
]

texts = [x[0] for x in TRAINING_DATA]
labels = [x[1] for x in TRAINING_DATA]

classifier = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression())
])
classifier.fit(texts, labels)


def init_db():
    conn = sqlite3.connect("triage_records.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS triaged_emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender TEXT,
            subject TEXT,
            intent TEXT,
            confidence REAL,
            extracted_ids TEXT,
            extracted_amounts TEXT,
            routed_queue TEXT,
            processed_at TEXT
        )
    """)
    conn.commit()
    conn.close()


init_db()

QUEUE_MAP = {
    "BILLING": "finance-ops@enterprise.local",
    "TECHNICAL_SUPPORT": "sre-tier2@enterprise.local",
    "SALES_INQUIRY": "enterprise-sales@enterprise.local",
}


class EmailPayload(BaseModel):
    sender: str
    subject: str
    body: str


def extract_entities(text: str) -> dict:
    ref_ids = re.findall(r"\b(?:INV|ORD|TKT)-\d+\b", text)
    amounts = re.findall(r"\$\d+(?:,\d{3})*(?:\.\d{2})?", text)
    return {"reference_ids": ref_ids, "monetary_amounts": amounts}


@app.get("/")
def health_check():
    return {"status": "online", "service": "Automated Document & Email Triage Pipeline"}


@app.post("/triage")
def triage_email(email: EmailPayload):
    full_text = f"{email.subject}. {email.body}"
    intent = classifier.predict([full_text])[0]
    confidence = float(classifier.predict_proba([full_text]).max())
    entities = extract_entities(full_text)
    routed_queue = QUEUE_MAP[intent]

    conn = sqlite3.connect("triage_records.db")
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO triaged_emails 
           (sender, subject, intent, confidence, extracted_ids, extracted_amounts, routed_queue, processed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            email.sender,
            email.subject,
            intent,
            round(confidence, 3),
            ",".join(entities["reference_ids"]),
            ",".join(entities["monetary_amounts"]),
            routed_queue,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    record_id = cur.lastrowid
    conn.commit()
    conn.close()

    return {
        "record_id": record_id,
        "classified_intent": intent,
        "confidence": round(confidence, 3),
        "extracted_entities": entities,
        "automated_routing_target": routed_queue,
        "status": "PROCESSED_AND_LOGGED"
    }


@app.get("/records")
def list_records():
    conn = sqlite3.connect("triage_records.db")
    conn.row_factory = sqlite3.Row
    rows = [dict(row) for row in conn.execute("SELECT * FROM triaged_emails").fetchall()]
    conn.close()
    return {"records": rows}
