# ingest.py
import os
import csv
import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

DATA_DIR = "data"
DB_DIR = "chroma_db"


def load_csv_as_docs(path, source_name):
    # --- auto-detect delimiter ---
    with open(path, "r", encoding="utf-8") as f:
        sample = f.read(2048)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
            delimiter = dialect.delimiter
        except Exception:
            delimiter = ","  # fallback
    print(f"[INFO] Reading {path} with delimiter='{delimiter}'")

    df = pd.read_csv(path, sep=delimiter, engine="python", on_bad_lines="skip")

    # --- prioritize relevant columns ---
    preferred_cols = ["Ticket Subject", "Ticket Description", "Ticket Type"]
    cols = [c for c in preferred_cols if c in df.columns]

    if not cols:
        # fallback: all text-like columns
        cols = [c for c in df.columns if df[c].dtype == object]

    print(f"[INFO] Using columns: {cols}")

    docs = []
    for i, row in df.iterrows():
        body = " \n".join(str(row[c]) for c in cols if pd.notna(row[c]))
        meta = {"source": source_name, "row": int(i)}
        if body.strip():
            docs.append({"text": body, "metadata": meta})
    return docs


def main():
    os.makedirs(DB_DIR, exist_ok=True)
    embedding = OllamaEmbeddings(model="nomic-embed-text")

    # Load tickets
    ticket_path = os.path.join(DATA_DIR, "tickets.csv")
    docs = []
    if os.path.exists(ticket_path):
        docs += load_csv_as_docs(ticket_path, "tickets.csv")

    # Load optional FAQ CSV
    faq_path = os.path.join(DATA_DIR, "faq.csv")
    if os.path.exists(faq_path):
        faq_df = pd.read_csv(faq_path)
        for i, r in faq_df.iterrows():
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if q or a:
                text = f"FAQ Question: {q}\nFAQ Answer: {a}"
                docs.append({"text": text, "metadata": {"source": "faq.csv", "row": int(i)}})

    if not docs:
        raise SystemExit("❌ No data found. Please add data/tickets.csv (and optional data/faq.csv).")

    # --- split into chunks ---
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    splits_texts, splits_meta = [], []
    for d in docs:
        for chunk in splitter.split_text(d["text"]):
            splits_texts.append(chunk)
            splits_meta.append(d["metadata"])

    # --- store in Chroma ---
    Chroma.from_texts(
        texts=splits_texts,
        embedding=embedding,
        persist_directory=DB_DIR,
        metadatas=splits_meta,
    )
    print(f"✅ Indexed {len(splits_texts)} chunks into {DB_DIR}")


if __name__ == "__main__":
    main()
