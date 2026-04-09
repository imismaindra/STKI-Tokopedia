import csv
import os

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


def _read_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def _read_csv(file_path, text_column="review_text", id_column="review_id"):
    documents = {}

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):
            text = (row.get(text_column) or "").strip()
            if not text:
                continue

            doc_id = (row.get(id_column) or f"review_{index}").strip()
            documents[doc_id] = text

    return documents


def load_review_records(
    file_path,
    text_column="review_text",
    id_column="review_id",
    product_column="product_name",
):
    records = []

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):
            review_text = (row.get(text_column) or "").strip()
            if not review_text:
                continue

            review_id = (row.get(id_column) or f"review_{index}").strip()
            product_name = (row.get(product_column) or "Produk Tanpa Nama").strip()

            records.append(
                {
                    "review_id": review_id,
                    "product_name": product_name,
                    "review_text": review_text,
                    "product_url": (row.get("product_url") or "").strip(),
                    "rating": (row.get("rating") or "").strip(),
                    "sentiment_label": (row.get("sentiment_label") or "").strip(),
                    "review_date": (row.get("review_date") or "").strip(),
                }
            )

    return records


def _read_pdf(file_path):
    if PdfReader is None:
        raise ImportError("Package 'pypdf' belum terpasang. Install dengan: pip install pypdf")

    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()

def load_documents(path):
    if os.path.isdir(path):
        csv_files = [
            filename
            for filename in os.listdir(path)
            if filename.lower().endswith(".csv")
        ]

        if not csv_files:
            return {}

        csv_files.sort()
        return _read_csv(os.path.join(path, csv_files[0]))

    if path.lower().endswith(".csv"):
        return _read_csv(path)

    if path.lower().endswith(".txt"):
        return {os.path.basename(path): _read_txt(path)}

    if path.lower().endswith(".pdf"):
        return {os.path.basename(path): _read_pdf(path)}

    return {}