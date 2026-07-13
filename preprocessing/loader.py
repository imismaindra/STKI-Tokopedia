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
        fieldnames = reader.fieldnames or []

        # Determine the columns to use dynamically
        col_text = "teks_review" if "teks_review" in fieldnames else ("review_text" if "review_text" in fieldnames else (fieldnames[4] if len(fieldnames) > 4 else text_column))
        col_id_prod = "id_produk" if "id_produk" in fieldnames else ("product_id" if "product_id" in fieldnames else "")
        col_review_id = "review_id" if "review_id" in fieldnames else id_column

        for index, row in enumerate(reader, start=1):
            text = (row.get(col_text) or "").strip()
            if not text:
                continue

            if col_review_id and row.get(col_review_id):
                doc_id = row.get(col_review_id).strip()
            else:
                prod_id = row.get(col_id_prod) or "prod"
                doc_id = f"{prod_id}_{index}"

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
        fieldnames = reader.fieldnames or []

        # Determine the columns to use dynamically
        col_text = "teks_review" if "teks_review" in fieldnames else ("review_text" if "review_text" in fieldnames else (fieldnames[4] if len(fieldnames) > 4 else text_column))
        col_product = "nama_produk" if "nama_produk" in fieldnames else ("product_name" if "product_name" in fieldnames else (fieldnames[0] if len(fieldnames) > 0 else product_column))
        col_id_prod = "id_produk" if "id_produk" in fieldnames else ("product_id" if "product_id" in fieldnames else "")
        col_rating = "bintang" if "bintang" in fieldnames else ("rating" if "rating" in fieldnames else "")
        col_date = "tanggal" if "tanggal" in fieldnames else ("review_date" if "review_date" in fieldnames else "")
        col_variant = "varian_barang" if "varian_barang" in fieldnames else ("product_variant" if "product_variant" in fieldnames else "")
        col_user = "nama_user" if "nama_user" in fieldnames else ("reviewer_name" if "reviewer_name" in fieldnames else "")
        col_review_id = "review_id" if "review_id" in fieldnames else id_column

        for index, row in enumerate(reader, start=1):
            review_text = (row.get(col_text) or "").strip()
            if not review_text:
                continue

            # Determine unique review_id
            if col_review_id and row.get(col_review_id):
                review_id = row.get(col_review_id).strip()
            else:
                prod_id = row.get(col_id_prod) or "prod"
                review_id = f"{prod_id}_{index}"

            product_name = (row.get(col_product) or "Produk Tanpa Nama").strip()
            
            # Format Unix timestamp to human-readable YYYY-MM-DD
            raw_date = (row.get(col_date) or "").strip()
            review_date = raw_date
            if raw_date.isdigit():
                try:
                    import datetime
                    review_date = datetime.datetime.fromtimestamp(float(raw_date)).strftime("%Y-%m-%d")
                except Exception:
                    pass

            raw_rating = (row.get(col_rating) or "").strip()
            
            # Calculate sentiment dynamically if missing
            sentiment_label = (row.get("sentiment_label") or "").strip()
            if not sentiment_label and raw_rating.isdigit():
                rating_val = int(raw_rating)
                if rating_val >= 4:
                    sentiment_label = "positive"
                elif rating_val == 3:
                    sentiment_label = "neutral"
                else:
                    sentiment_label = "negative"
 
            records.append(
                {
                    "review_id": review_id,
                    "product_name": product_name,
                    "review_text": review_text,
                    "product_url": (row.get("product_url") or "").strip(),
                    "rating": raw_rating,
                    "sentiment_label": sentiment_label,
                    "review_date": review_date,
                    # New columns metadata for detailed display
                    "product_id": (row.get(col_id_prod) or "").strip(),
                    "product_variant": (row.get(col_variant) or "").strip(),
                    "reviewer_name": (row.get(col_user) or "").strip(),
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