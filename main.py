"""
File Data Extractor API  v5.0  —  No API key required
Uses only free local libraries:
  - Images      : Pillow + pytesseract (OCR)
  - PDF digital : pdfplumber
  - PDF scanned : PyMuPDF + pytesseract
  - Excel/CSV   : pandas + openpyxl / xlrd / odfpy
"""

import os, json, re, tempfile, traceback
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI(
    title="File Data Extractor API",
    description="Upload PDF / Image / Excel → get structured JSON. No API key needed.",
    version="5.0.0",
)

# ─────────────────────────────────────────────────────────────
# Utility: parse raw text → structured dict
# ─────────────────────────────────────────────────────────────

def parse_key_value(text: str) -> dict:
    """
    Try to detect and parse structured content from raw OCR / extracted text.
    Returns a dict with as much structure as possible.
    """
    result = {}
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    # ── 1. Key : Value pairs ──────────────────────────────────
    kv_pattern = re.compile(r'^([A-Za-z0-9 _/\-\.#]+?)\s*[:\-]\s*(.+)$')
    kv_pairs = {}
    leftover = []
    for line in lines:
        m = kv_pattern.match(line)
        if m:
            key = m.group(1).strip().lower().replace(" ", "_")
            val = m.group(2).strip()
            # Try to cast to number
            try:
                val = int(val)
            except ValueError:
                try:
                    val = float(val)
                except ValueError:
                    pass
            kv_pairs[key] = val
        else:
            leftover.append(line)

    if kv_pairs:
        result["fields"] = kv_pairs

    # ── 2. Table detection (lines with consistent | or multiple spaces) ──
    table_lines = [l for l in lines if l.count("|") >= 2 or re.search(r'\s{3,}', l)]
    if len(table_lines) >= 2:
        rows = []
        for tl in table_lines:
            if "|" in tl:
                cells = [c.strip() for c in tl.split("|") if c.strip()]
            else:
                cells = re.split(r'\s{2,}', tl.strip())
            if cells:
                rows.append(cells)

        if rows:
            # Use first row as header if it looks like one
            header = rows[0]
            data_rows = rows[1:]
            if data_rows:
                table_data = []
                for row in data_rows:
                    if len(row) == len(header):
                        table_data.append(dict(zip(header, row)))
                    else:
                        table_data.append({"row": row})
                result["table"] = table_data
                result["table_headers"] = header
            else:
                result["table"] = [{"row": r} for r in rows]

    # ── 3. Remaining lines as paragraphs / list ───────────────
    remaining = [l for l in leftover if l not in table_lines]
    if remaining:
        result["text_lines"] = remaining
        result["full_text"] = "\n".join(remaining)

    # If nothing structured found, just return plain lines
    if not result:
        result["text_lines"] = lines
        result["full_text"] = "\n".join(lines)

    return result


# ─────────────────────────────────────────────────────────────
# Image Extractor
# ─────────────────────────────────────────────────────────────

EXT_MIME = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".jfif": "JPEG",
    ".png": "PNG",  ".gif": "GIF",  ".webp": "WEBP",
    ".bmp": "BMP",  ".tiff": "PNG", ".tif": "PNG",
    ".ico": "PNG",  ".ppm": "PNG",  ".pgm": "PNG",
    ".eps": "PNG",  ".pcx": "PNG",
}
IMAGE_EXT = set(EXT_MIME.keys())


async def extract_image(path: str, ext: str) -> dict:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="Install: pip install pytesseract Pillow  "
                   "and Tesseract OCR engine (sudo apt install tesseract-ocr  or  brew install tesseract)"
        )

    img = Image.open(path)

    # Convert non-RGB modes for better OCR accuracy
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # ── Raw OCR text ──────────────────────────────────────────
    raw_text = pytesseract.image_to_string(img).strip()

    # ── Word-level data with confidence + bounding boxes ─────
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if word and int(data["conf"][i]) > 0:
            words.append({
                "word":       word,
                "confidence": int(data["conf"][i]),
                "position": {
                    "left":   data["left"][i],
                    "top":    data["top"][i],
                    "width":  data["width"][i],
                    "height": data["height"][i],
                }
            })

    # ── Structure the extracted text ──────────────────────────
    structured = parse_key_value(raw_text)

    return {
        "type":         "image",
        "format":       ext.lstrip(".").upper(),
        "image_size":   {"width": img.width, "height": img.height},
        "extracted_data": structured,
        "words":        words,
        "raw_text":     raw_text,
    }


# ─────────────────────────────────────────────────────────────
# PDF Extractor
# ─────────────────────────────────────────────────────────────

def ocr_image_bytes(png_bytes: bytes) -> str:
    """Run Tesseract OCR on raw PNG bytes."""
    import pytesseract
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return pytesseract.image_to_string(img)


def extract_pdf_text_pdfplumber(path: str) -> list[dict]:
    """Extract text + tables from a digital PDF using pdfplumber."""
    import pdfplumber
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = []
            for table in page.extract_tables():
                if table and len(table) > 1:
                    headers = [str(h).strip() if h else f"col_{j}"
                               for j, h in enumerate(table[0])]
                    rows = []
                    for row in table[1:]:
                        rows.append({headers[k]: (cell or "").strip()
                                     for k, cell in enumerate(row)})
                    tables.append(rows)
            pages.append({"page": i, "text": text.strip(), "tables": tables})
    return pages


def extract_pdf_scanned_pymupdf(path: str) -> list[dict]:
    """Rasterise each page with PyMuPDF then OCR with Tesseract."""
    import fitz  # PyMuPDF
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom = ~144 DPI
        png_bytes = pix.tobytes("png")
        text = ocr_image_bytes(png_bytes).strip()
        pages.append({"page": i, "text": text, "tables": []})
    return pages


async def extract_pdf(path: str) -> dict:
    pages = []
    method = "unknown"

    # ── Step 1: Try pdfplumber (digital PDFs) ─────────────────
    try:
        import pdfplumber
        pages = extract_pdf_text_pdfplumber(path)
        method = "pdfplumber"
        # Check if we actually got text
        total_text = " ".join(p["text"] for p in pages).strip()
        if not total_text:
            raise ValueError("No text found — probably scanned PDF")
    except Exception:
        pages = []

    # ── Step 2: PyMuPDF + OCR (scanned PDFs) ──────────────────
    if not pages:
        try:
            import fitz
            import pytesseract
            pages = extract_pdf_scanned_pymupdf(path)
            method = "pymupdf+ocr"
        except ImportError as e:
            raise HTTPException(
                status_code=500,
                detail=f"Missing library: {e}. "
                       "For scanned PDFs install: pip install pymupdf pytesseract  "
                       "and: sudo apt install tesseract-ocr"
            )

    # ── Step 3: Structure each page's text ────────────────────
    for page in pages:
        page["structured_data"] = parse_key_value(page["text"])

    # ── Combine all text for a document-level summary ─────────
    all_text = "\n".join(p["text"] for p in pages)

    return {
        "type":            "pdf",
        "extraction_method": method,
        "total_pages":     len(pages),
        "pages":           pages,
        "all_text":        all_text,
    }


# ─────────────────────────────────────────────────────────────
# Excel / CSV Extractor
# ─────────────────────────────────────────────────────────────

EXCEL_EXT = {".xlsx", ".xlsm", ".xls", ".ods", ".csv", ".tsv"}


def df_to_records(df: pd.DataFrame) -> list:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.where(df.notna(), other=None)
    return json.loads(df.to_json(orient="records", date_format="iso", force_ascii=False))


def get_summary(records: list) -> dict:
    if not records:
        return {}
    columns = list(records[0].keys())
    summary = {"total_rows": len(records), "total_columns": len(columns), "columns": columns}
    return summary


async def extract_excel(path: str, ext: str) -> dict:
    sheets: dict[str, list] = {}

    try:
        if ext in (".xlsx", ".xlsm"):
            xf = pd.ExcelFile(path, engine="openpyxl")
        elif ext == ".xls":
            xf = pd.ExcelFile(path, engine="xlrd")
        elif ext == ".ods":
            xf = pd.ExcelFile(path, engine="odf")
        elif ext == ".csv":
            for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                try:
                    df = pd.read_csv(path, encoding=enc)
                    sheets["Sheet1"] = df_to_records(df)
                    break
                except UnicodeDecodeError:
                    continue
            return {
                "type":   "excel",
                "format": "CSV",
                "data":   {"sheets": sheets, "summary": {"Sheet1": get_summary(sheets.get("Sheet1", []))}}
            }
        elif ext == ".tsv":
            df = pd.read_csv(path, sep="\t")
            sheets["Sheet1"] = df_to_records(df)
            return {
                "type":   "excel",
                "format": "TSV",
                "data":   {"sheets": sheets, "summary": {"Sheet1": get_summary(sheets.get("Sheet1", []))}}
            }
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {ext}")

        for name in xf.sheet_names:
            sheets[name] = df_to_records(xf.parse(name))

    except ImportError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Missing library: {e}. Run: pip install pandas openpyxl xlrd odfpy"
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to read file: {e}")

    summary = {name: get_summary(rows) for name, rows in sheets.items()}

    return {
        "type":   "excel",
        "format": ext.lstrip(".").upper(),
        "data":   {"sheets": sheets, "summary": summary},
    }


# ─────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────

ALLOWED_EXT = {".pdf"} | IMAGE_EXT | EXCEL_EXT


@app.post("/extract", summary="Extract structured JSON from PDF / Image / Excel")
async def extract_file(file: UploadFile = File(...)):
    """
    Upload any file and get structured JSON back — no API key needed.

    - **PDF** — digital (pdfplumber) or scanned (PyMuPDF + OCR)
    - **Images** — JPG, PNG, WebP, BMP, TIFF, GIF, ICO … (OCR via Tesseract)
    - **Excel** — .xlsx .xls .xlsm .ods .csv .tsv
    """
    filename = (file.filename or "upload").strip()
    ext = Path(filename).suffix.lower()

    if not ext:
        raise HTTPException(status_code=400, detail="File has no extension.")
    if ext not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported type '{ext}'. Supported: "
                   f"PDF, images {sorted(IMAGE_EXT)}, spreadsheets {sorted(EXCEL_EXT)}"
        )

    content_bytes = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content_bytes)
        tmp_path = tmp.name

    try:
        if ext == ".pdf":
            result = await extract_pdf(tmp_path)
        elif ext in IMAGE_EXT:
            result = await extract_image(tmp_path, ext)
        else:
            result = await extract_excel(tmp_path, ext)

        result["filename"]        = filename
        result["file_size_bytes"] = len(content_bytes)
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail=traceback.format_exc())
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


@app.get("/", summary="Health check")
def root():
    return {
        "status":  "ok",
        "version": "5.0.0",
        "api_key": "not required",
        "supported_formats": {
            "pdf":    ["digital (pdfplumber)", "scanned (PyMuPDF + OCR)"],
            "images": sorted(IMAGE_EXT),
            "excel":  sorted(EXCEL_EXT),
        },
    }
