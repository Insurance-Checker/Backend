# ocr_utils.py
from typing import Tuple, Optional
import io

import fitz  # PyMuPDF
from PIL import Image, ImageOps
import pytesseract
import numpy as np
import cv2


def pdf_page_to_image(doc_bytes: bytes, page_number: int = 0, zoom: float = 2.0) -> Image.Image:
    """
    Convert a PDF page to a PIL image using PyMuPDF.
    zoom > 1 gives higher resolution for better OCR.
    """
    pdf = fitz.open(stream=doc_bytes, filetype="pdf")
    page = pdf.load_page(page_number)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img_data = pix.tobytes("png")
    img = Image.open(io.BytesIO(img_data))
    return img


def image_bytes_to_image(file_bytes: bytes) -> Image.Image:
    """Convert uploaded image bytes to a PIL Image."""
    return Image.open(io.BytesIO(file_bytes))


def ocr_image(img: Image.Image) -> Tuple[str, Optional[float]]:
    """
    Run Tesseract OCR on a PIL image with some preprocessing.
    Returns extracted text and average confidence.
    """
    # grayscale + slight contrast boost
    gray = ImageOps.grayscale(img)
    gray_np = np.array(gray)

    # Threshold to emphasize text (helps with boxes/tables)
    _, thresh = cv2.threshold(gray_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # PSM 6 = block of text, good general default for forms
    config = r"--oem 3 --psm 6"
    data = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT, config=config)

    text = " ".join(data["text"])
    confs = [c for c in data["conf"] if c != -1]
    avg_conf = sum(confs) / len(confs) if confs else None
    return text, avg_conf


def extract_text_from_file(file_bytes: bytes, file_type: str = "pdf") -> Tuple[str, Optional[float], Image.Image]:
    """
    Main entry: given uploaded file bytes and type, return:
      - OCR text
      - average OCR confidence
      - rendered first-page image (for logo/signature checks)
    """
    if file_type.lower() == "pdf":
        img = pdf_page_to_image(file_bytes)
    else:
        img = image_bytes_to_image(file_bytes)

    text, avg_conf = ocr_image(img)
    return text, avg_conf, img
