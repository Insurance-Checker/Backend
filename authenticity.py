# authenticity.py
from typing import Dict, Any
import os

import cv2
import numpy as np
from PIL import Image


LOGO_BASE_DIR = "logos"  # root logos folder


def pil_to_cv2(img: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV BGR image."""
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _iter_logo_templates() -> Dict[str, list[str]]:
    """
    Map company_name -> list of logo template filepaths.
    Each subfolder inside LOGO_BASE_DIR is treated as a company.
    e.g. logos/new_india/*.png → company 'new india'
    """
    companies: Dict[str, list[str]] = {}
    if not os.path.isdir(LOGO_BASE_DIR):
        return companies

    for folder in os.listdir(LOGO_BASE_DIR):
        full_dir = os.path.join(LOGO_BASE_DIR, folder)
        if not os.path.isdir(full_dir):
            continue

        company_name = folder.replace("_", " ").lower()
        paths: list[str] = []
        for fname in os.listdir(full_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(full_dir, fname))
        if paths:
            companies[company_name] = paths

    return companies


def check_logo_match(img: Image.Image, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Use template matching over multiple logo variants per company.
    Returns the best matched company and score.
    """
    img_cv = pil_to_cv2(img)
    img_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    all_templates = _iter_logo_templates()
    best_company = None
    best_score = 0.0

    for company, template_paths in all_templates.items():
        for template_path in template_paths:
            template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            if template is None:
                continue

            # If template is too big, scale it down
            if template.shape[0] > img_gray.shape[0] * 0.6:
                scale = (img_gray.shape[0] * 0.6) / template.shape[0]
                template = cv2.resize(
                    template,
                    (int(template.shape[1] * scale), int(template.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            res = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)

            if max_val > best_score:
                best_score = max_val
                best_company = company

    is_logo_confident = best_score >= threshold

    return {
        "best_match_company": best_company,
        "logo_match_score": float(best_score),
        "logo_confident": is_logo_confident,
    }


def detect_signature_region(img: Image.Image) -> Dict[str, Any]:
    """
    Rough heuristic: detect presence of 'signature-like' region
    by scanning bottom portion for small, dense contours.
    Enough to demonstrate the idea.
    """
    img_cv = pil_to_cv2(img)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    h, _ = gray.shape

    # bottom 35% of page
    roi = gray[int(h * 0.65):, :]
    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    signature_like_contours = 0
    for c in contours:
        area = cv2.contourArea(c)
        if 200 < area < 5000:  # heuristic range
            signature_like_contours += 1

    signature_present = signature_like_contours > 0

    return {
        "signature_present": signature_present,
        "signature_contours": signature_like_contours,
    }


def compute_authenticity_score(
    logo_info: Dict[str, Any],
    sig_info: Dict[str, Any],
    ocr_conf: float | None,
) -> Dict[str, Any]:
    """
    Combine logo match, signature presence and OCR confidence into a simple score.
    This is a weighted sum of heuristic signals (no ML).
    """
    w_logo = 0.5
    w_sig = 0.3
    w_ocr = 0.2

    score = 0.0
    if logo_info.get("logo_confident"):
        score += w_logo
    if sig_info.get("signature_present"):
        score += w_sig
    if ocr_conf is not None and ocr_conf >= 60:  # tesseract conf 0-100
        score += w_ocr

    authenticity_label = (
        "Real / Likely Genuine" if score >= 0.6 else "Suspicious / Needs Manual Check"
    )

    return {
        "authenticity_score": round(score, 2),
        "authenticity_label": authenticity_label,
    }
