# pricing.py
import re
from typing import Dict, Any, Optional

# Keywords near premium amount
PREMIUM_KEYWORDS = [
    "final premium",
    "final premium price",
    "total premium",
    "net premium",
    "gross premium",
    "premium payable",
    "premium",
]

# Keywords near sum insured / IDV
IDV_KEYWORDS = [
    "sum insured",
    "insured declared value",
    "idv",
]


def _extract_amount_from_line(line: str) -> Optional[int]:
    """
    Extract a rupee amount like:
      - ₹ 1,234
      - Rs.1634.
      - Rs 1634
      - 1,234
    from a single line of text.
    """
    # Normalise a bit so Rs.1634 and Rs . 1634 behave similar
    cleaned = line.replace(" ", "")

    # Match ₹ or Rs/Rs. followed by digits (with commas, optional decimal, optional trailing dot)
    m = re.search(r"(₹|rs\.?)\s*([\d,]+\.?\d*)", cleaned, flags=re.IGNORECASE)
    if not m:
        # Fallback: any number (with commas)
        m = re.search(r"([\d,]+\.?\d*)", cleaned)
        if not m:
            return None
        amt_str = m.group(1)
    else:
        amt_str = m.group(2)

    # Remove commas and trailing dot if any
    amt_str = amt_str.replace(",", "").rstrip(".")
    try:
        return int(float(amt_str))
    except ValueError:
        return None


def _find_amount_near_keywords(text: str, keywords: list[str]) -> Optional[int]:
    """
    Look for lines containing any of the keywords, then extract amount from
    that line or the next line (helps with small box/table layouts).
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        low = line.lower()
        if any(kw in low for kw in keywords):
            # same line
            amt = _extract_amount_from_line(line)
            if amt is not None:
                return amt
            # next line (common for table cells)
            if i + 1 < len(lines):
                amt = _extract_amount_from_line(lines[i + 1])
                if amt is not None:
                    return amt
    return None


def extract_premium_and_sum_insured(text: str) -> Dict[str, Optional[int]]:
    premium = _find_amount_near_keywords(text, PREMIUM_KEYWORDS)
    idv = _find_amount_near_keywords(text, IDV_KEYWORDS)
    return {"premium": premium, "sum_insured": idv}


def evaluate_pricing_rules(text: str) -> Dict[str, Any]:
    """
    Apply simple price-vs-facility rules based on your understanding of
    Indian 2W insurance:
      - Very low premium + high IDV -> suspicious
      - Premium band implies some minimum facilities
    """
    text_lower = text.lower()
    vals = extract_premium_and_sum_insured(text)
    premium = vals["premium"]
    idv = vals["sum_insured"]

    issues: list[str] = []
    notes: list[str] = []

    # Presence checks
    if premium is None:
        issues.append("Premium amount not clearly found in document.")
    else:
        notes.append(f"Detected premium ≈ ₹{premium}")

    if idv is None:
        issues.append("Sum insured / IDV not clearly found in document.")
    else:
        notes.append(f"Detected sum insured / IDV ≈ ₹{idv}")

    # Premium vs IDV sanity
    if premium is not None and idv is not None:
        ratio = idv / max(premium, 1)
        if ratio > 500:
            issues.append(
                "Suspicious pricing: very high IDV compared to premium (possible underpriced/fake policy)."
            )

    # Coverage keywords
    has_third_party = "third party" in text_lower or "third-party" in text_lower
    has_own_damage = "own damage" in text_lower
    has_comprehensive = "comprehensive" in text_lower or "package policy" in text_lower

    if premium is not None:
        if premium < 500:
            # ultra-low premium: expect at least TP mention
            if not has_third_party:
                issues.append(
                    "Very low premium but no explicit mention of third-party liability cover."
                )
            else:
                notes.append("Low premium with at least third-party cover mentioned.")
        elif 500 <= premium <= 1500:
            # typical band: expect TP or comprehensive wording
            if not (has_third_party or has_comprehensive):
                issues.append(
                    "Mid-range premium but document does not clearly mention third-party or comprehensive cover."
                )
        else:  # premium > 1500
            # higher premium: expect comprehensive/own-damage
            if not (has_comprehensive or has_own_damage):
                issues.append(
                    "High premium but no explicit mention of own-damage/comprehensive cover."
                )

    # Simple score with penalties
    base_score = 1.0
    penalty_per_issue = 0.15
    score = max(0.0, base_score - penalty_per_issue * len(issues))

    return {
        "premium": premium,
        "sum_insured": idv,
        "pricing_score": round(score, 2),
        "pricing_ok": score >= 0.7,
        "issues": issues,
        "notes": notes,
    }
