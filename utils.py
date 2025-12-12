# utils.py
def detect_file_type(file_name: str) -> str:
    """
    Very basic file-type detection from extension.
    """
    file_name_lower = file_name.lower()
    if file_name_lower.endswith(".pdf"):
        return "pdf"
    elif any(file_name_lower.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]):
        return "image"
    return "unknown"


def format_rupees(amount: int | None) -> str:
    if amount is None:
        return "Not detected"
    return f"₹{amount:,}"
