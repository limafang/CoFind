import hashlib
import re
from difflib import SequenceMatcher


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)).strip()


def stable_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def similarity(left: str, right: str) -> float:
    a, b = set(normalize_text(left).split()), set(normalize_text(right).split())
    jaccard = len(a & b) / len(a | b) if a and b else 0.0
    return max(jaccard, SequenceMatcher(None, normalize_text(left), normalize_text(right)).ratio())
