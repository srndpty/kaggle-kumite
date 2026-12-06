"""1位 writeup の記号除去を、文字 n-gram の前段だけに適用する。"""


def normalize_essay(text: str) -> str:
    """小文字化し、英字以外を空白に潰し、連続する空白を1つにする。"""
    lowered = text.lower()
    cleaned = "".join(ch if ch.isalpha() or ch.isspace() else " " for ch in lowered)
    return " ".join(cleaned.split())
