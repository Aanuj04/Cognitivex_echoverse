# utils/helpers.py
import math
import re
import os

def estimate_tokens(text: str) -> int:
    """
    Rough token estimator: 1 token ≈ 4 characters.
    """
    if text is None:
        return 0
    return max(1, math.ceil(len(text) / 4))

def chunk_text(text: str, max_tokens: int = 1200, overlap_tokens: int = 50) -> list:
    """
    Chunk text approximately by max_tokens (character approximation).
    Overlap keeps context between chunks. Splits preferably at newline or space.
    """
    if not text:
        return []
    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4
    chunks = []
    n = len(text)
    start = 0
    while start < n:
        end = start + max_chars
        if end >= n:
            chunk = text[start:n]
            chunks.append(chunk.strip())
            break
        split_pos = text.rfind('\n', start, end)
        if split_pos == -1:
            split_pos = text.rfind(' ', start, end)
        if split_pos <= start:
            split_pos = end
        chunk = text[start:split_pos]
        chunks.append(chunk.strip())
        start = split_pos - overlap_chars
        if start < 0:
            start = 0
    return chunks

def safe_filename(name: str, ext: str = "mp3") -> str:
    if not name:
        return f"echoverse_output.{ext}"
    fn = re.sub(r'[^A-Za-z0-9_\-\. ]+', '', name)[:120].strip().replace(' ', '_')
    if not fn.lower().endswith(f".{ext}"):
        fn = f"{fn}.{ext}"
    return fn

def ensure_env_vars(required_keys):
    """
    Returns list of missing env vars (empty list if all present).
    """
    missing = [k for k in required_keys if not os.getenv(k)]
    return missing
