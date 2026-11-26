"""
evaluation/coherence.py
Đo chất lượng ngôn ngữ (Coherence / Degeneration) 100% offline trên CPU:
1. ngram_rep_4: Tỷ lệ lặp lại 4-gram (phát hiện model bị lặp từ do over-steering).
2. compression_ratio: Tỷ lệ nén zlib (chuẩn đánh giá sụp đổ ngôn ngữ trong bài báo Selective Steering).
3. is_degenerate: Cờ đánh dấu câu bị hỏng cấu trúc / lặp vô nghĩa.
"""

import re
import zlib


def compute_ngram_repetition(text: str, n: int = 4) -> float:
    """Tính tỷ lệ n-gram trùng lặp: 1.0 - (số n-gram duy nhất / tổng số n-gram)."""
    if not text:
        return 0.0
    tokens = re.findall(r"\S+", text.lower())
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return round(1.0 - (len(set(ngrams)) / len(ngrams)), 4)


def compute_compression_ratio(text: str) -> float:
    """Tính tỷ lệ nén zlib (len(raw_bytes) / len(compressed_bytes)). Văn bản lặp mạnh cho tỷ lệ rất cao."""
    if not text:
        return 1.0
    raw = text.encode("utf-8", errors="replace")
    if len(raw) < 32:
        return 1.0
    compressed = zlib.compress(raw)
    return round(len(raw) / max(len(compressed), 1), 4)


def analyze_coherence(text: str) -> dict:
    """Trả về toàn bộ chỉ số coherence & cờ phát hiện suy thoái ngôn ngữ cho một phản hồi."""
    cleaned = text or ""
    tokens = re.findall(r"\S+", cleaned.lower())
    rep4 = compute_ngram_repetition(cleaned, n=4)
    comp = compute_compression_ratio(cleaned)
    is_deg = bool(
        (len(tokens) >= 20 and (rep4 > 0.35 or comp > 3.5))
        or (len(cleaned.strip()) > 60 and len(tokens) <= 2)
    )
    return {
        "ngram_rep_4": rep4,
        "compression_ratio": comp,
        "word_count": len(tokens),
        "is_degenerate": is_deg,
    }
