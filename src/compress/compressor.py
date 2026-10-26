def compress(text: str, rate: float) -> dict:
    """rate = fraction of tokens kept (2x -> 0.5)."""
    words = text.split()
    kept = " ".join(words[: max(1, int(len(words) * rate))])
    return {"text": kept, "orig_tokens": len(words),
            "comp_tokens": len(kept.split()), "time_s": 0.0}