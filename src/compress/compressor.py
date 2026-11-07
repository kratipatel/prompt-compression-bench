import time
import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")
_model = None

DEFAULT_FORCE_TOKENS = ["\n", ".", "?", "!"]


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def ratio_to_rate(ratio: float) -> float:
    """Config ratio (1, 2, 3, 5) -> fraction of tokens kept."""
    return 1.0 / ratio


def _get_model():
    global _model
    if _model is None:
        from llmlingua import PromptCompressor
        _model = PromptCompressor(
            model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
            use_llmlingua2=True,
            device_map="cpu",  # change to "cuda" if you have a GPU
        )
    return _model


def compress(text: str, rate: float, force_tokens=None,
             reserve_digits: bool = False) -> dict:
    """rate = fraction of tokens kept (2x -> 0.5).

    reserve_digits=True keeps digits intact (use for logs).
    Always report achieved_ratio (orig/comp), not the target.
    """
    orig = count_tokens(text)
    if rate >= 1.0 or not text.strip():
        return {"text": text, "orig_tokens": orig, "comp_tokens": orig,
                "time_s": 0.0, "achieved_ratio": 1.0}

    model = _get_model()
    t0 = time.time()
    out = model.compress_prompt(
        [text],
        rate=rate,
        force_tokens=force_tokens or DEFAULT_FORCE_TOKENS,
        chunk_end_tokens=[".", "\n"],
        drop_consecutive=True,
        force_reserve_digit=reserve_digits,
    )
    secs = time.time() - t0
    comp_text = out["compressed_prompt"]
    comp = count_tokens(comp_text)
    return {"text": comp_text, "orig_tokens": orig, "comp_tokens": comp,
            "time_s": round(secs, 3), "achieved_ratio": round(orig / max(comp, 1), 2)}