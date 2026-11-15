"""Token counting and configurable inference pricing."""
from decimal import Decimal
from functools import lru_cache


@lru_cache
def token_encoding(model: str | None = None):
    import tiktoken

    try:
        return tiktoken.encoding_for_model(model) if model else tiktoken.get_encoding("cl100k_base")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str | None = None) -> int:
    """Count plain-text tokens, using cl100k_base for unknown models."""
    return len(token_encoding(model).encode(text, disallowed_special=()))


def cost_usd(in_tokens: int, out_tokens: int, input_rate, output_rate) -> Decimal:
    """Calculate USD using input and output rates per million tokens."""
    rates = tuple(Decimal(str(rate)) for rate in (input_rate, output_rate))
    if not all(rate.is_finite() and rate >= 0 for rate in rates):
        raise ValueError("Token prices must be finite and nonnegative")
    if min(in_tokens, out_tokens) < 0:
        raise ValueError("Token counts must be nonnegative")
    return (in_tokens * rates[0] + out_tokens * rates[1]) / 1_000_000
