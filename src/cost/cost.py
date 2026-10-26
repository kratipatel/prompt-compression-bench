def count_tokens(text: str) -> int:
    return len(text.split())


def cost_usd(in_tokens: int, out_tokens: int) -> float:
    return 0.0