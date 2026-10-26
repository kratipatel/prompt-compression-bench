def call_llm(prompt: str) -> dict:
    return {"answer": "stub answer", "in_tokens": len(prompt.split()),
            "out_tokens": 2, "time_s": 0.0}