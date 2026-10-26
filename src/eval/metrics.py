def score_qa(pred: str, gold: str) -> dict:
    return {"em": 0.0, "f1": 0.0}


def score_sum(pred: str, ref: str) -> dict:
    return {"rouge_l": 0.0, "bertscore": 0.0}