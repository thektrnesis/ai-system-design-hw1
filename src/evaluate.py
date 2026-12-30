from statistics import mean

import numpy as np

from corpus import TYPES
from search import K, search


METHODS = ("baseline", "structure")


def metrics(ranking, expected):
    rank = next((i for i, sid in enumerate(ranking[:K], 1) if sid in expected), None)
    return {
        "rank": rank,
        "Hit@5": int(rank is not None and rank <= 5),
        "RR@10": 1 / rank if rank else 0.0,
    }


def evaluate(sections, questions, chunks, passages, queries):
    similarities = np.einsum("qd,pd->qp", queries, passages, dtype=np.float64)
    results = []
    for q, scores in zip(questions, similarities, strict=True):
        for method in METHODS:
            top = search(sections, chunks, scores, method)
            ranking = [row["section_id"] for row in top]
            if len(set(ranking)) != K:
                raise ValueError(f"{q['id']}: нужны {K} разных разделов")
            results.append({
                "id": q["id"], "type": q["type"], "method": method,
                "question": q["question"], "gold": q["expected_section_ids"],
                **metrics(ranking, q["expected_section_ids"]), "top10": top,
            })
    return results


def summarize(results):
    for group in (*TYPES, "all"):
        for method in METHODS:
            rows = [r for r in results if r["method"] == method
                    and (group == "all" or r["type"] == group)]
            yield {
                "type": group, "method": method, "n": len(rows),
                "Hit@5": mean(r["Hit@5"] for r in rows),
                "MRR@10": mean(r["RR@10"] for r in rows),
            }
