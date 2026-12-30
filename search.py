from collections import defaultdict


TOP_SECTIONS = 12
SECOND_WEIGHT = 0.2
K = 10


def sort_scores(scores):
    return sorted(scores, key=lambda sid: (
        -scores[sid]["score"], -scores[sid]["tokens"], scores[sid]["chunk_id"], sid
    ))


def group_by_section(chunks, similarities):
    scores = {}
    for chunk in chunks:
        idx = chunk["chunk_id"]
        score = float(similarities[idx])
        for sid, length in chunk["overlap_by_section"].items():
            if sid not in scores or (score, length) > (scores[sid]["score"], scores[sid]["tokens"]):
                scores[sid] = {"score": score, "tokens": length, "chunk_id": idx}
    return scores


def promote_parents(sections, direct):
    children = defaultdict(list)
    for section in sections.values():
        if section.parent:
            children[section.parent].append(section.id)

    # Берём исходные оценки, чтобы не передать одну прибавку вверх дважды.
    top = sort_scores(direct)[:TOP_SECTIONS]
    scores = direct.copy()
    for parent, kids in children.items():
        matches = [sid for sid in top if sid in kids]
        if len(matches) < 2 or 2 * len(matches) < len(kids):
            continue
        first, second = matches[:2]
        bonus_score = direct[first]["score"] + SECOND_WEIGHT * direct[second]["score"]
        if bonus_score > direct[parent]["score"]:
            scores[parent] = {
                **direct[parent],
                "score": bonus_score,
                "direct_score": direct[parent]["score"],
                "children": matches,
            }
    return scores


def search(sections, chunks, similarities, method):
    direct = group_by_section((c for c in chunks if c["method"] == method), similarities)
    scores = promote_parents(sections, direct) if method == "structure" else direct
    return [{"section_id": sid, **scores[sid]} for sid in sort_scores(scores)[:K]]
