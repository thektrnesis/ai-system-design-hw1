import argparse
import csv
import hashlib
import json

import numpy as np

from corpus import DATA, PAGES, ROOT, load_corpus, load_questions
from embedding import MODEL, REVISION, SIZE, OVERLAP, build_index
from evaluate import evaluate, summarize
from search import SECOND_WEIGHT, TOP_SECTIONS


INDEX = ROOT / "index"
OUTPUT = ROOT / "results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)


def settings():
    return {
        "model": MODEL, "revision": REVISION, "size": SIZE, "overlap": OVERLAP,
        "top_sections": TOP_SECTIONS, "second_weight": SECOND_WEIGHT,
        "inputs": {str(p.relative_to(ROOT)): digest(p) for p in [
            DATA / "questions.json", *sorted(PAGES.glob("*.html")),
        ]},
    }


def get_vectors(sections, questions, replay):
    chunks_file = INDEX / "chunks.jsonl"
    vectors_file = INDEX / "vectors.npz"
    manifest = INDEX / "manifest.json"
    if replay:
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["settings"] != settings() or info["chunks"] != digest(chunks_file) \
                or info["vectors"] != digest(vectors_file):
            raise ValueError("Исходные данные или индекс изменились. Запустите без --replay.")
        chunks = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines()]
        with np.load(vectors_file, allow_pickle=False) as data:
            return chunks, data["passages"], data["queries"]

    chunks, passages, queries = build_index(sections, questions)
    INDEX.mkdir(exist_ok=True)
    write_lines(chunks_file, chunks)
    np.savez_compressed(vectors_file, passages=passages, queries=queries)
    info = {"settings": settings(), "chunks": digest(chunks_file), "vectors": digest(vectors_file)}
    manifest.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return chunks, passages, queries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="использовать сохранённые векторы")
    args = parser.parse_args()
    sections = load_corpus()
    questions = load_questions(sections)
    chunks, passages, queries = get_vectors(sections, questions, args.replay)
    for matrix, rows in [(passages, len(chunks)), (queries, len(questions))]:
        if matrix.shape != (rows, 384) or not np.allclose(np.linalg.norm(matrix, axis=1), 1):
            raise ValueError("Неожиданные размерность или норма эмбеддингов")
    results = evaluate(sections, questions, chunks, passages, queries)
    OUTPUT.mkdir(exist_ok=True)
    write_lines(OUTPUT / "rankings.jsonl", results)
    table = list(summarize(results))
    with (OUTPUT / "metrics.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(f"{'Группа':<17} {'Метод':<12} {'N':>3}  Hit@5  MRR@10")
    for row in table:
        print(f"{row['type']:<17} {row['method']:<12} {row['n']:3}  "
              f"{row['Hit@5']:.3f}  {row['MRR@10']:.3f}")


if __name__ == "__main__":
    main()
