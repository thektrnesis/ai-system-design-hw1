from collections import Counter
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from corpus import ROOT


MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
}
SIZE = 192
OVERLAP = 32


def model_file(name):
    path = ROOT / ".model" / Path(name).name
    path.parent.mkdir(exist_ok=True)
    file = path
    if not path.exists():
        file = path.with_suffix(".part")
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", str(file), url], check=True)
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[name]:
            raise ValueError(f"Контрольная сумма не совпадает. Проверьте {file}")
    if file != path:
        file.replace(path)
    return path


def windows(start, end):
    while start < end:
        stop = min(start + SIZE, end)
        yield start, stop
        if stop == end:
            break
        start = stop - OVERLAP


def make_chunks(sections, tokenizer):
    tokens, owners, spans = [], [], []
    for section in sections.values():
        text = f"{section.id}. {section.title}\n{section.text}"
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        spans.append((len(tokens), len(tokens) + len(ids)))
        owners.extend([section.id] * len(ids))
        tokens.extend(ids)

    chunks, passages = [], []
    for method, blocks in [("baseline", [(0, len(tokens))]), ("structure", spans)]:
        for lo, hi in blocks:
            for start, end in windows(lo, hi):
                ids = tokens[start:end]
                chunk = {
                    "chunk_id": len(chunks),
                    "method": method,
                    "start": start,
                    "end": end,
                    "overlap_by_section": dict(Counter(owners[start:end])),
                    "text": tokenizer.decode(ids),
                }
                chunks.append(chunk)
                passages.append(ids)
    return chunks, passages


def encode(session, sequences, pad_id, batch_size=12):
    result = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        width = max(map(len, batch))
        if width > 512:
            raise ValueError("Слишком длинный вход E5")
        ids = np.full((len(batch), width), pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, sequence in enumerate(batch):
            ids[i, :len(sequence)] = sequence
            mask[i, :len(sequence)] = 1

        hidden, = session.run(["last_hidden_state"], {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        })
        vectors = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
        vectors /= mask.sum(axis=1, keepdims=True)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        result.append(vectors)
    return np.vstack(result)


def build_index(sections, questions):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
    chunks, passages = make_chunks(sections, tokenizer)
    print(f"Чанков для кодирования: {len(chunks)}", flush=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_file("onnx/model.onnx")), options,
                                   providers=["CPUExecutionProvider"])
    prefix = tokenizer.encode("passage:").ids
    sequences = [prefix[:-1] + p + prefix[-1:] for p in passages]
    queries = [tokenizer.encode("query: " + q["question"]).ids for q in questions]
    pad_id = tokenizer.token_to_id("<pad>")
    return chunks, encode(session, sequences, pad_id), encode(session, queries, pad_id)
