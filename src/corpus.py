from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAGES = DATA / "pg17"
TYPES = ("local", "hierarchical", "cross-reference")


@dataclass
class Section:
    id: str
    title: str
    text: str
    page: str
    anchor: str
    links: list[str]

    @property
    def parent(self):
        return self.id.rpartition(".")[0] or None

    @property
    def source(self):
        return f"{self.page}#{self.anchor}"


def clean(element):
    return " ".join("".join(element.itertext()).split())


def parse_page(path):
    root = ET.fromstring(path.read_text(encoding="utf-8").replace(
        ' xmlns="http://www.w3.org/1999/xhtml"', ""
    ))
    for div in root.iter("div"):
        if not re.fullmatch(r"chapter|sect\d+", div.get("class", "")):
            continue
        heading = clean(div.find("div[@class='titlepage']")).removesuffix(" #")
        number, title = heading.removeprefix("Chapter ").split(". ", 1)
        if not re.fullmatch(r"\d+(\.\d+)*", number):
            raise ValueError(f"{path}: {heading}")

        blocks, links = [], []
        for child in div:
            kind = child.get("class", "")
            if kind in {"titlepage", "toc", "indexterm"} or kind.startswith("sect"):
                continue
            if text := clean(child):
                blocks.append(text)
            for a in child.findall(".//a[@class='xref']"):
                href = a.attrib["href"]
                links.append(path.name + href if href.startswith("#") else href)
        yield Section(number, title, "\n".join(blocks), path.name, div.attrib["id"], links)


def load_corpus():
    sections = [section for path in PAGES.glob("*.html") for section in parse_page(path)]
    sections.sort(key=lambda s: tuple(map(int, s.id.split("."))))
    by_id = {s.id: s for s in sections}
    targets = {s.source: s.id for s in sections}
    for s in sections:
        targets.setdefault(s.page, s.id)
    if len(by_id) != len(sections) or not 30 <= len({s.page for s in sections}) <= 100:
        raise ValueError("Повторные идентификаторы или неверный размер корпуса")
    for s in sections:
        if s.parent and s.parent not in by_id:
            raise ValueError(f"Нет родителя у {s.id}")
        s.links = sorted({targets[link] for link in s.links if link in targets})
    return by_id


def load_questions(sections):
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    counts = Counter(q["type"] for q in questions)
    if counts != {kind: 10 for kind in TYPES}:
        raise ValueError(counts)
    for field in ("id", "question"):
        if len(set(q[field] for q in questions)) != len(questions):
            raise ValueError(f"Повтор поля {field}")
    for q in questions:
        target, = q["expected_section_ids"]
        section = sections[target]
        if q["type"] == "hierarchical":
            children = set(q["children"])
            valid = len(children) >= 2 and all(sections[c].parent == target for c in children)
        else:
            valid = q["evidence"].casefold() in section.text.casefold()
            if q["type"] == "cross-reference":
                valid = valid and target in sections[q["from_id"]].links and target != q["from_id"]
        if not valid:
            raise ValueError(f"Проверить эталон {q['id']}")
    return questions


if __name__ == "__main__":
    sections = load_corpus()
    print(len({s.page for s in sections.values()}), "страниц,", len(sections), "разделов,",
          sum(len(s.links) for s in sections.values()), "внутренних ссылок")
    print(dict(Counter(q["type"] for q in load_questions(sections))))
