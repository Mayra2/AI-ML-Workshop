"""Lokalna pretraga provjerenih uputa za lične dokumente."""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UNKNOWN = "Nemam tu informaciju u bazi znanja. Pitaj o ličnoj karti, pasošu, vozačkoj ili preuzimanju u Tuzli."


@dataclass(frozen=True)
class Uputa:
    id: str
    title: str
    answer: str
    source: str
    keywords: tuple[str, ...]


def load_guides():
    guides = []
    for path in sorted((ROOT / "data").glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        title, body = text.split("\n\n", 1)
        answer, source, keywords = body.rsplit("\n\n", 2)
        guides.append(Uputa(path.stem, title.removeprefix("# "), answer,
                            source.removeprefix("Izvor: "),
                            tuple(keywords.removeprefix("Ključne riječi: ").split())))
    return guides


def tokenize(text):
    folded = unicodedata.normalize("NFKD", text.lower().replace("đ", "dj"))
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return set(re.findall(r"[a-z]+", folded))


GROUPS = {
    "licna": {"licn", "osobn", "iskaznic"},
    "pasos": {"pasos", "putn"},
    "vozacka": {"vozack", "vozac"},
}
GENERAL = {"preuzimanje", "predaja", "status", "obrasci"}
INTENTS = {
    "preuzimanje": ("preuz", "podi", "pokup", "gotov", "radno"),
    "predaja": ("pred", "podnes", "podno"),
    "status": ("status", "provjer", "sprem", "iddeea"),
    "obrasci": ("obrazac", "obrasc", "obrase"),
    "licna_gubitak": ("izgub", "nest", "ukra", "krad", "ponist"),
    "pasos_dijete": ("dijet", "djet", "djec", "maloljet", "roditelj"),
    "pasos_ovlastenje": ("ovlast", "punomoc", "umjesto", "neko"),
    "vozacka_istek": ("istek", "produz", "obnov"),
}


def document_groups(words):
    return {group for group, prefixes in GROUPS.items()
            if any(word.startswith(prefix) for word in words for prefix in prefixes)}


def retrieve(question, guides, previous=None):
    words = tokenize(question)
    groups = document_groups(words)
    if not groups and previous:
        if words in ({"koliko", "kosta"}, {"koja", "je", "cijena"},
                     {"sta", "treba"}, {"sta", "mi", "treba"}):
            return previous
        groups = document_groups(tokenize(previous.title))

    matches = []
    for guide in guides:
        group = guide.id.split("_", 1)[0]
        if guide.id not in GENERAL and group not in groups:
            continue
        intent = INTENTS.get(guide.id)
        explicit = bool(intent and any(word.startswith(intent) for word in words))
        if intent and not explicit:
            continue
        hits = {word for word in words if word.startswith(guide.keywords)}
        if explicit or hits:
            priority = 2 if guide.id == "preuzimanje" else 3
            matches.append((guide, (priority if explicit else 0, len(hits))))
    matches.sort(key=lambda item: item[1], reverse=True)
    if not matches:
        return None
    best, score = matches[0]
    if len(matches) > 1 and matches[1][1] == score:
        return None
    return best


def main():
    guides = load_guides()
    previous = None
    print("Lični dokumenti u Tuzli. Upiši pitanje ili 'izlaz'.")
    while True:
        try:
            question = input("\nTi: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() == "izlaz":
            break
        if question:
            guide = retrieve(question, guides, previous)
            if guide:
                previous = guide
                print(f"{guide.answer}\nIzvor: {guide.source}")
            else:
                print(UNKNOWN)


if __name__ == "__main__":
    main()
