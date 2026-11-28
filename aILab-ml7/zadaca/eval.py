"""Evaluacija tuzlanskog chatbota bez OpenAI ključa."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R6 = ROOT.parents[1] / "alLab-ml6" / "zadaca"
sys.path.insert(0, str(R6))

from chatbot import UNKNOWN, load_guides, retrieve


def main():
    tests = json.loads((ROOT / "test_set.json").read_text(encoding="utf-8"))
    guides = load_guides()
    found = correct = 0
    total_sources = sum(test["izvor"] is not None for test in tests)
    for test in tests:
        guide = retrieve(test["pitanje"], guides)
        source = guide.id if guide else None
        answer = guide.answer if guide else UNKNOWN
        source_ok = source == test["izvor"]
        found += source_ok and source is not None
        ok = source_ok and all(term.casefold() in answer.casefold() for term in test["ocekuje"])
        correct += ok
        print(f"{'OK' if ok else 'GREŠKA'} | {test['pitanje']} | {source or 'bez izvora'}")
    print(f"Pronađeni izvori: {found}/{total_sources}")
    print(f"Tačni odgovori: {correct}/{len(tests)} (cilj: najmanje 8/10)")
    return 0 if correct >= 8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
