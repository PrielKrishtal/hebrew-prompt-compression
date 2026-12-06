"""Turn a generated batch.json into a readable right-to-left HTML page for the quality check.

Every case gets one card: the chat with one line per turn, the doc as a paragraph with the
answers highlighted (yellow) and the critical facts underlined, a table of the 3 questions
with where each answer was found, the word counts against the style's targets, and the
script's warnings from report.json.

Usage:
  python batches/scripts/view_batch.py batches/generated/google_gemma-4-31B-it_run1
  -> writes review.html in that folder; open it in a browser.
"""

from __future__ import annotations

import argparse
import functools
import html
import importlib
import json
import re
import sys
from pathlib import Path
from types import ModuleType


@functools.cache
def gen() -> ModuleType:
    """generate_batch.py from the same folder, for its length table and helpers."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return importlib.import_module("generate_batch")


STYLE_NAMES = {
    1: "קצר · לקוח מנומס · נציג מדויק",
    2: "בינוני · לקוח כועס · נציג מעורפל",
    3: "ארוך · לקוח מתפזר · נציג חוזר על עצמו",
    4: "קצר · הודעות של כמה מילים",
    5: "בינוני · לקוח חסר סבלנות · נציג מדויק",
    6: "קצר · סלנג ושגיאות",
    7: "בינוני · מנומס אבל תקיף · נציג חוזר על המובן",
    8: "ארוך · תלונה רשמית מתועדת",
}

CSS = """
body { font-family: Arial, sans-serif; margin: 24px; background: #f4f5f7; color: #1d1d1f; line-height: 1.55; }
h1 { margin: 0 0 4px; }
.summary { color: #555; margin-bottom: 20px; }
.case { background: #fff; border-radius: 10px; padding: 16px 20px; margin-bottom: 22px;
        box-shadow: 0 1px 3px rgba(0,0,0,.12); }
.head { display: flex; gap: 14px; flex-wrap: wrap; align-items: baseline; margin-bottom: 10px; }
.id { font-weight: bold; font-size: 1.2em; direction: ltr; unicode-bidi: embed; }
.tag { background: #eef1f6; border-radius: 6px; padding: 2px 8px; font-size: .9em; }
.bad { background: #fde2e1; }
.turn { margin: 4px 0; padding: 6px 10px; border-radius: 8px; }
.customer { background: #eaf3ff; }
.agent { background: #f1f1f1; }
.speaker { font-weight: bold; margin-left: 6px; }
.doc { background: #fffbea; border-right: 4px solid #e6c200; padding: 10px 12px; margin: 12px 0; }
mark { background: #ffe066; padding: 0 2px; }
u.fact { text-decoration: underline 2px #3a7bd5; text-underline-offset: 3px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; }
td, th { border: 1px solid #ddd; padding: 6px 8px; text-align: right; vertical-align: top; }
th { background: #f7f7f7; }
.facts span { display: inline-block; background: #eef1f6; border-radius: 6px; padding: 1px 7px; margin: 2px; }
.warn { color: #9c2a1a; font-size: .92em; }
h3 { margin: 14px 0 4px; font-size: 1em; color: #444; }
"""


def position_of(case_id: str) -> int:
    """Style position 1-8 from the case number: ins_1_03 -> 3, ins_1_11 -> 3."""
    num = int(gen().from_run_id(case_id).rsplit("_", 1)[1])
    return (num - 1) % 8 + 1


def highlight(text: str, answers: list[str], facts: list[str]) -> str:
    """HTML-escape the text, mark the answers and underline the facts (longest match first)."""
    parts = sorted({p for p in [*answers, *facts] if p.strip()}, key=len, reverse=True)
    if not parts:
        return html.escape(text)
    pattern = re.compile("|".join(re.escape(p) for p in parts))
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(html.escape(text[last : m.start()]))
        piece = html.escape(m.group(0))
        out.append(f"<mark>{piece}</mark>" if m.group(0) in answers else f'<u class="fact">{piece}</u>')
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def length_tag(name: str, words: int, bounds: tuple[int, int]) -> str:
    """A small tag like 'מסמך 96 מילים (יעד 130-160)', red if outside the target."""
    ok = bounds[0] * 0.9 <= words <= bounds[1] * 1.1
    label = {"history": "שיחה", "doc": "מסמך"}[name]
    return f'<span class="tag{"" if ok else " bad"}">{label} {words} מילים (יעד {bounds[0]}–{bounds[1]})</span>'


def render_case(case: dict, warnings: list[str]) -> str:
    """One case as an HTML card."""
    pos = position_of(case["id"])
    target = gen().LENGTH_PATTERN[pos]
    answers, facts = case["correct_answers"], case["critical_facts"]
    h_words, d_words = gen().word_count(case["history"]), gen().word_count(case["doc"])

    turns = []
    for line in case["history"].split("\n"):
        if line.startswith(gen().CUSTOMER):
            cls, who, text = "customer", "לקוח:", line.removeprefix(gen().CUSTOMER)
        elif line.startswith(gen().AGENT):
            cls, who, text = "agent", "נציג:", line.removeprefix(gen().AGENT)
        else:
            cls, who, text = "agent bad", "?", line
        turns.append(f'<div class="turn {cls}"><span class="speaker">{who}</span>{highlight(text, answers, facts)}</div>')

    rows = []
    for q, a in zip(case["questions"], answers, strict=False):
        where = [n for n, t in (("שיחה", case["history"]), ("מסמך", case["doc"])) if a in t]
        rows.append(
            f"<tr><td>{html.escape(q)}</td><td><mark>{html.escape(a)}</mark></td>"
            f"<td>{' + '.join(where) or '<b>לא נמצא!</b>'}</td></tr>"
        )

    warn_html = "".join(f'<div class="warn">⚠ {html.escape(w)}</div>' for w in warnings)
    return f"""
<div class="case">
  <div class="head">
    <span class="id">{html.escape(case["id"])}</span>
    <span class="tag">{html.escape(case["domain"])}</span>
    <span class="tag">סגנון {pos}: {STYLE_NAMES[pos]}</span>
    {length_tag("history", h_words, target.history)}
    {length_tag("doc", d_words, target.doc)}
  </div>
  {warn_html}
  <h3>שיחה</h3>
  {"".join(turns)}
  <h3>מסמך</h3>
  <div class="doc">{highlight(case["doc"], answers, facts)}</div>
  <h3>שאלות</h3>
  <table><tr><th>שאלה</th><th>תשובה</th><th>נמצאה ב</th></tr>{"".join(rows)}</table>
  <h3>עובדות קריטיות</h3>
  <div class="facts">{"".join(f"<span>{html.escape(f)}</span>" for f in facts)}</div>
</div>"""


def build_page(run_dir: Path) -> str:
    """The whole review page for one run folder."""
    cases = json.loads((run_dir / "batch.json").read_text(encoding="utf-8"))
    report_path = run_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    warnings = report.get("warnings", {})
    failed = report.get("failed_ids", [])
    meta = report.get("meta", {})

    by_domain: dict[str, int] = {}
    for c in cases:
        by_domain[c["domain"]] = by_domain.get(c["domain"], 0) + 1
    domains = ", ".join(f"{d}: {n}" for d, n in by_domain.items())

    cards = "".join(render_case(c, warnings.get(c["id"], [])) for c in cases)
    title = html.escape(run_dir.name)
    return f"""<!DOCTYPE html>
<html lang="he" dir="rtl"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head>
<body>
<h1>{title}</h1>
<div class="summary">
  {len(cases)} מקרים · {html.escape(domains)} · נכשלו: {html.escape(", ".join(failed) or "אין")}<br>
  מודל: {html.escape(str(meta.get("model", "?")))} · פרומפט: {html.escape(str(meta.get("prompt_file", "?")))}<br>
  <mark>צהוב</mark> = תשובה נכונה · <u class="fact">קו כחול</u> = עובדה קריטית
</div>
{cards}
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    """Read the run folder, write review.html next to batch.json, print its path."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="folder with batch.json, e.g. batches/generated/<model>_run1")
    args = p.parse_args(argv)
    out = args.run_dir / "review.html"
    out.write_text(build_page(args.run_dir), encoding="utf-8")
    print(f"Wrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
