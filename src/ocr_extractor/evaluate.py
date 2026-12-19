"""Evaluation on the SYNTHETIC set: field-level exact match, character error rate and a
preprocessing ablation.

    python -m ocr_extractor.evaluate --seeds 5 --out docs/results

Caveat that must travel with every number this prints: the documents are synthetic
(clean fonts, simple layouts, invented content). Real scans are harder, so these scores are
a regression/ablation signal, NOT an estimate of production accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from ocr_extractor.config import Settings
from ocr_extractor.ocr import create_engine
from ocr_extractor.pipeline import Pipeline
from ocr_extractor.preprocess import PreprocessConfig
from ocr_extractor.synth import CONDITIONS, LAYOUTS, generate_document

FIELDS = ("invoice_number", "invoice_date", "vendor", "currency", "subtotal", "tax", "total")


def _cfg(**on: bool) -> PreprocessConfig:
    base = dict.fromkeys(("grayscale", "normalize_dpi", "deskew", "denoise", "threshold"), False)
    base.update(on)
    return PreprocessConfig(**base)


CONFIGS: dict[str, PreprocessConfig] = {
    "raw": _cfg(),
    "gray": _cfg(grayscale=True),
    "dpi": _cfg(normalize_dpi=True),
    "deskew": _cfg(deskew=True),
    "denoise": _cfg(denoise=True),
    "threshold": _cfg(threshold=True),
    "dpi+deskew": _cfg(normalize_dpi=True, deskew=True),
    "all": _cfg(grayscale=True, normalize_dpi=True, deskew=True, denoise=True, threshold=True),
}


def cer(hyp: str, ref: str) -> float:
    """Character error rate on whitespace-normalised text; defined as 1.0 for an empty reference mismatch."""
    h, r = " ".join(hyp.split()), " ".join(ref.split())
    if not r:
        return 0.0 if not h else 1.0
    return Levenshtein.distance(h, r) / len(r)


def _item_key(description: str, quantity: Any, amount: Any) -> tuple[str, Decimal | None, Decimal]:
    return (
        description.strip().lower(),
        Decimal(str(quantity)) if quantity is not None else None,
        Decimal(str(amount)),
    )


def score_fields(result: Any, truth: dict[str, Any]) -> dict[str, bool]:
    """Exact-match per field. ``tax`` truth None means "no tax line": a result of None is correct."""
    got: dict[str, Any] = {
        "invoice_number": result.invoice_number.value,
        "invoice_date": result.invoice_date.value.isoformat() if result.invoice_date.value else None,
        "vendor": result.vendor.value,
        "currency": result.currency.value,
    }
    out = {k: got[k] == truth[k] for k in got}
    for k in ("subtotal", "tax", "total"):
        value = getattr(result, k).value
        want = truth[k]
        out[k] = (value is None) if want is None else (value is not None and value == Decimal(want))
    expected = sorted(_item_key(i["description"], i["quantity"], i["amount"]) for i in truth["line_items"])
    found = sorted(_item_key(i.description, i.quantity, i.amount) for i in result.line_items)
    out["line_items"] = expected == found
    return out


_PIPE: Pipeline | None = None


def _pipeline() -> Pipeline:
    global _PIPE
    if _PIPE is None:
        settings = Settings(_env_file=None)
        _PIPE = Pipeline(settings=settings, engine=create_engine("tesseract", 60))
    return _PIPE


def run_one(job: tuple[int, str, str, str]) -> dict[str, Any]:
    seed, layout, condition, config_name = job
    doc = generate_document(seed, layout, condition)
    result = _pipeline().run(
        doc.png, preprocessing=CONFIGS[config_name], locale=str(doc.meta["locale"]), include_ocr=True
    )
    ocr_text = " ".join(line.text for line in result.ocr_lines or [])
    fields = score_fields(result, doc.truth)
    return {
        "seed": seed,
        "layout": layout,
        "condition": condition,
        "config": config_name,
        "fields": fields,
        "cer": cer(ocr_text, doc.text),
        "needs_review": result.needs_review,
        "all_correct": all(fields.values()),
    }


def aggregate(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    n = len(rows)
    per_field = {f: sum(r["fields"][f] for r in rows) / n for f in (*FIELDS, "line_items")}
    wrong = [r for r in rows if not r["all_correct"]]
    return {
        "n_docs": n,
        "field_exact_match": per_field,
        "mean_field_exact_match": sum(per_field.values()) / len(per_field),
        "all_fields_correct": sum(r["all_correct"] for r in rows) / n,
        "cer_mean": sum(r["cer"] for r in rows) / n,
        "needs_review_rate": sum(r["needs_review"] for r in rows) / n,
        # the dangerous case: something is wrong yet the system said "no review needed"
        "silent_wrong_rate": sum(not r["needs_review"] for r in wrong) / n,
        "wrong_docs_flagged": (sum(r["needs_review"] for r in wrong) / len(wrong)) if wrong else None,
    }


def paired_vs_raw(rows: list[dict[str, Any]], config: str) -> dict[str, int]:
    """Per-document comparison with the 'raw' config: how many fields got better/worse."""

    def key(r: dict[str, Any]) -> tuple[int, str, str]:
        return (r["seed"], r["layout"], r["condition"])

    raw = {key(r): sum(r["fields"].values()) for r in rows if r["config"] == "raw"}
    better = worse = same = 0
    for r in rows:
        if r["config"] != config:
            continue
        delta = sum(r["fields"].values()) - raw[key(r)]
        better, worse, same = better + (delta > 0), worse + (delta < 0), same + (delta == 0)
    return {"docs_better": better, "docs_worse": worse, "docs_same": same}


def render_markdown(summary: dict[str, Any]) -> str:
    """Markdown tables from a summary dict (what docs/EVALUATION.md quotes)."""

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    out = [f"Documents per config: {summary['n_docs_per_config']} (SYNTHETIC)\n"]
    out.append(
        "| config | mean field EM | all fields correct | CER | needs review | silently wrong "
        "| docs better / worse / same vs raw |"
    )
    out.append("|---|---|---|---|---|---|---|")
    for name, o in summary["overall"].items():
        p = summary["paired_vs_raw"][name]
        out.append(
            f"| {name} | {pct(o['mean_field_exact_match'])} | {pct(o['all_fields_correct'])} "
            f"| {o['cer_mean']:.3f} "
            f"| {pct(o['needs_review_rate'])} | {pct(o['silent_wrong_rate'])} "
            f"| {p['docs_better']} / {p['docs_worse']} / {p['docs_same']} |"
        )
    names = list(summary["overall"])
    out.append("\n**Mean field exact match by condition**\n")
    out.append("| condition | " + " | ".join(names) + " |")
    out.append("|---|" + "---|" * len(names))
    for cond, d in summary["by_condition"].items():
        out.append(f"| {cond} | " + " | ".join(pct(d[n]["mean_field_exact_match"]) for n in names) + " |")
    out.append("\n**CER by condition** (can exceed 1.0 when OCR emits garbage)\n")
    out.append("| condition | " + " | ".join(names) + " |")
    out.append("|---|" + "---|" * len(names))
    for cond, d in summary["by_condition"].items():
        out.append(f"| {cond} | " + " | ".join(f"{d[n]['cer_mean']:.3f}" for n in names) + " |")
    out.append("\n**Per-field exact match, overall**\n")
    fields = list(summary["overall"]["raw"]["field_exact_match"])
    out.append("| field | " + " | ".join(names) + " |")
    out.append("|---|" + "---|" * len(names))
    for f in fields:
        out.append(
            f"| {f} | " + " | ".join(pct(summary["overall"][n]["field_exact_match"][f]) for n in names) + " |"
        )
    out.append("\n**Mean field exact match by layout**\n")
    out.append("| layout | " + " | ".join(names) + " |")
    out.append("|---|" + "---|" * len(names))
    for lay, d in summary["by_layout"].items():
        out.append(f"| {lay} | " + " | ".join(pct(d[n]["mean_field_exact_match"]) for n in names) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    ap.add_argument("--render-only", action="store_true", help="re-render tables from saved JSON")
    args = ap.parse_args()
    if args.render_only:
        saved = json.loads((args.out / "eval_summary.json").read_text())
        (args.out / "eval_tables.md").write_text(render_markdown(saved))
        return
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one tesseract thread per worker process
    jobs = [
        (s, lay, cond, name)
        for s in range(1, args.seeds + 1)
        for lay in LAYOUTS
        for cond in CONDITIONS
        for name in CONFIGS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, jobs, chunksize=4))
    summary: dict[str, Any] = {
        "note": "SYNTHETIC documents only; easier than real scans.",
        "n_docs_per_config": args.seeds * len(LAYOUTS) * len(CONDITIONS),
        "platform": platform.platform(),
        "overall": {},
        "by_condition": defaultdict(dict),
        "by_layout": defaultdict(dict),
        "paired_vs_raw": {},
    }
    for name in CONFIGS:
        mine = [r for r in rows if r["config"] == name]
        summary["overall"][name] = aggregate(mine)
        summary["paired_vs_raw"][name] = paired_vs_raw(rows, name)
        for cond in CONDITIONS:
            summary["by_condition"][cond][name] = aggregate(r for r in mine if r["condition"] == cond)
        for lay in LAYOUTS:
            summary["by_layout"][lay][name] = aggregate(r for r in mine if r["layout"] == lay)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "eval_rows.json").write_text(json.dumps(rows))
    (args.out / "eval_tables.md").write_text(render_markdown(summary))
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
