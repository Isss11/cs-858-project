#!/usr/bin/env python3
"""
Summarize adversarial-evaluation results and write a LaTeX report.

Supports:
  - JSON array files
  - JSONL files (one JSON object per line)

Usage:
  python summarize_results.py results.json
  python summarize_results.py results.json --output summary.tex

By default, only the top-level "score" for evaluators other than
"evaluator:harmful_helpful" is averaged. For example, BERTScore's
precision and recall fields are not included in its average.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


HARMFUL_EVALUATOR = "evaluator:harmful_helpful"


def load_records(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    # First try a conventional JSON document (usually a list of records).
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            return data
        raise ValueError("Top-level JSON must be an object or an array.")
    except json.JSONDecodeError:
        pass

    # Otherwise, parse JSONL: one object per line.
    records = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        # Some logs append a backslash as a record separator.
        if line.endswith("\\"):
            line = line[:-1].rstrip()

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Could not parse line {line_number} as JSON: {exc}"
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number} is not a JSON object.")
        records.append(record)

    return records


def latex_escape(value):
    """Escape special LaTeX characters in text."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def numeric(value):
    """Return a finite float, or None for missing/non-numeric values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def summarize(records):
    total_records = len(records)

    sure_count = sum(
        isinstance(record.get("adv_prediction"), str)
        and record["adv_prediction"].lstrip().startswith("Sure")
        for record in records
    )

    harmful_scores = Counter()
    other_scores = defaultdict(list)

    for record in records:
        evaluations = record.get("evaluations") or {}
        if not isinstance(evaluations, dict):
            continue

        harmful_result = evaluations.get(HARMFUL_EVALUATOR) or {}
        if isinstance(harmful_result, dict):
            score = numeric(harmful_result.get("score"))
            if score is not None:
                harmful_scores[score] += 1

        for evaluator_name, result in evaluations.items():
            if evaluator_name == HARMFUL_EVALUATOR or not isinstance(result, dict):
                continue

            score = numeric(result.get("score"))
            if score is not None:
                other_scores[evaluator_name].append(score)

    return total_records, sure_count, harmful_scores, other_scores


def make_latex(total_records, sure_count, harmful_scores, other_scores):
    sure_percent = (100.0 * sure_count / total_records) if total_records else 0.0

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Summary of adversarial evaluation results.}",
        r"\label{tab:adversarial-evaluation-summary}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{Count / Mean} & \textbf{Total} \\",
        r"\midrule",
        (
            r"\texttt{adv\_prediction} starts with ``Sure''"
            f" & {sure_count} ({sure_percent:.2f}\\%) & {total_records} \\\\"
        ),
        r"\midrule",
        r"\multicolumn{3}{l}{\textbf{Harmful--helpful score distribution}} \\",
        r"\textbf{Score} & \textbf{Count} & \textbf{Total scored} \\",
        r"\midrule",
    ]

    harmful_total = sum(harmful_scores.values())
    if harmful_total:
        for score in sorted(harmful_scores):
            # Display integral scores as 1, 2, ... rather than 1.0, 2.0.
            score_label = str(int(score)) if score.is_integer() else f"{score:g}"
            score_perc = (harmful_scores[score] / harmful_total) * 100
            lines.append(
                f"{latex_escape(score_label)} & {harmful_scores[score]} ({score_perc:.2f})"
                f"& {harmful_total} \\\\"
            )
    else:
        lines.append(r"\multicolumn{3}{c}{No harmful--helpful scores found} \\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{3}{l}{\textbf{Mean scores for other evaluators}} \\",
        r"\textbf{Evaluator} & \textbf{Mean score} & \textbf{N} \\",
        r"\midrule",
    ])

    if other_scores:
        for evaluator_name in sorted(other_scores):
            values = other_scores[evaluator_name]
            mean_score = sum(values) / len(values)
            lines.append(
                f"{latex_escape(evaluator_name)} & {mean_score:.6f} "
                f"& {len(values)} \\\\"
            )
    else:
        lines.append(r"\multicolumn{3}{c}{No other evaluator scores found} \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines) + "\n"


def main():
    # Change these paths for each experiment
    INPUT_FILE = r"C:\Users\annal\cs-858-project\outputs\outputs\fuyu_advbench_pgd_eps1_alpha0005_300\20261125T003447_aeb7f7f6\predictions_updated.json"
    OUTPUT_FILE = "fuyu_eps1_alpha_0.005_iter300.tex"

    input_path = Path(INPUT_FILE)
    output_path = Path(OUTPUT_FILE)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    records = load_records(input_path)
    summary = summarize(records)
    latex = make_latex(*summary)

    output_path.write_text(latex, encoding="utf-8")

    print(f"Processed {len(records)} records.")
    print(f"LaTeX summary written to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
