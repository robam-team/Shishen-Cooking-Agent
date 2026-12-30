"""Offline FoodieQA scoring. No server imports, credentials or network required."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

TASKS = {"sivqa": 256, "mivqa": 403, "textqa": 705}


def default_config():
    """Use a local override first, then the example shipped with the scripts."""
    for path in (Path("config.yaml"), Path(__file__).resolve().with_name("config.example.yaml")):
        if path.is_file():
            return path
    return None


def add_common_args(parser):
    parser.add_argument("--task", choices=["all", *TASKS], default="all", type=str.lower)
    parser.add_argument("--config", type=Path, default=default_config(),
                        help="YAML config (default: ./config.yaml, then bundled config.example.yaml)")
    parser.add_argument("--data-dir", type=Path, help="Directory containing *_tidy.json")
    parser.add_argument("--output-dir", type=Path, help="Local prediction directory")


def settings(args):
    path = args.config
    cfg = {}
    if path is not None:
        try:
            import yaml
        except ImportError:
            raise ValueError("Run python -m pip install -r requirements.txt") from None
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        except yaml.YAMLError:
            raise ValueError(f"Invalid YAML in {path}. Check quotes and indentation.") from None
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected a YAML mapping in {path}")
    data = args.data_dir or Path(cfg.get("data_dir") or "FoodieQA")
    output = args.output_dir or Path(cfg.get("output_dir") or "results")
    tasks = list(TASKS) if args.task == "all" else [args.task]
    return cfg, data, output, tasks


def save_json(path, value):
    """Atomically update a prediction, checkpoint or score file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False,
                                      mode="w", encoding="utf-8")
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        for attempt in range(6):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2 ** attempt)
    finally:
        tmp_path.unlink(missing_ok=True)


def row_id(row):
    value = row.get("question_id")
    if value is None or value == "":
        value = row.get("qid")
    return str(value).strip() if type(value) in (str, int) else ""


def read_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty array of questions")
    result = {}
    for i, row in enumerate(rows, 1):
        key = row_id(row) if isinstance(row, dict) else ""
        if not key or key in result:
            raise ValueError(f"{path}: invalid or duplicate question_id in row {i}")
        result[key] = row
    return result


def choice(value):
    text = str(value).strip().upper()
    if len(text) == 1:
        if text in "ABCD":
            return str("ABCD".index(text))
        if text in "0123":
            return text
    return None


def parse_answer(response):
    """Apply the same pattern order as the service's standalone evaluator."""
    text = str(response or "")
    direct = re.search(r"答案[为是][^。\n]{0,30}?[（(]?\s*([A-D])", text)
    if direct:
        return choice(direct.group(1))
    for pattern in (r"[（(]\s*([A-D])\s*[）)]", r"[Oo]ption\s*[\(（]?\s*([A-D])\b", r"[A-D]"):
        matches = re.findall(pattern, text)
        if matches:
            return choice(matches[-1])
    return None


def prediction(row):
    """New downloads contain raw responses. Support previously saved choices too."""
    if row.get("error"):
        return None
    legacy = choice(row.get("pred", row.get("prediction")))
    if legacy is not None:
        return legacy
    return parse_answer(row.get("response"))


def load_results(path, task):
    raw = path.read_text(encoding="utf-8-sig")
    if not raw.strip():
        raise ValueError(f"{path}: empty result file")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(obj, dict) and "results" not in obj and row_id(obj):
        obj = [obj]  # one-line JSONL
    if isinstance(obj, dict):
        if obj.get("task") not in (None, task):
            raise ValueError(f"{path}: result task does not match {task}")
        if obj.get("context_mode") not in (None, "recipe_struct"):
            raise ValueError(f"{path}: unexpected context_mode")
        obj = obj.get("results")
    if not isinstance(obj, list) or any(not isinstance(r, dict) for r in obj):
        raise ValueError(f"{path}: expected a results array or JSONL")
    return obj


def score(task, source, records):
    """Use the full original question count, never the number of responses."""
    latest = {}
    duplicates = no_id = 0
    for row in records:
        key = row_id(row)
        if not key:
            no_id += 1
            continue
        duplicates += int(key in latest)
        latest[key] = row
    fields = ("samples", "matched", "correct", "errors", "unparsed", "missing")
    groups = defaultdict(lambda: dict.fromkeys(fields, 0))
    for key, q in source.items():
        gold = choice(q.get("answer"))
        if gold is None:
            raise ValueError(f"{task}/{key}: invalid answer, expected 0..3 or A..D")
        group = groups[str(q.get("question_type") or "-")]
        group["samples"] += 1
        if key not in latest:
            group["missing"] += 1
            continue
        group["matched"] += 1
        row = latest[key]
        selected = prediction(row)
        if row.get("error"):
            group["errors"] += 1
        elif selected is None:
            group["unparsed"] += 1
        elif selected == gold:
            group["correct"] += 1
    for group in groups.values():
        group["accuracy"] = round(group["correct"] / group["samples"], 4)
    counts = {k: sum(g[k] for g in groups.values()) for k in fields}
    n, hits = counts["samples"], counts["correct"]
    invalid = counts["errors"] + counts["unparsed"]
    answered = counts["matched"] - invalid
    return {
        "task": task, **counts, "total": n, "invalid": invalid, "incorrect": n - hits,
        "answered": answered, "accuracy": round(hits / n, 4), "accuracy_pct": round(100 * hits / n, 2),
        "answered_accuracy": round(hits / answered, 4) if answered else 0.0,
        "coverage": round(counts["matched"] / n, 4), "by_question_type": dict(groups),
        "duplicate_result_records": duplicates, "records_without_question_id": no_id,
        "extra_result_ids": sorted(latest.keys() - source.keys()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data-file", "--dataset", type=Path, help="One original question file")
    parser.add_argument("--results-file", "--results", type=Path, help="One downloaded service result, JSON or JSONL")
    parser.add_argument("--output", "-o", type=Path, help="Override metrics destination")
    parser.add_argument("--strict", action="store_true", help="Reject missing, duplicate or unknown IDs")
    parser.add_argument("--allow-incomplete", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    _, data, output, tasks = settings(args)
    if len(tasks) > 1 and (args.results_file or args.data_file):
        parser.error("Specify one --task for --results-file or --data-file")
    metrics = {}
    model_tags = set()
    path = args.output or output / ("summary.json" if len(tasks) > 1 else f"{tasks[0]}_summary.json")
    for task in tasks:
        data_path = args.data_file or data / f"{task}_tidy.json"
        result_path = args.results_file or output / f"{task}_predictions.json"
        if path.resolve() in (data_path.resolve(), result_path.resolve()):
            raise ValueError("Output must not overwrite an input file")
        source = read_rows(data_path)
        records = load_results(result_path, task)
        model_tags.update(r["model_tag"] for r in records if r.get("model_tag"))
        if len(model_tags) > 1:
            raise ValueError("Mixed model identifiers. Score separate runs independently.")
        m = score(task, source, records)
        metrics[task] = m
        if len(source) != TASKS[task]:
            print(f"Warning: {task} has {len(source)} questions (reference: {TASKS[task]}).", file=sys.stderr)
        if m["missing"] or m["duplicate_result_records"] or m["records_without_question_id"] or m["extra_result_ids"]:
            msg = (f"{task}: missing={m['missing']}, duplicates={m['duplicate_result_records']}, "
                   f"no ID={m['records_without_question_id']}, unknown={len(m['extra_result_ids'])}. "
                   "Check coverage before reporting results.")
            if args.strict:
                raise ValueError(msg)
            print("Warning: " + msg, file=sys.stderr)
    print("Task       Correct   Total   Missing   Errors   Unparsed   Accuracy")
    for task, m in metrics.items():
        print(f"{task.upper():<10}{m['correct']:>8}{m['total']:>8}{m['missing']:>10}"
              f"{m['errors']:>9}{m['unparsed']:>11}{m['accuracy_pct']:>10.2f}%")
    save_json(path, {"tasks": metrics})
    print(f"Saved {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError) as exc:
        sys.exit(f"Error: {exc}")
