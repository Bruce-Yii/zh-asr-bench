"""Score local plain-text pairs without printing or storing their contents."""
import argparse
import csv
import json
import unicodedata
from pathlib import Path

import jiwer


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def score(reference, hypothesis):
    ref = normalize(reference)
    if not ref:
        raise ValueError("Empty normalized reference")
    result = jiwer.process_characters(ref, normalize(hypothesis))
    return dict(reference=len(ref), substitutions=result.substitutions,
                deletions=result.deletions, insertions=result.insertions)


def aggregate(rows):
    counts = {k: sum(int(row[k]) for row in rows)
              for k in ("reference", "substitutions", "deletions", "insertions")}
    errors = sum(counts.values()) - counts["reference"]
    return dict(**counts, cer=errors / counts["reference"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=2, action="append", type=Path, metavar=("REF", "HYP"))
    args = parser.parse_args()
    if args.pair:
        rows = [score(a.read_text(encoding="utf-8-sig"), b.read_text(encoding="utf-8-sig"))
                for a, b in args.pair]
        print(json.dumps(aggregate(rows)))
    else:
        with Path(__file__).with_name("results.csv").open(encoding="ascii") as f:
            for row in csv.DictReader(f):
                print(row["model"], row["device"], row["mode"], format(aggregate([row])["cer"], ".2%"))


if __name__ == "__main__":
    main()
