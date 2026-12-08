"""Command line: trustcard evaluate | study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="trustcard", description="Trustworthy evaluation of clinical risk models.")
    ap.add_argument("--version", action="version", version=f"trustcard {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("evaluate", help="trust report for a CSV of outcomes and predicted risks")
    pe.add_argument("csv")
    pe.add_argument("--outcome", default="outcome", help="column with 0/1 outcomes (default: outcome)")
    pe.add_argument("--risk", default="risk", help="column with predicted risks in [0, 1] (default: risk)")
    pe.add_argument("--group", action="append", default=[], help="column for subgroup analysis (repeatable)")
    pe.add_argument("--threshold", type=float, default=0.3, help="risk threshold for decisions (default 0.3)")
    pe.add_argument("--title", default="Risk model trust report")
    pe.add_argument("--out", default="trust_report.html")

    ps = sub.add_parser("study", help="reproduce the four-hospital heart disease study")
    ps.add_argument("--out", default="trustcard_study")
    ps.add_argument("--threshold", type=float, default=0.3)
    ps.add_argument("--bootstrap", type=int, default=1000)

    a = ap.parse_args(argv)
    if a.cmd == "evaluate":
        import pandas as pd
        from .report import trust_report
        df = pd.read_csv(a.csv)
        for col in [a.outcome, a.risk, *a.group]:
            if col not in df:
                ap.error(f"column {col!r} not in {a.csv} (columns: {', '.join(df.columns)})")
        df = df.dropna(subset=[a.outcome, a.risk])
        html, res = trust_report(df[a.outcome], df[a.risk], {g: df[g] for g in a.group}, threshold=a.threshold,
                                 title=a.title)
        Path(a.out).write_text(html, encoding="utf-8")
        for status, msg in res["findings"]:
            print(f"[{status.upper():4s}] {msg}")
        print(f"\nReport: {a.out}")
        return 0

    if a.cmd == "study":
        from .card import model_card
        from .plots import save, validation_plot
        from .study import run_study
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        st = run_study(threshold=a.threshold, n_boot=a.bootstrap)
        for preset in st.models:
            st.table(preset).to_csv(out / f"validation_{preset}.csv", index=False)
            (out / f"model_card_{preset}.md").write_text(model_card(st, preset), encoding="utf-8")
        labels = {"cleveland": "Cleveland\n(internal)", "budapest": "Budapest", "long_beach": "Long\nBeach",
                  "switzerland": "Switzerland"}
        save(validation_plot(st.summaries, labels, {"core": "core model (9 routine inputs)",
                                                   "full": "full model (13 inputs)"}), out / "validation.png")
        (out / "study.json").write_text(json.dumps(st.to_dict(), indent=2, default=float), encoding="utf-8")
        for preset in st.models:
            print(f"\n{preset} model")
            print(st.table(preset).round(3).to_string(index=False))
        print(f"\nWritten to {out}/: validation_*.csv, model_card_*.md, validation.png, study.json")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
