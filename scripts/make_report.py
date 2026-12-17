"""Rebuild main_report.xlsx (phase 1 of the paper) from the released ratings.

    python scripts/make_report.py                          # needs data/sentences_with_text.csv (rebuild_sentences.py)
    python scripts/make_report.py --no-text                # numbers only, without the sentence text

The released ratings are those of the 24 included raters, so the agreement, gap and mixed-model tables
reproduce the paper exactly. The rater table and the 'sheets read / raters excluded' counts are taken from
data/raters.csv, because the one excluded rater's sheet is not part of the release.
The output feeds phases 2 and 3 (notebooks/reproduce_paper.ipynb).
"""
import argparse, os, sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from main_agreement import build_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", default=os.path.join(ROOT, "data", "sentences_with_text.csv"))
    ap.add_argument("--no-text", action="store_true", help="use data/sentences.csv (no sentence text)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default="main_report.xlsx")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()

    key_path = os.path.join(a.data, "sentences.csv") if a.no_text else a.sentences
    if not os.path.exists(key_path):
        sys.exit(f"{key_path} not found. Run scripts/rebuild_sentences.py first, or use --no-text.")
    key = pd.read_csv(key_path)
    ratings = pd.read_csv(os.path.join(a.data, "ratings.csv"))
    raters = pd.read_csv(os.path.join(a.data, "raters.csv"))

    R = ratings.merge(key[["item_id", "sentence"]], on="item_id", how="left")
    have = set(R.rater)
    inc = raters[raters.rater.isin(have)]
    infos = pd.DataFrame({"rater_code": inc.rater, "set": inc.set, "file": "", "consent_given": True,
                          "practice_reversed": inc.practice_scale_flag.astype(bool),
                          "health_background": inc.health_background})
    out, _ = build_report(R, infos, key, reps=a.reps)

    # rater table and sheet counts from the full study (the excluded rater's ratings are not released)
    out["raters"] = raters
    s = out["summary"].set_index("measure")
    s.loc["sheets read (consent given)", "value"] = int(raters.consent.astype(str).str.lower().eq("true").sum())
    s.loc["raters excluded", "value"] = int((~raters.included.astype(str).str.lower().eq("true")).sum())
    out["summary"] = s.reset_index()
    cov = out["coverage"]
    exc = raters[~raters.included.astype(str).str.lower().eq("true")]
    for r in exc.itertuples():
        cov.loc[cov.set == r.set, "excluded_or_no_consent"] = r.rater
    out.pop("about_raters", None)
    out.pop("demographics", None)

    with pd.ExcelWriter(a.out) as xw:
        for name, df in out.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    print(out["summary"].fillna("").to_string(index=False))
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
