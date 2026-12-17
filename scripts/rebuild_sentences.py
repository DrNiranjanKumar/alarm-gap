"""Put the report sentences back into data/sentences.csv from your own copy of the IU X-ray (Open-i) reports.

The Open-i reports are licensed CC BY-NC-ND 4.0, so this repository does not copy their text. Each sentence is
stored as an ID (report uid + section) and a fingerprint (first 16 hex digits of SHA-256). This script splits
the reports exactly as the study did (src/prepare_sentences.py) and finds each sentence by its fingerprint.

    python scripts/rebuild_sentences.py                                # downloads the reports (Open-i, HF or Kaggle)
    python scripts/rebuild_sentences.py --reports indiana_reports.csv  # Kaggle file you downloaded yourself
    python scripts/rebuild_sentences.py --reports NLMCXR_reports.tgz   # original Open-i XML archive

Writes data/sentences_with_text.csv (do not commit it: it holds Open-i text).
"""
import argparse, hashlib, os, re, sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import prepare_sentences as prep  # noqa: E402


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(s).lower())).strip()


def sha16(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:16]


def rebuild(key, reports):
    occ = []
    for r in reports.itertuples(index=False):
        for section in ("findings", "impression"):
            for s in prep.split_sentences(getattr(r, section)):
                occ.append((r.uid, section, s))
    occ = pd.DataFrame(occ, columns=["uid", "section", "sentence"])
    occ["text_sha16"] = occ.sentence.map(sha16)
    occ["norm_sha16"] = occ.sentence.map(lambda s: sha16(norm(s)))
    by_exact = occ.drop_duplicates("text_sha16").set_index("text_sha16").sentence
    by_norm = occ.drop_duplicates("norm_sha16").set_index("norm_sha16").sentence

    texts, how = [], []
    for r in key.itertuples(index=False):
        if r.kind == "check" or not isinstance(r.text_sha16, str) or not r.text_sha16:
            texts.append(r.sentence); how.append("given")
        elif r.text_sha16 in by_exact.index:
            texts.append(by_exact[r.text_sha16]); how.append("exact")
        elif r.norm_sha16 in by_norm.index:
            texts.append(by_norm[r.norm_sha16]); how.append("same words, different case/punctuation")
        else:
            texts.append(None); how.append("NOT FOUND")
    out = key.copy()
    out["sentence"] = texts
    out["match"] = how
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", action="append", help="indiana_reports.csv, NLMCXR_reports.tgz or .parquet (repeatable)")
    ap.add_argument("--key", default=os.path.join(ROOT, "data", "sentences.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sentences_with_text.csv"))
    a = ap.parse_args()
    key = pd.read_csv(a.key, dtype={"text_sha16": str, "norm_sha16": str})
    reports = prep.load_reports(a.reports)
    out = rebuild(key, reports)
    counts = out.match.value_counts()
    print(counts.to_string())
    out.drop(columns="match").to_csv(a.out, index=False)
    missing = out[out.match == "NOT FOUND"]
    if len(missing):
        sys.exit(f"{len(missing)} sentence(s) not found (first: {', '.join(missing.iloc[:, 0].astype(str).head(5))}). "
                 "Check that you used the full IU X-ray report collection.")
    print(f"All {len(out)} sentences restored -> {a.out}")


if __name__ == "__main__":
    main()
