"""Turn the IU X-ray (Open-i) chest X-ray reports into a sentence table.

    python prepare_sentences.py                      # tries the download sources in order
    python prepare_sentences.py --data NLMCXR_reports.tgz
    python prepare_sentences.py --data indiana_reports.csv
    python prepare_sentences.py --out work

What it does, in plain words:
  1. Gets the reports. Sources tried in order:
       a. Open-i (U.S. National Library of Medicine), NLMCXR_reports.tgz: the original XML
       b. Hugging Face mirror ykumards/open-i (only the text columns are read, not the images)
       c. Kaggle mirror raddar/chest-xrays-indiana-university (indiana_reports.csv), via kagglehub
     or a file you give with --data (.tgz of XML, .csv, or .parquet).
  2. Splits the FINDINGS and IMPRESSION sections into sentences.
  3. Finds which X-ray findings each sentence talks about (a word list per finding), and whether
     the sentence says the finding is there ("Small left effusion") or not there ("No effusion").
  4. Links each finding to the report's MeSH labels. The MeSH labels were added to each report
     by trained coders at Indiana University / NLM, so they are our reference for "what the X-ray showed".
  5. Gives each sentence a finding tier (0 to 3), from the FINDINGS table below.

Outputs (in --out):
  reports.csv     one row per report: uid, mesh, findings, impression
  sentences.csv   one row per sentence occurrence, with its labels
  sentence_types.csv  one row per distinct sentence text (many reports share "No pneumothorax."),
                      with how often it occurs; the pilot samples from this file

The data licence is CC BY-NC-ND 4.0 (Open-i); cite Demner-Fushman et al. 2016, JAMIA 23(2):304-310.
"""
import argparse, glob, io, os, re, sys, tarfile, xml.etree.ElementTree as ET

import pandas as pd

OPENI_URLS = [
    "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz",
    "http://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz",
]
HF_REPO = "ykumards/open-i"
KAGGLE_REPO = "raddar/chest-xrays-indiana-university"

# ------------------------------------------------------------------ finding list
# head MeSH term -> (tier, regex for how reports word it)
# Tier is our working scale of how much the finding usually matters clinically:
#   1 = incidental / old / usually no action (healed granuloma, spine wear, surgical wires)
#   2 = worth follow-up or a known chronic condition (enlarged heart, nodule, COPD, collapse of a small area)
#   3 = possibly acute or serious (pneumothorax, pneumonia, effusion, edema, mass)
# This is a starting point written from general radiology teaching, NOT a clinical standard.
# State it as such in the paper, and have a clinician check it if one becomes available.
FINDINGS = {
    # tier 1
    "Calcified Granuloma":        (1, r"calcified (?:granuloma|nodule)s?|granulomas?"),
    "Granulomatous Disease":      (1, r"granulomatous (?:disease|change)s?|prior granulomatous"),
    "Calcinosis":                 (1, r"calcifi(?:cation|ed|c)s?"),
    "Spine/degenerative":         (1, r"degenerative (?:change|disease|disc)\w*|spondylosis|osteophytes?|"
                                     r"(?:spine|vertebra\w*|spinal) (?:degenerat\w+|changes?)"),
    "Scoliosis":                  (1, r"scolio\w+|curvature of the (?:thoracic )?spine"),
    "Kyphosis":                   (1, r"kyphos\w+|kyphotic"),
    "Aorta/tortuous":             (1, r"tortu\w+|ectatic aort\w*|unfolded aort\w*|aortic ectasia"),
    "Atherosclerosis":            (1, r"atheroscler\w+|aortic (?:arch )?calcif\w+|atheromatous"),
    "Cicatrix":                   (1, r"scar\w*|cicatri\w+|fibrotic (?:change|strand)s?|fibrosis"),
    "Surgical Instruments":       (1, r"sternotomy|surgical clips?|clips?|sutures?|wires?|"
                                     r"(?:cabg|post[- ]?surgical|postoperative) change\w*"),
    "Medical Device":             (1, r"pacemaker|defibrillator|catheter|port[- ]?a[- ]?cath|\bport\b|"
                                     r"stent|prosthe\w+|hardware|\bline\b|picc|tube"),
    "Lung/hypoinflation":         (1, r"low lung volumes?|hypoinflat\w+|poor inspiration|shallow inspiration"),
    "Diaphragm/elevated":         (1, r"elevat\w+ (?:of the )?(?:\w+ )?(?:hemi)?diaphragm\w*|"
                                     r"(?:hemi)?diaphragm\w* (?:is |are )?elevat\w+"),
    "Markings":                   (1, r"(?:increased |prominent |coarse\w* )(?:interstitial |lung |bronchovascular )markings"),
    # tier 2
    "Cardiomegaly":               (2, r"cardiomegaly|(?:heart|cardiac) (?:size |silhouette )?(?:is |appears )?"
                                     r"(?:mildly |moderately |markedly )?(?:enlarged|large)|enlarge\w* (?:heart|cardiac)|"
                                     r"cardiac enlargement"),
    "Pulmonary Atelectasis":      (2, r"atelecta\w+|subsegmental collapse"),
    "Nodule":                     (2, r"(?<!calcified )nodul\w+"),
    "Density":                    (2, r"densit(?:y|ies)"),
    "Opacity":                    (2, r"opacit(?:y|ies)|opacification"),
    "Pulmonary Disease, Chronic Obstructive": (2, r"copd|chronic obstructive|emphysem\w+|hyperinfla\w+|"
                                     r"hyperexpan\w+|hyperaera\w+|flattened (?:hemi)?diaphragm\w*"),
    "Hernia, Hiatal":             (2, r"hiatal hernia|hiatus hernia|hernia"),
    "Fractures, Bone":            (2, r"fractur\w+"),
    "Pulmonary Congestion":       (2, r"(?:vascular |pulmonary )?congest\w+|cephalization|"
                                     r"(?:increased|prominent) (?:pulmonary )?vascular\w*"),
    "Lymph Nodes":                (2, r"lymph\w*|adenopath\w+|hilar (?:prominence|enlargement)"),
    "Bronchiectasis":             (2, r"bronchiecta\w+"),
    # tier 3
    "Pneumothorax":               (3, r"pneumothora\w+"),
    "Pleural Effusion":           (3, r"effusions?|blunting of the (?:\w+ )*(?:costophrenic|cp) angles?|"
                                     r"(?:costophrenic|cp) angles? (?:is |are )?blunt\w*"),
    "Pneumonia":                  (3, r"pneumonia|pneumonitis"),
    "Consolidation":              (3, r"consolidat\w+"),
    "Airspace Disease":           (3, r"air ?space (?:disease|opacit\w+|process|consolidation)|alveolar"),
    "Infiltrate":                 (3, r"infiltrat\w+"),
    "Pulmonary Edema":            (3, r"edema|oedema"),
    "Mass":                       (3, r"\bmass(?:es)?\b|tumou?r|neoplas\w+|malignan\w+|metasta\w+|cancer"),
}
FIND_RE = {k: re.compile(r"\b(?:" + v[1] + r")", re.I) for k, v in FINDINGS.items()}
TIER = {k: v[0] for k, v in FINDINGS.items()}
TIER_NAMES = {0: "0 normal / ruled out", 1: "1 incidental", 2: "2 follow-up", 3: "3 possibly serious"}

# MeSH labels in IU use other spellings for some heads; map them onto the keys above.
MESH_ALIASES = {
    "lung/hyperdistention": "Pulmonary Disease, Chronic Obstructive", "emphysema": "Pulmonary Disease, Chronic Obstructive",
    "pulmonary emphysema": "Pulmonary Disease, Chronic Obstructive",
    "thoracic vertebrae/degenerative": "Spine/degenerative", "spondylosis": "Spine/degenerative",
    "osteophyte": "Spine/degenerative", "spine": "Spine/degenerative",
    "implanted medical device": "Medical Device", "catheters, indwelling": "Medical Device",
    "tube, inserted": "Medical Device", "stents": "Medical Device", "pacemaker, artificial": "Medical Device",
    "lung/hypoinflation": "Lung/hypoinflation", "aorta/tortuous": "Aorta/tortuous", "aorta": "Aorta/tortuous",
    "aortic aneurysm": "Aorta/tortuous", "diaphragm": "Diaphragm/elevated", "diaphragmatic eventration": "Diaphragm/elevated",
    "calcified granuloma": "Calcified Granuloma", "granuloma": "Calcified Granuloma",
    "granulomatous disease": "Granulomatous Disease", "atelectases": "Pulmonary Atelectasis",
    "atelectasis": "Pulmonary Atelectasis", "pulmonary atelectasis": "Pulmonary Atelectasis",
    "airspace disease": "Airspace Disease", "pulmonary congestion": "Pulmonary Congestion",
    "pulmonary edema": "Pulmonary Edema", "edema": "Pulmonary Edema", "effusion": "Pleural Effusion",
    "pleural effusion": "Pleural Effusion", "fractures, bone": "Fractures, Bone", "rib fractures": "Fractures, Bone",
    "hernia, hiatal": "Hernia, Hiatal", "lymph nodes": "Lymph Nodes", "lymph node": "Lymph Nodes",
    "markings": "Markings", "lung/markings": "Markings", "cicatrix": "Cicatrix", "surgical instruments": "Surgical Instruments",
    "sutures": "Surgical Instruments", "sternotomy": "Surgical Instruments", "nodule": "Nodule",
    "pulmonary disease, chronic obstructive": "Pulmonary Disease, Chronic Obstructive",
    "mass": "Mass", "neoplasms": "Mass", "infiltrate": "Infiltrate", "opacity": "Opacity", "density": "Density",
    "consolidation": "Consolidation", "pneumonia": "Pneumonia", "pneumothorax": "Pneumothorax",
    "cardiomegaly": "Cardiomegaly", "calcinosis": "Calcinosis", "scoliosis": "Scoliosis", "kyphosis": "Kyphosis",
    "atherosclerosis": "Atherosclerosis", "bronchiectasis": "Bronchiectasis",
}

# Words that cancel a finding when they come before it in the same clause ("No effusion"),
# or after it ("Effusion has resolved"). A small NegEx-style rule set (Chapman et al. 2001).
NEG_BEFORE = re.compile(r"\b(?:no|not|without|negative for|free of|clear of|absence of|resolution of|"
                        r"resolved|rule out|ruled out|nor|neither|removal of|interval removal)\b", re.I)
NEG_AFTER = re.compile(r"\b(?:(?:is|are|has|have) (?:been )?(?:resolved|removed|absent|not (?:seen|identified|present))|"
                       r"(?:has |have )?resolved|not (?:seen|identified|present|visualized)|"
                       r"(?:is|are) (?:normal|unremarkable|within normal limits))\b", re.I)
HEDGE = re.compile(r"\b(?:may|might|could|possibl[ey]|probabl[ey]|likely|suggest\w*|suspicious|concerning for|"
                   r"cannot be (?:excluded|ruled out)|can't be excluded|question\w*|equivocal|versus|vs|"
                   r"consider\w*|indeterminate|uncertain|presum\w+|favou?r\w*|represent\w*|questionable)\b", re.I)
SMALL = re.compile(r"\b(?:small|tiny|minimal|mild\w*|minor|trace|slight\w*|subtle|borderline|faint)\b", re.I)
LARGE = re.compile(r"\b(?:large|marked\w*|severe|extensive|massive|significant\w*|moderate\w*|prominent)\b", re.I)
OLD = re.compile(r"\b(?:old|healed|chronic|stable|unchanged|prior|previous|remote|again)\b", re.I)
NEW = re.compile(r"(?<!no )\b(?:new|acute|increas\w+|worsen\w*|progress\w*|interval development|developing)\b", re.I)
NORMAL = re.compile(r"\b(?:normal|unremarkable|clear|within normal limits|no acute|negative|intact)\b", re.I)


# ------------------------------------------------------------------ loading
def _parse_openi_xml(raw):
    root = ET.fromstring(raw)
    uid = root.find(".//uId")
    sections = {}
    for a in root.iter("AbstractText"):
        sections[(a.get("Label") or "").upper()] = (a.text or "").strip()
    major = [m.text.strip() for m in root.findall(".//MeSH/major") if m.text]
    minor = [m.text.strip() for m in root.findall(".//MeSH/minor") if m.text]
    return {"uid": uid.get("id") if uid is not None else None,
            "mesh": ";".join(major), "mesh_minor": ";".join(minor),
            "indication": sections.get("INDICATION", ""), "comparison": sections.get("COMPARISON", ""),
            "findings": sections.get("FINDINGS", ""), "impression": sections.get("IMPRESSION", "")}


def read_openi_tgz(fileobj):
    rows = []
    with tarfile.open(fileobj=fileobj, mode="r:*") as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.lower().endswith(".xml"):
                try:
                    rows.append(_parse_openi_xml(tar.extractfile(m).read()))
                except ET.ParseError as e:
                    print("  skipped bad XML", m.name, e)
    return pd.DataFrame(rows)


def standardise(df):
    """Make CSV / parquet mirrors look like the XML table."""
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    if "mesh" not in df.columns and "problems" in df.columns:
        df["mesh"] = df["problems"]
    for c in ["uid", "mesh", "findings", "impression"]:
        if c not in df.columns:
            raise ValueError(f"column '{c}' not found; columns are {list(df.columns)}")
    keep = [c for c in ["uid", "mesh", "mesh_minor", "problems", "indication", "comparison", "findings", "impression"]
            if c in df.columns]
    df = df[keep].copy()
    df["uid"] = df["uid"].astype(str).str.replace(r"^(?!CXR)", "CXR", regex=True)
    for c in keep[1:]:
        df[c] = df[c].fillna("").astype(str)
    return df


def load_local(path):
    p = path.lower()
    if p.endswith((".tgz", ".tar.gz", ".tar")):
        with open(path, "rb") as f:
            return read_openi_tgz(f)
    if p.endswith(".parquet"):
        return standardise(pd.read_parquet(path))
    return standardise(pd.read_csv(path))


def try_openi():
    import requests
    for url in OPENI_URLS:
        try:
            r = requests.get(url, timeout=180, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and r.content[:2] == b"\x1f\x8b":
                df = read_openi_tgz(io.BytesIO(r.content))
                if len(df):
                    print(f"Loaded {len(df)} reports from Open-i: {url}")
                    return df
            print(f"  Open-i failed ({r.status_code}): {url}")
        except Exception as e:
            print(f"  Open-i failed: {type(e).__name__}: {e}")


def try_huggingface():
    cols = ["uid", "MeSH", "Problems", "indication", "comparison", "findings", "impression"]
    try:  # read only the text columns of the parquet files (the images are ~2 GB)
        from huggingface_hub import HfApi
        files = [f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset") if f.endswith(".parquet")]
        if not files:  # fall back to the auto-converted parquet branch
            files = [f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset", revision="refs/convert/parquet")
                     if f.endswith(".parquet")]
            rev = "refs%2Fconvert%2Fparquet"
        else:
            rev = "main"
        parts = []
        for f in files:
            url = f"hf://datasets/{HF_REPO}@{rev}/{f}"
            import pyarrow.parquet as pq, fsspec
            with fsspec.open(url, "rb") as fh:
                pf = pq.ParquetFile(fh)
                use = [c for c in cols if c in pf.schema_arrow.names]
                parts.append(pf.read(columns=use).to_pandas())
        df = standardise(pd.concat(parts, ignore_index=True))
        print(f"Loaded {len(df)} reports from Hugging Face {HF_REPO} (text columns only)")
        return df
    except Exception as e:
        print(f"  Hugging Face parquet read failed: {type(e).__name__}: {e}")
    try:  # slower: stream rows and drop the image columns
        from datasets import load_dataset
        ds = load_dataset(HF_REPO, split="train", streaming=True)
        rows = [{k: r.get(k) for k in cols} for r in ds]
        df = standardise(pd.DataFrame(rows))
        print(f"Loaded {len(df)} reports from Hugging Face {HF_REPO} (streamed)")
        return df
    except Exception as e:
        print(f"  Hugging Face streaming failed: {type(e).__name__}: {e}")


def try_kaggle():
    try:
        import kagglehub
        path = kagglehub.dataset_download(KAGGLE_REPO)
        hits = glob.glob(os.path.join(path, "**", "indiana_reports.csv"), recursive=True)
        if hits:
            df = standardise(pd.read_csv(hits[0]))
            print(f"Loaded {len(df)} reports from Kaggle {KAGGLE_REPO}")
            return df
        print("  Kaggle download had no indiana_reports.csv")
    except Exception as e:
        print(f"  Kaggle failed: {type(e).__name__}: {e}")


def load_reports(paths):
    if paths:
        return pd.concat([load_local(p) for p in paths], ignore_index=True)
    for fn in (try_openi, try_huggingface, try_kaggle):
        df = fn()
        if df is not None and len(df):
            return df
    sys.exit("All download sources failed. Download NLMCXR_reports.tgz from https://openi.nlm.nih.gov/faq "
             "(or indiana_reports.csv from Kaggle) yourself and run again with --data <file>.")


# ------------------------------------------------------------------ sentences
def split_sentences(text):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    text = re.sub(r"(?:(?<=\s)|^)\d{1,2}[.)]\s+(?=[A-Za-z])", "\n", text)   # "1. ... 2. ..." lists
    out = []
    for chunk in text.split("\n"):
        out += re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"])", chunk.strip())
    return [s.strip() for s in out if len(re.sub(r"[^A-Za-z]", "", s)) >= 3]


def mesh_heads(mesh):
    heads = set()
    for term in re.split(r"[;|]", str(mesh or "")):
        term = term.strip()
        if not term or term.lower() in {"normal", "no indexing", "nan"}:
            continue
        low = term.lower()
        parts = low.split("/")
        key = MESH_ALIASES.get("/".join(parts[:2])) or MESH_ALIASES.get(parts[0])
        if key is None:
            key = next((k for k in FINDINGS if k.lower() == parts[0]), None)
        heads.add(key or term.split("/")[0])
    return heads


def clauses(sentence):
    # NegEx-style scope: a negation word covers the rest of its clause, so commas do NOT end it
    # ("No pneumothorax, effusion, or consolidation" negates all three).
    return [c for c in re.split(r"[;:]|\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bwith\b|\bwhich\b",
                                sentence, flags=re.I) if c.strip()]


def analyse(sentence):
    """Return (positive findings, negated findings) mentioned in the sentence."""
    pos, neg = set(), set()
    for cl in clauses(sentence):
        for name, rx in FIND_RE.items():
            for m in rx.finditer(cl):
                before, after = cl[:m.start()], cl[m.end():]
                if NEG_BEFORE.search(before) or NEG_AFTER.search(after[:60]):
                    neg.add(name)
                else:
                    pos.add(name)
    # a more specific match wins over a generic one ("calcified granuloma" also hits "calcification")
    if "Calcified Granuloma" in pos:
        pos.discard("Calcinosis")
    if "Atherosclerosis" in pos:
        pos.discard("Calcinosis")
    if pos & {"Consolidation", "Airspace Disease", "Pneumonia", "Infiltrate"}:
        pos.discard("Opacity")
    return pos, neg - pos


def build(reports):
    rows = []
    for r in reports.itertuples(index=False):
        heads = mesh_heads(r.mesh)
        report_normal = str(r.mesh).strip().lower() in {"", "normal"}
        for section in ("findings", "impression"):
            for i, s in enumerate(split_sentences(getattr(r, section))):
                pos, neg = analyse(s)
                linked = sorted(pos & heads)
                tier = max([TIER[f] for f in pos], default=0)
                if pos and not linked:
                    link_status = "finding not in report MeSH"
                elif linked:
                    link_status = "linked to MeSH"
                elif neg or NORMAL.search(s):
                    link_status = "normal / negated"
                else:
                    link_status = "no finding words"
                rows.append({
                    "uid": r.uid, "section": section, "position": i, "sentence": s,
                    "n_words": len(s.split()), "n_redacted": s.count("XXXX"),
                    "positive_findings": ";".join(sorted(pos)), "negated_findings": ";".join(sorted(neg)),
                    "linked_mesh": ";".join(linked), "link_status": link_status,
                    "tier": tier if (pos or neg or NORMAL.search(s)) else None,
                    "tier_linked": max([TIER[f] for f in linked], default=None) if linked else None,
                    "hedged": bool(HEDGE.search(s)), "small_words": bool(SMALL.search(s)),
                    "large_words": bool(LARGE.search(s)), "old_words": bool(OLD.search(s)),
                    "new_words": bool(NEW.search(s)), "report_normal": report_normal,
                    "report_mesh": r.mesh, "report_max_tier": max([TIER.get(h, 0) for h in heads], default=0),
                })
    return pd.DataFrame(rows)


def sentence_types(sents):
    key = sents.sentence.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    sents = sents.assign(norm=key)
    agg = sents.groupby("norm").agg(
        sentence=("sentence", "first"), n_reports=("uid", "nunique"),
        example_uid=("uid", "first"), section=("section", lambda x: x.mode().iat[0]),
        positive_findings=("positive_findings", "first"), negated_findings=("negated_findings", "first"),
        tier=("tier", "first"),
        share_linked=("link_status", lambda x: (x == "linked to MeSH").mean()),
        hedged=("hedged", "first"), small_words=("small_words", "first"), large_words=("large_words", "first"),
        old_words=("old_words", "first"), new_words=("new_words", "first"),
        n_words=("n_words", "first"), n_redacted=("n_redacted", "first")).reset_index(drop=True)
    agg.insert(0, "type_id", ["T%05d" % i for i in range(1, len(agg) + 1)])
    return agg.sort_values("n_reports", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", help="local .tgz / .csv / .parquet (repeatable)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reports = load_reports(a.data)
    reports = reports[(reports.findings.str.strip() != "") | (reports.impression.str.strip() != "")]
    reports.to_csv(os.path.join(a.out, "reports.csv"), index=False)
    sents = build(reports)
    sents.to_csv(os.path.join(a.out, "sentences.csv"), index=False)
    types = sentence_types(sents)
    types.to_csv(os.path.join(a.out, "sentence_types.csv"), index=False)

    print(f"\n{len(reports)} reports -> {len(sents)} sentences -> {len(types)} distinct sentence texts")
    print("\nHow sentences link to the report's MeSH labels:")
    print(sents.link_status.value_counts().to_string())
    print("\nSentences by finding tier (blank = no finding words):")
    print(sents.tier.map(TIER_NAMES).fillna("(none)").value_counts().to_string())
    pos = sents[sents.positive_findings != ""]
    if len(pos):
        print(f"\nOf {len(pos)} sentences that state a finding, {(pos.link_status == 'linked to MeSH').mean():.0%} "
              "match one of the report's MeSH labels (a rough check that the word lists work).")
    print("\nMost common sentences:")
    print(types.head(10)[["n_reports", "tier", "sentence"]].to_string(index=False))


if __name__ == "__main__":
    main()
