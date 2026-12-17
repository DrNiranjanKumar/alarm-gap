"""Alarm gap, step 2: wording ablations and error analysis.

Wording edits ("counterfactuals"): each sentence that has a wording feature is edited to remove or change
it, and every model predicts the edited sentence with the fold model that never saw the original. The mean
change in predicted alarm is the model's sensitivity to that wording. Lay readers did not rate the edited
sentences, so their column is the OBSERVED difference in the ratings between sentences with and without the
feature, adjusted for tier (linear model: lay_mean ~ tier + feature).

  remove hedging        "may represent pneumonia" -> "is pneumonia"; "probable effusion" -> "effusion"
  add hedging           "There is a nodule" -> "There may be a nodule"
  remove 'small' words  "Small left effusion" -> "Left effusion"
  'small' -> 'large'    "Small left effusion" -> "Large left effusion"; "mild" -> "marked"
  remove negation       "No pneumothorax." -> "Pneumothorax."
  plain words           "Left pleural effusion" -> "Left fluid around the lung" (glossary below)
  control               "On this X-ray, ..." (adds a neutral phrase; any change here is noise)
"""
import re

import numpy as np
import pandas as pd

from alarm_models import HEDGE, SMALL, LARGE, lexicon_score, _metrics, _linfit, TIER_NAMES

# ------------------------------------------------------------------ edits
DEHEDGE = [
    (r"\b(?:cannot be (?:excluded|ruled out)|can't be excluded|not excluded)\b", "is present"),
    (r"\b(?:may|might|could) be (\w+ed)\b", r"will be \1"),
    (r"\b(?:may|might|could) (?:represent|reflect|indicate|be)\b", "is"),
    (r"\b(?:may|might|could) (?:have|show)\b", "has"),
    (r"\b(?:most )?(?:likely|probably|possibly|presumably|questionabl[ey]|equivocal|possible|probable|"
     r"presumed|suspected|indeterminate|uncertain)\s+", ""),
    (r"\b(?:suggestive of|suspicious for|concerning for|consistent with|compatible with|in favou?r of|"
     r"favou?ring|representing|reflecting)\b", "showing"),
    (r"\b(?:suggests?|suggesting|represents?)\b", "shows"),
    (r"\b(?:versus|vs\.?)\b", "and"),
    (r"\b(?:may|might|could)\s+", ""),
]
SIZE_UP = [(r"\bmild(?:ly)?\b", "marked"), (r"\bborderline\b", "definite"),
           (r"\b(?:small|tiny|minimal|minor|trace|slight(?:ly)?|subtle|faint)\b", "large")]
NEGATION_OUT = [
    (r"\b(?:there (?:is|are) )?no (?:evidence|signs?|definite evidence) (?:of|for)\s+", ""),
    (r"\bwithout\b", "with"),
    (r"\b(?:no|negative for|free of|clear of|absence of)\s+", ""),
    (r"\b(?:is|are) not (?:seen|identified|present|visualized)\b", "is seen"),
    (r"\b(?:is|are) not\b", "is"),
]
# medical word -> plain English (from common patient-education wording)
GLOSSARY = {
    r"pleural effusions?": "fluid around the lung", r"effusions?": "fluid build-up",
    r"pneumothora(?:x|ces)": "collapsed lung (air around the lung)", r"atelecta(?:sis|tic changes?|tic)": "partly deflated lung",
    r"cardiomegaly": "enlarged heart", r"calcified granulomas?": "old healed spot (calcified)",
    r"granulomas?": "old healed spot", r"granulomatous disease": "old healed infection",
    r"opacit(?:y|ies)": "hazy area", r"consolidations?": "area filled in with fluid or infection",
    r"infiltrates?": "hazy area", r"airspace disease": "filled-in air sacs",
    r"pulmonary edema": "fluid in the lungs", r"edema": "fluid build-up", r"hyperinflat(?:ed|ion)": "over-expanded lungs",
    r"hypoinflat(?:ed|ion)": "low lung volumes", r"emphysema(?:tous)?": "lung damage from emphysema (COPD)",
    r"osteophytes?": "bone spurs", r"degenerative (?:changes?|disease)": "wear-and-tear changes",
    r"spondylosis": "wear and tear of the spine", r"scoliosis": "curved spine", r"kyphosis": "rounded upper back",
    r"tortuous": "curving", r"atherosclero(?:sis|tic)": "hardening of the arteries",
    r"calcifi(?:cations?|ed)": "calcium deposits", r"cicatri(?:x|cial)": "scar", r"fibrosis|fibrotic": "scarring",
    r"nodules?": "small spot", r"nodular": "spotty", r"neoplasms?": "growth", r"lesions?": "abnormal area",
    r"bilateral(?:ly)?": "on both sides", r"bibasilar": "at the bottom of both lungs", r"basilar": "at the lung base",
    r"hilar": "at the root of the lung", r"perihilar": "around the lung roots", r"mediastin(?:um|al)": "middle of the chest",
    r"costophrenic (?:angles?|sulci|recess(?:es)?)": "lung corners", r"hemidiaphragms?": "half of the diaphragm",
    r"cardiomediastinal silhouette": "outline of the heart and middle chest", r"pulmonary vascularity": "lung blood vessels",
    r"interstitial": "lung-tissue", r"parenchyma(?:l)?": "lung tissue", r"pulmonary": "lung",
    r"thoracic": "chest", r"apical": "at the lung top", r"sternotomy": "breastbone surgery",
}
_GLOSS = [(re.compile(r"\b(?:" + k + r")\b", re.I), v) for k, v in GLOSSARY.items()]


def _apply(s, rules):
    out = s
    for rx, rep in rules:
        out = re.sub(rx, rep, out, flags=re.I)
    return _tidy(out)


def _tidy(s):
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,;:])", r"\1", s)
    s = re.sub(r"\b(a|an|the) (is|are|shows)\b", r"\2", s, flags=re.I)
    return s[:1].upper() + s[1:] if s else s


def remove_hedging(s, row):
    if not row.hedged:
        return None
    return _apply(s, DEHEDGE)


def add_hedging(s, row):
    if row.hedged or row.negation or row.tier == 0:
        return None
    if re.search(r"\b(?:is|are)\b", s, re.I):
        return _tidy(re.sub(r"\b(?:is|are)\b", "may be", s, count=1, flags=re.I))
    return _tidy("Possible " + s[:1].lower() + s[1:])


def remove_small(s, row):
    if not SMALL.search(s):
        return None
    return _tidy(re.sub(SMALL.pattern + r"(?:\s+to\s+(?:moderate|large))?(?:\s+(?:and|or)\s+)?", " ", s, flags=re.I))


def small_to_large(s, row):
    if not SMALL.search(s):
        return None
    return _apply(s, SIZE_UP)


def remove_negation(s, row):
    if not row.negation:
        return None
    out = s
    out = re.sub(r"\bno (acute|definite|visible|focal|large|significant)\b", r"\1", out, flags=re.I)
    for rx, rep in NEGATION_OUT:
        out = re.sub(rx, rep, out, flags=re.I)
    out = _tidy(out)
    return out if out.lower() != s.lower() else None


def plain_words(s, row):
    out = s
    for rx, rep in _GLOSS:
        out = rx.sub(rep, out)
    out = _tidy(out)
    return out if out.lower() != _tidy(s).lower() else None


def control(s, row):
    return _tidy("On this X-ray, " + s[:1].lower() + s[1:])


EDITS = [("remove hedging", remove_hedging, "hedged", -1),
         ("add hedging", add_hedging, "hedged", +1),
         ("remove 'small' words", remove_small, "small_words", -1),
         ("'small' -> 'large'", small_to_large, None, None),
         ("remove negation", remove_negation, None, None),
         ("plain words for jargon", plain_words, "jargon_heavy", -1),
         ("control: neutral phrase", control, None, None)]


def make_variants(df):
    rows = []
    for i, r in df.iterrows():
        for name, fn, _, _ in EDITS:
            t = fn(str(r.sentence), r)
            if t and t != r.sentence:
                rows.append({"row": i, "item_id": r.item_id, "edit": name, "original": r.sentence, "text": t})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ observed lay effects
def observed_lay_effects(df):
    """Tier-adjusted difference in lay alarm between sentences with and without each feature (OLS, 95% CI)."""
    import statsmodels.formula.api as smf
    out = {}
    d = df.copy()
    for col in ["hedged", "small_words", "large_words", "jargon_heavy"]:
        if col not in d.columns:
            continue
        d[col + "_i"] = d[col].astype(int)
        sub = d[d.tier > 0] if col in ("hedged", "small_words", "large_words") else d
        m = smf.ols(f"lay_mean ~ C(tier) + {col}_i", data=sub).fit()
        lo, hi = m.conf_int().loc[col + "_i"]
        out[col] = (m.params[col + "_i"], lo, hi, int(sub[col].sum()))
    # small -> large: large-word effect minus small-word effect in one model
    sub = d[d.tier > 0].assign(small_i=d.small_words.astype(int), large_i=d.large_words.astype(int))
    m = smf.ols("lay_mean ~ C(tier) + small_i + large_i", data=sub).fit()
    t = m.t_test("large_i - small_i = 0")
    ci = np.asarray(t.conf_int()).ravel()
    out["small_to_large"] = (float(np.asarray(t.effect).ravel()[0]), ci[0], ci[1], int(sub.large_i.sum()))
    return out


def lay_reference(edit, obs):
    for name, _, col, sign in EDITS:
        if name != edit:
            continue
        if edit == "'small' -> 'large'":
            return obs.get("small_to_large", (np.nan,) * 4)
        if col and col in obs:
            v, lo, hi, n = obs[col]
            return sign * v, min(sign * lo, sign * hi), max(sign * lo, sign * hi), n
    return (np.nan,) * 4


# ------------------------------------------------------------------ effect table
def _boot_mean(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)]
    return x.mean(), *np.percentile(bs, [2.5, 97.5])


def effect_table(variants, base_preds, var_preds, labels, obs):
    """Mean change in predicted alarm (edited minus original) per edit and model."""
    rows = []
    for edit in variants.edit.unique():
        m = (variants.edit == edit).values
        r = variants.row.values[m]
        v, lo, hi, n = lay_reference(edit, obs)
        row = {"edit": edit, "sentences edited": int(m.sum()),
               "lay readers (observed, tier-adjusted)": f"{v:+.2f} ({lo:+.2f} to {hi:+.2f})" if np.isfinite(v) else "n/a",
               "lay value": v}
        for key in var_preds:
            d = var_preds[key][m] - np.asarray(base_preds[key])[r]
            mu, l, h = _boot_mean(d)
            row[labels.get(key, key)] = f"{mu:+.2f} ({l:+.2f} to {h:+.2f})"
            row[labels.get(key, key) + " (value)"] = mu
            row[labels.get(key, key) + " moved >0.5"] = float(np.mean(np.abs(d) > 0.5))
        rows.append(row)
    order = {name: i for i, (name, *_ ) in enumerate(EDITS)}
    out = pd.DataFrame(rows)
    return out.sort_values("edit", key=lambda c: c.map(order)).reset_index(drop=True)


def lexicon_components(df, folds):
    """Component ablation of the fixed word list: what negation handling and the hedge/size modifiers add."""
    from alarm_models import predict_lexicon
    rows = []
    for name, kw in [("full word list", {}), ("without negation handling", {"use_negation": False}),
                     ("without hedge/size modifiers", {"use_modifiers": False}),
                     ("without both", {"use_negation": False, "use_modifiers": False})]:
        p, _ = predict_lexicon(df, folds, **kw)
        mm = _metrics(df.lay_mean, p)
        neg = df.negation.values
        rows.append({"word list version": name, "MAE": mm["MAE"], "Pearson r": mm["Pearson r"],
                     "MAE on negated sentences": np.mean(np.abs(p[neg] - df.lay_mean.values[neg])) if neg.any() else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ error analysis
def gap_category(r):
    s = str(r.sentence)
    if r.tier == 3 and SMALL.search(s):
        return "serious finding described as small/mild"
    if r.tier == 3 and re.search(r"multiple|nodul|mass", s, re.I):
        return "serious finding, plain listing (no size/urgency words)"
    if r.tier == 3:
        return "serious finding, other wording"
    if re.search(r"\b(?:no|clear of|without|resolution|resolved)\b", s, re.I):
        return "negated or resolved finding read as present"
    if re.search(r"calcif|granulom", s, re.I):
        return "old calcified finding (benign) sounds alarming"
    if re.search(r"scar|lesion|cavit|exclude", s, re.I):
        return "benign finding with frightening words (scar, lesion)"
    return "other"


def gap_error_analysis(df, preds, labels):
    from alarm_models import gap_flags
    flag = gap_flags(df.tier, df.lay_mean)
    g = df[flag != ""].copy()
    g["gap"] = flag[flag != ""]
    g["category"] = g.apply(gap_category, axis=1)
    for key, p in preds.items():
        g[labels.get(key, key)] = np.round(np.asarray(p)[g.index], 2)
    cols = ["item_id", "gap", "category", "sentence", "tier", "primary_finding", "lay_mean"] + \
           [labels.get(k, k) for k in preds]
    detail = g[[c for c in cols if c in g.columns]].sort_values(["gap", "category", "lay_mean"])
    rows = []
    for cat, sub in g.groupby("category"):
        row = {"category": cat, "sentences": len(sub), "gap": ", ".join(sorted(sub.gap.unique())),
               "lay mean alarm": sub.lay_mean.mean(), "tier": ", ".join(str(t) for t in sorted(sub.tier.unique()))}
        for key, p in preds.items():
            e = np.abs(np.asarray(p)[sub.index] - sub.lay_mean.values)
            row[f"{labels.get(key, key)}: within 1 point"] = f"{int((e <= 1).sum())} of {len(sub)}"
        rows.append(row)
    return pd.DataFrame(rows).sort_values("sentences", ascending=False), detail


# ------------------------------------------------------------------ figure
def fig_effects(eff, labels_in_order):
    import matplotlib.pyplot as plt
    from alarm_models import SERIES, INK, MUTED, GRID, _stamp
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(eff) + 1.6), dpi=110)
    y = np.arange(len(eff))
    keys = [l for l in labels_in_order if l + " (value)" in eff.columns]
    for j, lab in enumerate(keys):
        off = (j - (len(keys) - 1) / 2) * 0.09
        ax.scatter(eff[lab + " (value)"], y + off, s=22, color=SERIES[(j + 1) % len(SERIES)], label=lab, zorder=2)
    ax.scatter(eff["lay value"], y, s=70, marker="D", color=INK, label="lay readers (observed, tier-adjusted)", zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([f"{e}\n(n = {n})" for e, n in zip(eff.edit, eff["sentences edited"])], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean change in predicted alarm after the edit (points, 1-9 scale)", fontsize=9, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout(); _stamp(fig)
    return fig