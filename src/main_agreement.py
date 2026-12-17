"""Main alarm-gap study: rater checks, agreement for the split (incomplete) design, and the alarm gap.

    python main_agreement.py sheets/rater_*.xlsx --key main_key.csv --out main_report.xlsx
    python main_agreement.py ... --keep-clinical        (keep raters with clinical training in the main analysis)

RULES FOR LEAVING A RATER OUT (fixed before seeing the data; report them in the paper)
  - consent not given ('About you' tab)              -> the sheet is NOT read at all
  - fewer than half of their main sentences rated    -> excluded
  - both attention checks wrong                      -> excluded   (one wrong is only flagged)
  - rank correlation with the other raters < 0.20    -> excluded   (scale read backwards, or random answers)
  - clinical training (doctor, nurse, ...)           -> excluded from the main LAY analysis unless --keep-clinical
  The practice-tab scale check and a single wrong attention check are flagged, not excluded.

WHAT IT REPORTS (one sheet per item in main_report.xlsx)
  summary        raters read / included, coverage, Krippendorff's alpha (interval, ordinal; bootstrap 95% CI)
                 for the alarm score and for 'understood', reliability of a sentence's mean rating,
                 test-retest, the tier-alarm rank correlation with its CI
  raters         every rater: set, consent, checks, how much they rated, their average, how well they track
                 the others, test-retest, included or not and why
  coverage       per rating set: how many included raters; which sets still need a (replacement) rater
  about_raters   the rater-info answers; demographics = counts per answer (included raters)
  per_sentence   every main sentence: mean alarm, spread, number of ratings, share not understood, tier, flags
  gap_by_tier    mean alarm per tier with 95% CI; gap_by_feature = tier x hedged / size words / old words
  gap_examples   sentences that sound worse (tier 0-1, mean 5+) or milder (tier 3, mean 4 or less) than the finding
  anchors        the 4 pilot sentences that every rater saw
  test_retest    each rater's repeated sentences
  model_preview  a linear mixed model (alarm ~ tier + wording, random rater and sentence effects), a preview
                 only; the paper should use an ordinal (cumulative link) mixed model, e.g. R's ordinal::clmm
  ratings_long   every rating used, one row per rating, for your own analysis
"""
import argparse, os, re

import numpy as np
import pandas as pd

UNDERSTOOD = ["yes", "partly", "no"]
TIER_NAMES = {0: "0 normal / ruled out", 1: "1 incidental", 2: "2 follow-up", 3: "3 possibly serious"}
CHECK_EXPECTED = {"C1": 2, "C2": 8}
MIN_SHARE, MIN_CORR = 0.5, 0.20


# ---------------------------------------------------------------- Krippendorff's alpha (fast, any design)
def _unit_coincidences(long, unit, value, values):
    """Per-unit coincidence contributions, flattened: array (units, V*V). Units with < 2 values drop out."""
    idx = {v: i for i, v in enumerate(values)}
    V = len(values)
    counts = (long.assign(_v=long[value].map(idx)).groupby([unit, "_v"]).size().unstack(fill_value=0)
              .reindex(columns=range(V), fill_value=0))
    m = counts.sum(axis=1).to_numpy()
    c = counts.to_numpy(dtype=float)[m >= 2]
    m = m[m >= 2]
    contrib = (c[:, :, None] * c[:, None, :] - np.einsum("ij,jk->ijk", c, np.eye(V))) / (m - 1)[:, None, None]
    return contrib.reshape(len(c), V * V), counts.index[counts.sum(axis=1) >= 2]


def _alpha_from_o(o, values, level):
    V = len(values)
    o = o.reshape(V, V)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    if level == "nominal":
        d = 1 - np.eye(V)
    elif level == "interval":
        v = np.asarray(values, dtype=float)
        d = (v[:, None] - v[None, :]) ** 2
    else:  # ordinal
        cum = np.concatenate([[0], np.cumsum(n_c)])
        d = np.zeros((V, V))
        for a in range(V):
            for b in range(V):
                lo, hi = min(a, b), max(a, b)
                d[a, b] = (cum[hi + 1] - cum[lo] - (n_c[a] + n_c[b]) / 2) ** 2
    d_e = (np.outer(n_c, n_c) * d).sum() / (n - 1)
    return 1.0 if d_e == 0 else 1 - (o * d).sum() / d_e


def kalpha(long, unit, value, level="interval", reps=0, seed=0):
    """Krippendorff's alpha from long data (one row per rating). Missing ratings are simply absent,
    which is exactly the split design here. Returns (alpha, ci_low, ci_high)."""
    long = long.dropna(subset=[value])
    values = sorted(long[value].unique())
    if len(values) < 2:
        return float("nan"), float("nan"), float("nan")
    C, _ = _unit_coincidences(long, unit, value, values)
    est = _alpha_from_o(C.sum(axis=0), values, level)
    if not reps:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(C), np.full(len(C), 1 / len(C)), size=reps)  # bootstrap over units
    boots = [_alpha_from_o(wi @ C, values, level) for wi in w]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return est, lo, hi


def spearman(x, y):
    d = pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)}).dropna()
    return d.x.rank().corr(d.y.rank()) if len(d) > 2 else float("nan")


def boot_ci(values, stat=np.mean, reps=2000, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(reps)]
    return tuple(np.percentile(b, [2.5, 97.5]))


# ---------------------------------------------------------------- loading
def _num(x):
    return pd.to_numeric(x, errors="coerce").where(lambda s: s.between(1, 9))


def read_about(path):
    ab = pd.read_excel(path, sheet_name="About you", header=0)
    if ab.shape[1] >= 3:
        info = {str(f): (None if pd.isna(v) else str(v).strip()) for f, v in zip(ab.iloc[:, 2], ab.iloc[:, 1])}
    else:
        info = {"rater_code": str(ab.iloc[0, 1]) if len(ab) else None}
    return info


def load(path):
    """Returns (ratings DataFrame, info dict). Ratings are only read when consent was given."""
    info = read_about(path)
    key = pd.read_excel(path, sheet_name="_key")
    rater = info.get("rater_code") or os.path.basename(path)
    if not re.fullmatch(r"S\d{2}[A-Z]", str(rater)):  # code edited by the rater: trust the file name
        m = re.search(r"S\d{2}[A-Z]", os.path.basename(path))
        rater = m.group(0) if m else str(rater)
    info["rater_code"] = rater
    info["set"] = str(key["set"].iat[0])
    info["file"] = os.path.basename(path)
    info["consent_given"] = str(info.get("consent") or "").strip().lower().startswith("yes")
    if not info["consent_given"]:
        return None, info
    rate = pd.read_excel(path, sheet_name="Rate")
    rate.columns = [str(c).split(" (")[0].strip() for c in rate.columns]
    df = rate.merge(key, on="code", how="left")
    df["alarm"] = _num(df["alarm"])
    df["understood"] = df["understood"].astype(str).str.strip().str.lower().where(lambda s: s.isin(UNDERSTOOD))
    df["rater"] = rater
    pr = pd.read_excel(path, sheet_name="Practice")
    pr.columns = [str(c).split(" (")[0].strip() for c in pr.columns]
    p = _num(pr["alarm"]).tolist() + [np.nan] * 4
    info["practice_reversed"] = bool((p[0] >= 6) or (p[3] <= 4))
    return df, info


# ---------------------------------------------------------------- analysis
def build_report(R, infos, key, keep_clinical=False, target=5, reps=2000, pre_excluded=()):
    """All tables of main_report.xlsx from long ratings R (one row per rating: rater, set, item_id, kind,
    sentence, alarm, understood, worry_words, notes), rater info rows `infos` (rater_code, set, file,
    consent_given, practice_reversed, health_background) and the sentence key. Returns (tables, raters)."""
    pre_excluded = {str(c).strip().upper() for c in pre_excluded}
    main_key = key[key.kind == "main"].set_index("item_id")
    all_sets = sorted({s for x in main_key.sets.dropna() for s in str(x).split(";")})
    for c in ("sentence", "worry_words", "notes"):
        if c not in R.columns:
            R = R.assign(**{c: np.nan})
    main = R[R.kind == "main"]
    # leave-one-out: each rating vs the mean of the OTHER raters of that sentence
    g = main.groupby("item_id").alarm
    s_sum, s_n = g.transform("sum"), g.transform("count")
    main = main.assign(others_mean=(s_sum - main.alarm.fillna(0)) / (s_n - main.alarm.notna()))
    rep = R[R.kind == "repeat"][["rater", "item_id", "alarm"]].rename(columns={"alarm": "alarm_again"})
    tr = rep.merge(main[["rater", "item_id", "alarm"]], on=["rater", "item_id"])
    tr["abs_diff"] = (tr.alarm - tr.alarm_again).abs()

    rater_rows = []
    for info in infos.to_dict("records"):
        r = info["rater_code"]
        row = {"rater": r, "set": info["set"], "file": info["file"], "consent": info["consent_given"]}
        if not info["consent_given"]:
            row.update(included=False, reason="no consent: sheet not read")
            rater_rows.append(row)
            continue
        m = main[main.rater == r]
        ch = R[(R.rater == r) & (R.kind == "check")]
        passed = sum(int(v == CHECK_EXPECTED.get(i)) for i, v in zip(ch.item_id, ch.alarm))
        t = tr[tr.rater == r]
        n_main = len(m)
        row.update({
            "main_rated": int(m.alarm.notna().sum()), "main_total": n_main,
            "share_rated": round(m.alarm.notna().mean(), 3) if n_main else 0,
            "mean": round(m.alarm.mean(), 2), "sd": round(m.alarm.std(), 2),
            "scale_points_used": int(m.alarm.nunique()),
            "corr_with_others": round(spearman(m.alarm, m.others_mean), 3),
            "offset_vs_others": round((m.alarm - m.others_mean).mean(), 2),
            "attention_passed": f"{passed} of {len(CHECK_EXPECTED)}",
            "practice_scale_flag": info.get("practice_reversed", False),
            "retest_mean_abs_diff": round(t.abs_diff.mean(), 2) if len(t) else np.nan,
            "share_not_understood": round((m.understood == "no").mean(), 3) if n_main else np.nan,
            "health_background": info.get("health_background"),
        })
        reasons, flags = [], []
        if row["share_rated"] < MIN_SHARE:
            reasons.append(f"rated only {row['main_rated']} of {n_main}")
        if passed == 0:
            reasons.append("both attention checks wrong")
        elif passed < len(CHECK_EXPECTED):
            flags.append("one attention check wrong")
        if not (row["corr_with_others"] >= MIN_CORR):
            reasons.append(f"rank correlation with the others {row['corr_with_others']} (below {MIN_CORR}: scale read backwards or random?)")
        if str(info.get("health_background", "")).strip().lower().startswith("clinical") and not keep_clinical:
            reasons.append("clinical training (not a lay rater)")
        if r.upper() in pre_excluded:
            reasons.append("excluded in advance: failed both attention checks in the sheet as first returned")
        if row["practice_scale_flag"]:
            flags.append("practice scale check fired")
        row["included"] = not reasons
        row["reason"] = "; ".join(reasons)
        row["flags"] = "; ".join(flags)
        rater_rows.append(row)
    raters = pd.DataFrame(rater_rows)
    keep = set(raters.loc[raters.included, "rater"])
    if len(keep) < 2:
        raise SystemExit("STOP: fewer than two raters pass the checks. See the 'raters' table:\n" +
                         raters.to_string(index=False))

    Ri = R[R.rater.isin(keep)]
    Mi = Ri[Ri.kind == "main"].copy()
    Ai = Ri[Ri.kind == "anchor"].copy()
    out = {}

    # ---------------- agreement
    summ = [{"measure": "sheets read (consent given)", "value": int(raters.consent.sum())},
            {"measure": "sheets without consent (not read)", "value": int((~raters.consent).sum())},
            {"measure": "raters included", "value": len(keep)},
            {"measure": "raters excluded", "value": int((raters.consent & ~raters.included).sum())}]
    for lvl in ("interval", "ordinal"):
        est, lo, hi = kalpha(Mi, "item_id", "alarm", lvl, reps=reps)
        summ.append({"measure": f"alarm alpha ({lvl}), main sentences", "value": round(est, 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    alpha_int = summ[-2]["value"]
    est, _, _ = kalpha(Ai, "item_id", "alarm", "interval")  # 4 units only: no CI
    summ.append({"measure": "alarm alpha (interval), 4 anchors seen by all (no CI: only 4 sentences)",
                 "value": round(est, 3)})
    est, lo, hi = kalpha(Mi, "item_id", "understood", "nominal", reps=reps)
    summ.append({"measure": "understood alpha (nominal)", "value": round(est, 3),
                 "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    n_per = Mi.dropna(subset=["alarm"]).groupby("item_id").size().reindex(main_key.index, fill_value=0)
    k = n_per[n_per > 0].mean()
    sb = k * alpha_int / (1 + (k - 1) * alpha_int) if alpha_int == alpha_int else np.nan
    # empirical split-half reliability of the sentence means (random halves, Spearman-Brown corrected)
    rng = np.random.default_rng(1)
    vals = Mi.dropna(subset=["alarm"]).groupby("item_id").alarm.apply(np.array)
    vals = vals[vals.map(len) >= 2]
    sh = []
    for _ in range(200):
        h1, h2 = [], []
        for v in vals:
            p = rng.permutation(v)
            h1.append(p[:len(p) // 2].mean())
            h2.append(p[len(p) // 2:].mean())
        r = np.corrcoef(h1, h2)[0, 1]
        sh.append(2 * r / (1 + r))
    summ += [{"measure": "ratings per sentence (mean / min)", "value": f"{k:.2f} / {n_per.min()}"},
             {"measure": f"sentences with {target}+ ratings", "value": f"{int((n_per >= target).sum())} of {len(n_per)}"},
             {"measure": "reliability of a sentence's mean rating (from alpha, Spearman-Brown)", "value": round(sb, 3)},
             {"measure": "reliability of a sentence's mean rating (split-half, 200 random splits)",
              "value": round(float(np.mean(sh)), 3)},
             {"measure": "share 'understood = no' (main sentences)", "value": round((Mi.understood == "no").mean(), 3)}]
    tri = tr[tr.rater.isin(keep)]
    if len(tri):
        summ += [{"measure": "test-retest: mean absolute difference (points)", "value": round(tri.abs_diff.mean(), 2)},
                 {"measure": "test-retest: share within 1 point", "value": round((tri.abs_diff <= 1).mean(), 3)},
                 {"measure": "test-retest: Spearman rho", "value": round(spearman(tri.alarm, tri.alarm_again), 3)}]

    # ---------------- per sentence and the gap
    ps = Mi.groupby("item_id").agg(mean_alarm=("alarm", "mean"), sd=("alarm", "std"), n=("alarm", "count"),
                                   median=("alarm", "median"),
                                   share_not_understood=("understood", lambda x: (x == "no").mean()))
    words = Mi.groupby("item_id").worry_words.apply(
        lambda x: "; ".join(sorted({str(w).strip().lower() for w in x if pd.notna(w) and str(w).strip()})))
    ps = main_key.join(ps, how="left").join(words)
    for f in ("hedged", "small_words", "large_words", "old_words", "new_words"):
        ps[f] = ps[f].astype(str).str.lower().eq("true")
    ps["size"] = np.select([ps.large_words, ps.small_words], ["large words", "small words"], "no size word")
    rated = ps[ps.n > 0]
    rho = spearman(rated.tier, rated.mean_alarm)
    rb = np.random.default_rng(2)
    boots = []
    for _ in range(reps):
        smp = rated.sample(len(rated), replace=True, random_state=int(rb.integers(1e9)))
        boots.append(spearman(smp.tier, smp.mean_alarm))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    summ.append({"measure": "Spearman rho: finding tier vs sentence mean alarm", "value": round(rho, 3),
                 "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    out["summary"] = pd.DataFrame(summ)
    out["raters"] = raters

    cov = []
    for s in all_sets:
        inc = sorted(raters[(raters.set == s) & raters.included].rater)
        exc = sorted(raters[(raters.set == s) & ~raters.included].rater)
        cov.append({"set": s, "included_raters": ", ".join(inc), "n_included": len(inc),
                    "excluded_or_no_consent": ", ".join(exc),
                    "action": "OK" if inc else "needs a rater: make a replacement sheet for this set"})
    out["coverage"] = pd.DataFrame(cov)

    about = infos.copy()
    about["included"] = about.rater_code.isin(keep)
    out["about_raters"] = about
    fields = ["age_band", "education", "health_background", "read_own_report", "had_chest_xray",
              "english_reading", "close_illness", "first_language"]
    demo = []
    inc_about = about[about.included]
    for f in fields:
        if f in inc_about:
            for v, c in inc_about[f].fillna("(blank)").value_counts().items():
                demo.append({"question": f, "answer": v, "raters": c, "share": round(c / len(inc_about), 3)})
    out["demographics"] = pd.DataFrame(demo)

    out["per_sentence"] = ps.reset_index().round(3).sort_values("sd", ascending=False)

    bt = []
    for t, grp in rated.groupby("tier"):
        lo, hi = boot_ci(grp.mean_alarm)
        bt.append({"tier": t, "tier_name": TIER_NAMES.get(int(t)), "sentences": len(grp),
                   "mean_alarm": round(grp.mean_alarm.mean(), 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                   "sd": round(grp.mean_alarm.std(), 2), "median": round(grp.mean_alarm.median(), 2),
                   "share_not_understood": round(grp.share_not_understood.mean(), 3)})
    out["gap_by_tier"] = pd.DataFrame(bt)

    bf = []
    for feat in ("hedged", "size", "old_words"):
        for (t, v), grp in rated.groupby(["tier", feat]):
            lo, hi = boot_ci(grp.mean_alarm)
            bf.append({"feature": feat, "tier": t, "value": v, "sentences": len(grp),
                       "mean_alarm": round(grp.mean_alarm.mean(), 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2)})
    out["gap_by_feature"] = pd.DataFrame(bf)

    worse = rated[(rated.tier <= 1) & (rated.mean_alarm >= 5)].assign(gap="sounds worse than the finding")
    milder = rated[(rated.tier == 3) & (rated.mean_alarm <= 4)].assign(gap="sounds milder than the finding")
    out["gap_examples"] = pd.concat([worse.sort_values("mean_alarm", ascending=False),
                                     milder.sort_values("mean_alarm")]).reset_index()[
        ["gap", "item_id", "sentence", "tier", "primary_finding", "mean_alarm", "sd", "n", "worry_words"]].round(2)

    an = Ai.groupby("item_id").agg(sentence=("sentence", "first"), mean_alarm=("alarm", "mean"), sd=("alarm", "std"),
                                   n=("alarm", "count")).round(2)
    out["anchors"] = an.join(key.set_index("item_id")[["tier"]]).reset_index()
    out["test_retest"] = tr.assign(included=tr.rater.isin(keep))

    # ---------------- model preview
    try:
        import statsmodels.formula.api as smf
        d = Mi.dropna(subset=["alarm"]).merge(ps[["tier", "hedged", "size", "old_words"]], left_on="item_id",
                                              right_index=True)
        d = d.assign(grp=1, tier=d.tier.astype(int).astype(str), hedged=d.hedged.astype(int),
                     old_words=d.old_words.astype(int))
        md = smf.mixedlm("alarm ~ C(tier) + hedged + C(size, Treatment('no size word')) + old_words", d,
                         groups="grp", vc_formula={"rater": "0 + C(rater)", "sentence": "0 + C(item_id)"})
        fit = md.fit(reml=True)
        tab = pd.DataFrame({"estimate": fit.fe_params, "se": fit.bse_fe, "p": fit.pvalues[fit.fe_params.index]})
        ci = fit.conf_int().loc[fit.fe_params.index]
        tab["ci_low"], tab["ci_high"] = ci[0], ci[1]
        vc = pd.DataFrame({"estimate": fit.vcomp}, index=[f"variance: {n}" for n in md.exog_vc.names])
        vc.loc["variance: residual"] = fit.scale
        out["model_preview"] = pd.concat([tab, vc]).round(3).reset_index().rename(columns={"index": "term"})
    except Exception as e:
        out["model_preview"] = pd.DataFrame([{"term": "model not fitted", "estimate": f"{type(e).__name__}: {e}"}])

    out["ratings_long"] = Ri[["rater", "set", "item_id", "kind", "sentence", "alarm", "understood",
                              "worry_words", "notes"]]

    return out, raters


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workbooks", nargs="+")
    ap.add_argument("--key", required=True, help="main_key.csv")
    ap.add_argument("--out", default="main_report.xlsx")
    ap.add_argument("--keep-clinical", action="store_true")
    ap.add_argument("--target", type=int, default=5, help="ratings wanted per sentence")
    ap.add_argument("--reps", type=int, default=2000, help="bootstrap repetitions")
    ap.add_argument("--exclude", default="", help="comma-separated rater codes excluded in advance "
                    "(e.g. S02A: failed both attention checks in the sheet as first returned)")
    a = ap.parse_args()
    pre_excluded = {c.strip().upper() for c in a.exclude.split(",") if c.strip()}

    key = pd.read_csv(a.key)

    # read every sheet; the same rater code twice -> keep the copy with more ratings
    got = {}
    for p in a.workbooks:
        df, info = load(p)
        n = 0 if df is None else int(df.alarm.notna().sum())
        r = info["rater_code"]
        if r in got:
            print(f"  {r} appears twice ({got[r][1]['file']} and {info['file']}); keeping the one with more ratings")
            if n <= got[r][2]:
                continue
        got[r] = (df, info, n)

    rows, infos = [], []
    for r, (df, info, n) in sorted(got.items()):
        infos.append(info)
        if df is not None:
            rows.append(df)
    infos = pd.DataFrame(infos)
    if not rows:
        raise SystemExit("STOP: no sheet has consent = 'Yes' and ratings. Nothing to analyse.")
    R = pd.concat(rows, ignore_index=True)
    R = R[R.kind.notna()]

    out, raters = build_report(R, infos, key, keep_clinical=a.keep_clinical, target=a.target, reps=a.reps,
                               pre_excluded=pre_excluded)

    with pd.ExcelWriter(a.out) as xw:
        for name, df in out.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)

    pd.set_option("display.width", 160)
    print(out["summary"].fillna("").to_string(index=False))
    print("\nRaters:\n" + raters[["rater", "set", "included", "reason", "flags"]].fillna("").to_string(index=False))
    print("\nMean alarm by finding tier (95% CI):\n" + out["gap_by_tier"].to_string(index=False))
    need = out["coverage"][out["coverage"].n_included == 0]
    if len(need):
        print("\nSets with no included rater yet: " + ", ".join(need.set))
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
