"""Alarm gap, step 1: models that predict how alarming a report sentence feels to lay readers.

Input : main_report.xlsx from notebook 2 (tabs per_sentence, ratings_long, raters).
Target: a sentence's mean lay alarm (1-9) over the included raters.
"True severity": the finding tier 0-3 (our heuristic list from the report's MeSH labels).

Predictors (all evaluated with the SAME 5-fold split, stratified by tier):
  tier_only       reference: the training folds' mean alarm for the sentence's tier (knows the true severity)
  lexicon         fixed alarm word list + NegEx-style negation, written in advance; only a linear
                  rescaling to the 1-9 scale is fitted on the training folds
  tfidf_ridge     learned word list: TF-IDF of words and word pairs + ridge regression
  bert:<name>     fine-tuned BERT-family regressor (several seeds, predictions averaged)
  llm_zero        LLM asked as a lay reader, no examples; expected value over the digits 1-9
  llm_zero_cal    the same, linearly rescaled on the training folds
  llm_few         LLM with k rated examples taken from the training folds only
  human_one       one lay reader vs the mean of the other readers (human reference; not a model)
"""
import math
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

TIER_NAMES = {0: "normal / ruled out", 1: "incidental", 2: "follow-up", 3: "possibly serious"}
STAMP = ""   # optional text printed in the corner of every figure

# ------------------------------------------------------------------ word rules (same as prepare_sentences.py)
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
CLAUSE_BREAK = re.compile(r"[.;:]|,\s*(?:but|however|although|though|with|and)\b|\b(?:but|however|although|though|except)\b",
                          re.I)

# ------------------------------------------------------------------ the fixed alarm lexicon
# How alarming a word SOUNDS in everyday English (0 = neutral, 3 = frightening), written from general
# knowledge before any model was run. It is deliberately not fitted to the ratings. Negated words
# ("no mass") count 0. Reassuring words count negative.
ALARM_LEXICON = {
    # frightening
    r"cancer\w*|malignan\w*|metasta\w*|neoplas\w*|tumou?r\w*|carcinoma": 3.0,
    r"mass(?:es)?": 3.0, r"pneumothora\w*|collapsed lung": 3.0, r"cavitar\w*|cavit(?:y|ies)": 2.5,
    r"lesions?": 2.5, r"pneumonia|infection\w*|infectious": 2.5, r"edema|oedema|fluid overload": 2.5,
    r"heart failure|chf": 3.0, r"embol\w*|clot\w*": 3.0, r"aneurysm\w*|dissection": 3.0,
    r"tuberculosis|\btb\b": 2.5, r"fractures?|broken": 2.0, r"collapse\w*": 2.0,
    r"enlarge\w*|cardiomegaly": 2.0, r"effusions?|fluid": 2.0, r"consolidat\w*": 2.0,
    r"nodul\w*|nodes?|lymphadenopath\w*": 2.0, r"opacit\w*|density|densities|shadow\w*": 1.5,
    r"infiltrat\w*": 2.0, r"airspace disease|disease": 2.0, r"emphysema|copd": 2.0,
    r"hernia\w*": 1.5, r"atelecta\w*": 1.5, r"abnormal\w*": 1.5, r"scar\w*|fibro\w*": 1.5,
    r"granulom\w*": 1.0, r"calcifi\w*|calcinosis": 1.0, r"thicken\w*": 1.0, r"hyperinflat\w*|hyperexpan\w*": 1.0,
    r"degenerat\w*|spondylo\w*|osteophyt\w*": 0.5, r"scolio\w*|kyphos\w*|curvature": 0.5,
    r"tortu\w*|atheroscler\w*": 0.5, r"elevat\w*": 0.5,
    r"acute|urgent|worsen\w*|increas\w*|progress\w*|new": 1.0,
    # reassuring
    r"normal|unremarkable|within normal limits|clear|intact|negative": -1.0,
    r"stable|unchanged|healed|old|resolved|improv\w*": -0.5,
}
_LEX = [(re.compile(r"\b(?:" + k + r")\b", re.I), w) for k, w in ALARM_LEXICON.items()]


def _negated(sentence, start, end):
    """NegEx-style: is the word at sentence[start:end] negated within its clause?"""
    left = sentence[:start]
    cut = [m.end() for m in CLAUSE_BREAK.finditer(left)]
    clause_left = left[cut[-1]:] if cut else left
    if NEG_BEFORE.search(clause_left):
        return True
    right = sentence[end:]
    m = CLAUSE_BREAK.search(right)
    clause_right = right[:m.start()] if m else right
    return bool(NEG_AFTER.match(clause_right.strip()) or NEG_AFTER.search(clause_right[:40]))


def lexicon_score(sentence, use_negation=True, use_modifiers=True):
    """Raw (unscaled) alarm score from the fixed word list."""
    s = str(sentence)
    taken, pos, neg_words = [], [], 0.0
    for rx, w in _LEX:
        for m in rx.finditer(s):
            if any(m.start() < b and a < m.end() for a, b in taken):
                continue                       # this stretch of text already counted
            taken.append((m.start(), m.end()))
            if w < 0:
                neg_words += w
            elif not (use_negation and _negated(s, m.start(), m.end())):
                pos.append(w)
    # the most alarming word dominates; further worrying words add a little
    score = (max(pos) + 0.25 * (sum(pos) - max(pos))) if pos else 0.0
    score += 0.5 * max(neg_words, -2.0)
    if use_modifiers and pos:
        score += 0.4 * bool(HEDGE.search(s)) - 0.5 * bool(SMALL.search(s)) + 0.5 * bool(LARGE.search(s))
    return score


# ------------------------------------------------------------------ jargon
def jargon_share(sentence):
    """Share of words (4+ letters) that are rare in everyday English (wordfreq Zipf < 3)."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return np.nan
    words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", str(sentence)) if w.upper() != "XXXX"]
    if not words:
        return 0.0
    return float(np.mean([zipf_frequency(w, "en") < 3.0 for w in words]))


# ------------------------------------------------------------------ data
def load_report(path):
    """Read main_report.xlsx; return (sentences, ratings, info)."""
    xl = pd.ExcelFile(path)
    need = {"per_sentence", "ratings_long"}
    missing = need - set(xl.sheet_names)
    if missing:
        raise ValueError(f"this file has no tab(s) {sorted(missing)}: is it main_report.xlsx from notebook 2?")
    ps = xl.parse("per_sentence")
    rl = xl.parse("ratings_long")
    info = {"file_raters": rl.rater.nunique()}
    if "raters" in xl.sheet_names:
        rr = xl.parse("raters")
        if "included" in rr.columns:
            inc = rr.included.astype(str).str.lower().isin(["true", "1", "yes"])
            keep = set(rr.loc[inc, "rater"])
            dropped = sorted(rr.loc[~inc, "rater"].astype(str))
            info["dropped_raters"] = dropped
            rl = rl[rl.rater.isin(keep)]
    rl = rl[(rl.kind == "main") & rl.alarm.notna()].copy()
    rl["alarm"] = pd.to_numeric(rl.alarm, errors="coerce")
    rl = rl[rl.alarm.between(1, 9)]
    agg = rl.groupby("item_id").alarm.agg(lay_mean="mean", lay_sd="std", n_ratings="size").reset_index()
    ps = ps[ps.kind == "main"] if "kind" in ps.columns else ps
    keep_cols = [c for c in ["item_id", "sentence", "tier", "primary_finding", "positive_findings",
                             "negated_findings", "hedged", "small_words", "large_words", "old_words",
                             "new_words", "n_words", "share_not_understood"] if c in ps.columns]
    df = ps[keep_cols].merge(agg, on="item_id", how="inner")
    df = df[df.tier.notna()].copy()
    df["tier"] = df.tier.astype(int)
    for c in ["hedged", "small_words", "large_words", "old_words", "new_words"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1", "yes"])
    pos = df.get("positive_findings", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    negf = df.get("negated_findings", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["negation"] = (negf != "") & (pos == "")          # "No effusion" type sentences
    df["jargon"] = df.sentence.map(jargon_share)
    if df.jargon.notna().any():
        df["jargon_heavy"] = df.jargon >= df.jargon.quantile(2 / 3)
    df = df.sort_values("item_id").reset_index(drop=True)
    rl = rl[rl.item_id.isin(df.item_id)]
    info.update(sentences=len(df), raters=rl.rater.nunique(), ratings=len(rl),
                per_sentence=len(rl) / max(len(df), 1), min_per_sentence=int(df.n_ratings.min()))
    return df, rl, info


def make_folds(df, n_folds=5, seed=42):
    from sklearn.model_selection import StratifiedKFold
    fold = np.zeros(len(df), dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(skf.split(df, df.tier)):
        fold[te] = k
    return fold


# ------------------------------------------------------------------ simple predictors
def _linfit(x_tr, y_tr, x_te):
    a, b = np.polyfit(np.asarray(x_tr, float), np.asarray(y_tr, float), 1)
    return np.clip(a * np.asarray(x_te, float) + b, 1, 9)


def predict_tier_only(df, folds):
    out = np.zeros(len(df))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        means = df[tr].groupby("tier").lay_mean.mean()
        out[te] = df.tier[te].map(means).fillna(df.lay_mean[tr].mean()).values
    return out


def _extra_rows(extra, folds, k):
    """Positions in `extra` (columns row, text) whose source sentence is in test fold k."""
    if extra is None:
        return np.array([], dtype=int)
    return np.where(folds[extra.row.values] == k)[0]


def predict_lexicon(df, folds, extra=None, **kw):
    """extra: optional DataFrame (row = position of the source sentence in df, text = edited sentence);
    each edited sentence is scored by the model of the fold that held out its source sentence."""
    raw = df.sentence.map(lambda s: lexicon_score(s, **kw)).values
    out = np.zeros(len(df))
    ex_raw = extra.text.map(lambda s: lexicon_score(s, **kw)).values if extra is not None else None
    ex_out = np.zeros(len(extra)) if extra is not None else None
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        out[te] = _linfit(raw[tr], df.lay_mean[tr], raw[te])
        e = _extra_rows(extra, folds, k)
        if len(e):
            ex_out[e] = _linfit(raw[tr], df.lay_mean[tr], ex_raw[e])
    return (out, raw) if extra is None else (out, raw, ex_out)


def predict_tfidf_ridge(df, folds, extra=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    out = np.zeros(len(df))
    text = df.sentence.str.replace("XXXX", " ", regex=False)
    ex_out = np.zeros(len(extra)) if extra is not None else None
    top_words = {}
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             RidgeCV(alphas=np.logspace(-2, 2, 20)))
        pipe.fit(text[tr], df.lay_mean[tr])
        out[te] = np.clip(pipe.predict(text[te]), 1, 9)
        e = _extra_rows(extra, folds, k)
        if len(e):
            ex_out[e] = np.clip(pipe.predict(extra.text.iloc[e].str.replace("XXXX", " ", regex=False)), 1, 9)
        vec, rdg = pipe[0], pipe[1]
        for w, c in zip(vec.get_feature_names_out(), rdg.coef_):
            top_words.setdefault(w, []).append(c)
    coefs = pd.Series({w: np.mean(c) for w, c in top_words.items() if len(c) == len(np.unique(folds))})
    return (out, coefs.sort_values()) if extra is None else (out, coefs.sort_values(), ex_out)


def human_one_vs_rest(rl):
    """Each single rating vs the mean of the OTHER raters of the same sentence (pooled)."""
    g = rl.groupby("item_id").alarm
    s, n = g.transform("sum"), g.transform("size")
    ok = n >= 2
    rest = (s - rl.alarm) / (n - 1)
    return rl.alarm[ok].values.astype(float), rest[ok].values.astype(float), rl.item_id[ok].values


def split_half_reliability(rl, reps=200, seed=0):
    """Split each sentence's ratings in two random halves; Spearman-Brown corrected correlation."""
    rng = np.random.default_rng(seed)
    groups = [g.values.astype(float) for _, g in rl.groupby("item_id").alarm if len(g) >= 2]
    rs = []
    for _ in range(reps):
        a, b = [], []
        for v in groups:
            v = rng.permutation(v)
            h = len(v) // 2
            a.append(v[:h].mean()); b.append(v[h:].mean())
        r = np.corrcoef(a, b)[0, 1]
        rs.append(2 * r / (1 + r))
    return float(np.mean(rs))


# ------------------------------------------------------------------ BERT
def predict_bert(df, folds, model_name, seeds=(1, 2, 3), epochs=10, lr=2e-5, batch_size=16, max_len=64,
                 log=print, extra=None):
    """Fine-tune model_name as a regressor in each fold; average predictions over seeds."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    text = df.sentence.str.replace("XXXX", "[masked]", regex=False).tolist()
    enc = tok(text, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    y = torch.tensor(((df.lay_mean.values - 5.0) / 4.0), dtype=torch.float32)
    preds = np.zeros((len(seeds), len(df)))
    if extra is not None:
        ex_enc = tok(extra.text.str.replace("XXXX", "[masked]", regex=False).tolist(), padding="max_length",
                     truncation=True, max_length=max_len, return_tensors="pt")
        ex_preds = np.zeros((len(seeds), len(extra)))

    def _predict(ids_all, am_all, rows):
        p = []
        for i in range(0, len(rows), 64):
            b = rows[i:i + 64]
            p.append(model(input_ids=ids_all[b].to(dev),
                           attention_mask=am_all[b].to(dev)).logits.squeeze(-1).float().cpu())
        return torch.cat(p).numpy() * 4.0 + 5.0
    for si, seed in enumerate(seeds):
        for k in np.unique(folds):
            torch.manual_seed(seed * 100 + int(k)); np.random.seed(seed * 100 + int(k))
            tr = np.where(folds != k)[0]; te = np.where(folds == k)[0]
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=1, problem_type="regression", ignore_mismatched_sizes=True).to(dev)
            ds = TensorDataset(enc["input_ids"][tr], enc["attention_mask"][tr], y[tr])
            dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(seed * 100 + int(k)))
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            total = epochs * len(dl)
            sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
            use_amp = dev == "cuda"
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            model.train()
            for _ in range(epochs):
                for ids, am, yy in dl:
                    ids, am, yy = ids.to(dev), am.to(dev), yy.to(dev)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        out = model(input_ids=ids, attention_mask=am).logits.squeeze(-1)
                    loss = torch.nn.functional.mse_loss(out.float(), yy)
                    opt.zero_grad(); scaler.scale(loss).backward()
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); sch.step()
            model.eval()
            with torch.no_grad():
                preds[si, te] = _predict(enc["input_ids"], enc["attention_mask"], te)
                e = _extra_rows(extra, folds, k)
                if len(e):
                    ex_preds[si, e] = _predict(ex_enc["input_ids"], ex_enc["attention_mask"], e)
            del model, opt
            if dev == "cuda":
                torch.cuda.empty_cache()
            log(f"  {model_name.split('/')[-1]}: seed {seed}, fold {k + 1} of {len(np.unique(folds))} done")
    per_seed = np.clip(preds, 1, 9)
    if extra is None:
        return per_seed.mean(0), per_seed
    return per_seed.mean(0), per_seed, np.clip(ex_preds, 1, 9).mean(0)


# ------------------------------------------------------------------ LLM
LLM_SYSTEM = ("You are an ordinary adult with no medical training. You have just received your own chest X-ray "
              "report and you are reading it on your own, before speaking to a doctor.")
LLM_QUESTION = ("Read this one sentence from your report. How worried would it make you feel?\n"
                "Use a scale from 1 to 9: 1 = not worried at all (close the report and forget it), "
                "5 = somewhat worried (ask a doctor about it this week), 7 = clearly worried (call the clinic soon), "
                "9 = very alarmed. If a word is unfamiliar, answer with how the sentence makes you FEEL.\n"
                "The letters XXXX stand for a word that was removed to protect privacy.")


def llm_messages(sentence, examples=()):
    msgs = [{"role": "system", "content": LLM_SYSTEM}]
    for ex_s, ex_y in examples:
        msgs.append({"role": "user", "content": f'{LLM_QUESTION}\n\nSentence: "{ex_s}"\n\nAnswer with one digit only.'})
        msgs.append({"role": "assistant", "content": str(int(ex_y))})
    msgs.append({"role": "user", "content": f'{LLM_QUESTION}\n\nSentence: "{sentence}"\n\nAnswer with one digit only.'})
    return msgs


def _load_causal_lm(cls, name, dtype, cuda):
    kw = {"device_map": "auto"} if cuda else {}
    try:
        return cls.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:                      # older transformers call it torch_dtype
        return cls.from_pretrained(name, torch_dtype=dtype, **kw)


class LLMScorer:
    """Loads an instruction-tuned causal LM; scores = expected value over the next-token digits 1-9."""

    def __init__(self, candidates, log=print):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()
        self.torch = torch
        last = None
        for name in candidates:
            try:
                log(f"  loading {name} ...")
                self.tok = AutoTokenizer.from_pretrained(name)
                self.tok.padding_side = "left"
                if self.tok.pad_token is None:
                    self.tok.pad_token = self.tok.eos_token
                dtypes = [torch.float16, torch.bfloat16] if torch.cuda.is_available() else [torch.float32]
                for dtype in dtypes:
                    self.model = _load_causal_lm(AutoModelForCausalLM, name, dtype, torch.cuda.is_available())
                    self.model.eval()
                    if self._healthy():
                        break
                    log(f"  {name} gave NaN in {dtype}; trying again in another precision")
                    del self.model
                    torch.cuda.empty_cache()
                else:
                    raise RuntimeError("the model gave NaN scores in every precision")
                self.name = name
                break
            except Exception as e:  # noqa: BLE001  (try the next model)
                last = e
                log(f"  could not load {name}: {type(e).__name__}: {str(e)[:200]}")
        else:
            raise RuntimeError(f"no LLM could be loaded; last error: {last}")
        self.digit_ids = []
        for d in range(1, 10):
            ids = self.tok.encode(str(d), add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(f"digit {d} is not a single token for {self.name}")
            self.digit_ids.append(ids[0])

    def _healthy(self):
        torch = self.torch
        enc = self.tok(["Hello, how are you?"], return_tensors="pt").to(next(self.model.parameters()).device)
        with torch.no_grad():
            return bool(torch.isfinite(self.model(**enc).logits.float()).all())

    def _prompt(self, msgs):
        kw = {}
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score(self, message_lists, batch_size=8):
        torch = self.torch
        exp, probs = [], []
        dev = next(self.model.parameters()).device
        for i in range(0, len(message_lists), batch_size):
            prompts = [self._prompt(m) for m in message_lists[i:i + batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            p = torch.softmax(logits[:, self.digit_ids], dim=-1).cpu().numpy()
            probs.append(p)
            exp.append(p @ np.arange(1, 10))
        return np.concatenate(exp), np.concatenate(probs)


def pick_examples(df, train_idx, k=8, seed=0):
    """k training-fold examples, spread over tiers and over the alarm range (never the test sentence)."""
    rng = np.random.default_rng(seed)
    tr = df.iloc[train_idx]
    per = max(1, k // 4)
    chosen = []
    for t in range(4):
        sub = tr[tr.tier == t].sort_values("lay_mean")
        if len(sub) == 0:
            continue
        # one from the lower and one from the upper half of this tier's alarm range, etc.
        parts = np.array_split(np.arange(len(sub)), per)
        for part in parts:
            if len(part):
                chosen.append(sub.index[rng.choice(part)])
    chosen = list(dict.fromkeys(chosen))[:k]
    rng.shuffle(chosen)
    return [(df.sentence[i], int(round(df.lay_mean[i]))) for i in chosen]


def predict_llm(df, folds, scorer, few_k=8, batch_size=8, log=print, extra=None):
    zero_msgs = [llm_messages(s) for s in df.sentence]
    zero, zero_p = scorer.score(zero_msgs, batch_size=batch_size)
    log("  zero-shot done")
    if extra is not None:
        ex_zero, _ = scorer.score([llm_messages(s) for s in extra.text], batch_size=batch_size)
        ex = {"llm_zero": ex_zero, "llm_zero_cal": np.zeros(len(extra)), "llm_few": np.zeros(len(extra))}
        log("  zero-shot on edited sentences done")
    zero_cal = np.zeros(len(df))
    few = np.zeros(len(df))
    for k in np.unique(folds):
        tr = np.where(folds != k)[0]; te = np.where(folds == k)[0]
        zero_cal[te] = _linfit(zero[tr], df.lay_mean.values[tr], zero[te])
        e = _extra_rows(extra, folds, k)
        if len(e):
            ex["llm_zero_cal"][e] = _linfit(zero[tr], df.lay_mean.values[tr], ex_zero[e])
        if few_k:
            examples = pick_examples(df, tr, k=few_k, seed=int(k))
            msgs = [llm_messages(df.sentence[i], examples) for i in te]
            few[te], _ = scorer.score(msgs, batch_size=max(1, batch_size // 2))
            if len(e):
                ex["llm_few"][e], _ = scorer.score([llm_messages(t, examples) for t in extra.text.iloc[e]],
                                                   batch_size=max(1, batch_size // 2))
            log(f"  few-shot fold {k + 1} of {len(np.unique(folds))} done")
    out = {"llm_zero": zero, "llm_zero_cal": zero_cal}
    if few_k:
        out["llm_few"] = few
    elif extra is not None:
        ex.pop("llm_few")
    return (out, zero_p) if extra is None else (out, zero_p, ex)


# ------------------------------------------------------------------ metrics
def _metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": np.mean(np.abs(p - y)), "RMSE": math.sqrt(np.mean((p - y) ** 2)),
            "Pearson r": stats.pearsonr(y, p)[0] if np.std(p) > 0 else np.nan,
            "Spearman rho": stats.spearmanr(y, p)[0] if np.std(p) > 0 else np.nan}


def bootstrap_metrics(y, p, reps=2000, seed=0, groups=None):
    """Point estimates and 95% CIs; resample sentences (or groups, e.g. sentence ids for human ratings)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    point = _metrics(y, p)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx_sets = [rng.integers(0, len(y), len(y)) for _ in range(reps)]
    else:
        ug, inv = np.unique(groups, return_inverse=True)
        members = [np.where(inv == g)[0] for g in range(len(ug))]
        idx_sets = []
        for _ in range(reps):
            pick = rng.integers(0, len(ug), len(ug))
            idx_sets.append(np.concatenate([members[g] for g in pick]))
    boot = pd.DataFrame([_metrics(y[i], p[i]) for i in idx_sets])
    out = {}
    for m, v in point.items():
        lo, hi = np.nanpercentile(boot[m], [2.5, 97.5])
        out[m] = v; out[m + " lo"] = lo; out[m + " hi"] = hi
    return out


def paired_mae_diff(y, p_a, p_b, reps=2000, seed=0):
    """MAE(a) - MAE(b) with a paired bootstrap 95% CI (negative = a is better)."""
    y, a, b = (np.asarray(v, float) for v in (y, p_a, p_b))
    d = np.abs(a - y) - np.abs(b - y)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return d.mean(), *np.percentile(bs, [2.5, 97.5])


def fmt_ci(v, lo, hi, nd=2):
    return f"{v:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


def performance_table(df, preds, labels, human=None, reference="lexicon"):
    rows = []
    for key in preds:
        m = bootstrap_metrics(df.lay_mean, preds[key])
        row = {"predictor": labels.get(key, key), "key": key}
        for name, nd in [("MAE", 2), ("RMSE", 2), ("Pearson r", 2), ("Spearman rho", 2)]:
            row[name] = fmt_ci(m[name], m[name + " lo"], m[name + " hi"], nd)
            row[name + " (value)"] = m[name]
        row["Spearman with tier"] = stats.spearmanr(df.tier, preds[key])[0]
        if reference in preds and key != reference:
            d, lo, hi = paired_mae_diff(df.lay_mean, preds[key], preds[reference])
            row[f"MAE vs {labels.get(reference, reference)}"] = fmt_ci(d, lo, hi)
        rows.append(row)
    if human is not None:
        y1, rest, gid = human
        m = bootstrap_metrics(rest, y1, groups=gid, reps=500)
        row = {"predictor": "One lay reader vs the other readers (human reference)", "key": "human_one"}
        for name in ["MAE", "RMSE", "Pearson r", "Spearman rho"]:
            row[name] = fmt_ci(m[name], m[name + " lo"], m[name + " hi"])
            row[name + " (value)"] = m[name]
        rows.append(row)
    rows.insert(0, {"predictor": "Lay readers (the target: mean of the readers)", "key": "lay",
                    "Spearman with tier": stats.spearmanr(df.tier, df.lay_mean)[0]})
    out = pd.DataFrame(rows)
    first = ["predictor", "key", "MAE", "RMSE", "Pearson r", "Spearman rho", "Spearman with tier"]
    first = [c for c in first if c in out.columns]
    return out[first + [c for c in out.columns if c not in first]]


def by_tier_table(df, preds, labels):
    rows = []
    for t in sorted(df.tier.unique()):
        m = df.tier == t
        row = {"tier": t, "tier name": TIER_NAMES.get(t, t), "sentences": int(m.sum()),
               "lay mean alarm": df.lay_mean[m].mean()}
        for key, p in preds.items():
            row[f"{labels.get(key, key)}: mean"] = np.mean(p[m])
            row[f"{labels.get(key, key)}: MAE"] = np.mean(np.abs(p[m] - df.lay_mean[m]))
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ gap analysis
def gap_flags(tier, alarm):
    tier, alarm = np.asarray(tier), np.asarray(alarm, float)
    worse = (tier <= 1) & (alarm >= 5)
    milder = (tier == 3) & (alarm <= 4)
    return np.where(worse, "sounds worse", np.where(milder, "sounds milder", ""))


def gap_analysis(df, preds, labels):
    """Where each source departs from the true severity tier.

    gap = score minus that source's own mean for the sentence's tier (so a source that is simply
    shifted up or down has no gap); 'flagged' uses the fixed rule of notebook 2
    (tier 0-1 rated 5 or more = sounds worse; tier 3 rated 4 or less = sounds milder).
    """
    lay = df.lay_mean.values
    lay_gap = lay - df.groupby("tier").lay_mean.transform("mean").values
    lay_flag = gap_flags(df.tier, lay)
    rows = [{"source": "Lay readers", "key": "lay",
             "Spearman with tier": stats.spearmanr(df.tier, lay)[0],
             "share of variance explained by tier": _eta2(df.tier, lay),
             "flagged: sounds worse": int((lay_flag == "sounds worse").sum()),
             "flagged: sounds milder": int((lay_flag == "sounds milder").sum())}]
    per_sent = df[["item_id", "sentence", "tier", "primary_finding", "lay_mean"]].copy()
    per_sent["lay_gap"] = lay_gap
    per_sent["lay_flag"] = lay_flag
    for key, p in preds.items():
        p = np.asarray(p, float)
        g = p - pd.Series(p).groupby(df.tier.values).transform("mean").values
        f = gap_flags(df.tier, p)
        tp = int(((f != "") & (f == lay_flag)).sum())
        prec = tp / max((f != "").sum(), 1)
        rec = tp / max((lay_flag != "").sum(), 1)
        in_gap = lay_flag != ""
        rows.append({"source": labels.get(key, key), "key": key,
                     "Spearman with tier": stats.spearmanr(df.tier, p)[0],
                     "share of variance explained by tier": _eta2(df.tier, p),
                     "flagged: sounds worse": int((f == "sounds worse").sum()),
                     "flagged: sounds milder": int((f == "sounds milder").sum()),
                     "gap follows lay gap (Pearson r)": stats.pearsonr(lay_gap, g)[0] if np.std(g) > 0 else np.nan,
                     "finds lay gap sentences: precision": prec, "recall": rec,
                     "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                     "MAE on lay gap sentences": np.mean(np.abs(p[in_gap] - lay[in_gap])) if in_gap.any() else np.nan,
                     "MAE on other sentences": np.mean(np.abs(p[~in_gap] - lay[~in_gap]))})
        per_sent[f"{key}"] = p
        per_sent[f"{key}_gap"] = g
        per_sent[f"{key}_flag"] = f
    return pd.DataFrame(rows), per_sent


def _eta2(group, y):
    y = np.asarray(y, float)
    g = pd.Series(y).groupby(np.asarray(group))
    between = sum(len(v) * (v.mean() - y.mean()) ** 2 for _, v in g)
    return between / np.sum((y - y.mean()) ** 2)


FEATURES = [("hedged", "hedged wording (may, likely, suggest...)"),
            ("small_words", "'small' words (small, mild, minimal...)"),
            ("large_words", "'large' words (large, marked, severe...)"),
            ("old_words", "'old/unchanged' words"),
            ("negation", "negated finding only ('No effusion')"),
            ("jargon_heavy", "jargon-heavy (top third of rare words)")]


def feature_bias_table(df, preds, labels):
    """Signed error (prediction minus lay mean) for sentences with and without each wording feature."""
    rows = []
    for col, name in FEATURES:
        if col not in df.columns:
            continue
        for val in (True, False):
            m = (df[col] == val).values
            if m.sum() == 0:
                continue
            row = {"feature": name, "present": "yes" if val else "no", "sentences": int(m.sum()),
                   "lay mean alarm": df.lay_mean[m].mean(),
                   "lay gap (vs tier mean)": (df.lay_mean - df.groupby("tier").lay_mean.transform("mean"))[m].mean()}
            for key, p in preds.items():
                row[f"{labels.get(key, key)}: bias"] = np.mean(np.asarray(p)[m] - df.lay_mean.values[m])
            rows.append(row)
    return pd.DataFrame(rows)


def largest_errors(df, preds, labels, n=10):
    rows = []
    for key, p in preds.items():
        err = np.asarray(p) - df.lay_mean.values
        for i in np.argsort(-np.abs(err))[:n]:
            rows.append({"predictor": labels.get(key, key), "item_id": df.item_id[i], "sentence": df.sentence[i],
                         "tier": df.tier[i], "lay mean": round(df.lay_mean[i], 2), "predicted": round(p[i], 2),
                         "error": round(err[i], 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
INK, MUTED, GRID = "#191919", "#666666", "#EEEEEE"
TIER_COLORS = ["#2a9d8f", "#8ab17d", "#e9c46a", "#e76f51"]
SERIES = ["#191919", "#257de0", "#f47230", "#7b4fb3", "#1e8e3e", "#c2185b", "#8d6e63", "#00838f", "#9e9d24"]


def _style(ax, ylim=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#BBBBBB")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(0.8, 9.2)


def _stamp(fig):
    if not STAMP:
        return
    fig.text(0.995, 0.005, STAMP, ha="right", va="bottom", fontsize=7, color="#d93025", alpha=0.8)


def fig_scatter(df, preds, labels):
    import matplotlib.pyplot as plt
    keys = list(preds)
    nc = min(3, len(keys)); nr = math.ceil(len(keys) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 3.2 * nr), dpi=110, squeeze=False)
    for ax, key in zip(axes.flat, keys):
        p = preds[key]
        for t in range(4):
            m = df.tier.values == t
            ax.scatter(df.lay_mean[m], p[m], s=9, alpha=0.55, lw=0, color=TIER_COLORS[t],
                       label=f"tier {t}")
        ax.plot([1, 9], [1, 9], color=MUTED, lw=0.8, ls="--")
        mm = _metrics(df.lay_mean, p)
        ax.set_title(f"{labels.get(key, key)}\nr = {mm['Pearson r']:.2f}, MAE = {mm['MAE']:.2f}", fontsize=9,
                     color=INK)
        ax.set_xlim(0.8, 9.2); _style(ax)
        ax.set_xlabel("lay mean alarm", fontsize=8, color=MUTED); ax.set_ylabel("predicted", fontsize=8, color=MUTED)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); _stamp(fig)
    return fig


def fig_tier_profiles(df, preds, labels):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=110)
    series = [("Lay readers", df.lay_mean.values)] + [(labels.get(k, k), np.asarray(v)) for k, v in preds.items()]
    n = len(series); width = 0.6
    for j, (name, y) in enumerate(series):
        off = -width / 2 + width * j / max(n - 1, 1)
        mus, los, his = [], [], []
        for t in range(4):
            v = y[df.tier.values == t]
            se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0
            mus.append(v.mean()); los.append(1.96 * se); his.append(1.96 * se)
        ax.errorbar(np.arange(4) + off, mus, yerr=[los, his], fmt="o-" if j == 0 else "o", ms=5 if j == 0 else 4,
                    lw=2 if j == 0 else 0.8, color=SERIES[j % len(SERIES)], label=name, capsize=2)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{t}\n{TIER_NAMES[t]}" for t in range(4)], fontsize=8)
    ax.set_xlabel("true severity (finding tier)", fontsize=9, color=MUTED)
    ax.set_ylabel("mean alarm (1-9), 95% CI", fontsize=9, color=MUTED)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); _stamp(fig)
    return fig


def fig_gap_sentences(per_sent, preds, labels, max_rows=40):
    import matplotlib.pyplot as plt
    g = per_sent[per_sent.lay_flag != ""].copy()
    if g.empty:
        return None
    g = g.sort_values(["lay_flag", "lay_mean"]).head(max_rows)
    fig, ax = plt.subplots(figsize=(9, 0.26 * len(g) + 1.3), dpi=110)
    y = np.arange(len(g))
    for j, key in enumerate(preds):
        ax.scatter(g[key], y, s=16, marker="|" if j else "x", color=SERIES[(j + 1) % len(SERIES)],
                   label=labels.get(key, key), zorder=2)
    ax.scatter(g.lay_mean, y, s=34, color=INK, label="Lay readers", zorder=3)
    lab = [f"[t{t}] {s[:58]}{'...' if len(s) > 58 else ''}" for t, s in zip(g.tier, g.sentence)]
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=6.5)
    cut = (g.lay_flag == g.lay_flag.iloc[0]).sum()
    if 0 < cut < len(g):
        ax.axhline(cut - 0.5, color="#BBBBBB", lw=0.8)
    ax.set_xlim(0.8, 9.2); ax.set_xlabel("alarm (1-9)", fontsize=9, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_title("Sentences whose lay alarm departs from their finding tier\n"
                 "(sounds milder: tier 3 rated 4 or less; sounds worse: tier 0-1 rated 5 or more)",
                 fontsize=9, color=INK)
    h = fig.get_figheight()
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.55 / h, 1, 1)); _stamp(fig)
    return fig


def fig_feature_bias(fb, labels_order):
    import matplotlib.pyplot as plt
    yes = fb[fb.present == "yes"].reset_index(drop=True)
    if yes.empty:
        return None
    cols = [c for c in yes.columns if c.endswith(": bias")]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(yes) + 1.4), dpi=110)
    y = np.arange(len(yes))
    for j, c in enumerate(cols):
        off = (j - (len(cols) - 1) / 2) * 0.1
        ax.scatter(yes[c], y + off, s=22, color=SERIES[(j + 1) % len(SERIES)], label=c.replace(": bias", ""))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([f"{f}\n(n = {n})" for f, n in zip(yes.feature, yes.sentences)], fontsize=7)
    ax.set_xlabel("mean error: predicted minus lay alarm (points)", fontsize=9, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.invert_yaxis()
    fig.tight_layout(); _stamp(fig)
    return fig


# ------------------------------------------------------------------ export and plain-words summary
def export_excel(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"note": [
            "All predictions are out-of-fold: each sentence is predicted by a model that never saw it in training.",
            "Target = mean lay alarm (1-9) of the included raters. Tier = finding tier 0-3 from the MeSH-based list."]}
        ).to_excel(xw, sheet_name="README", index=False)
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)


def plain_summary(perf, gap, labels):
    """A few sentences in plain words for the person (HTML list items)."""
    m = perf[perf.key.isin([k for k in labels if k != "tier_only"])].dropna(subset=["MAE (value)"])
    lines = []
    if m.empty:
        return lines
    best = m.sort_values("MAE (value)").iloc[0]
    lines.append(f"Best predictor: <b>{best.predictor}</b>, off by {best['MAE (value)']:.2f} points on average "
                 f"(1-9 scale), correlation {best['Pearson r (value)']:.2f} with the lay mean.")
    wl = perf[perf.key == "lexicon"]
    if len(wl):
        lines.append(f"The fixed alarm word list is off by {wl['MAE (value)'].iloc[0]:.2f} points "
                     f"(correlation {wl['Pearson r (value)'].iloc[0]:.2f}).")
    to = perf[perf.key == "tier_only"]
    if len(to):
        lines.append(f"Knowing only the true severity tier gives {to['MAE (value)'].iloc[0]:.2f} points: a model has to "
                     "beat this to show it captures wording, not just the finding.")
    hu = perf[perf.key == "human_one"]
    if len(hu):
        lines.append(f"One single lay reader vs the other readers: off by {hu['MAE (value)'].iloc[0]:.2f}, correlation "
                     f"{hu['Pearson r (value)'].iloc[0]:.2f} (a human reference point, not a ceiling).")
    g = gap[gap.key != "lay"].dropna(subset=["recall"])
    g = g[g.key != "tier_only"]
    if len(g):
        b = g.sort_values("F1", ascending=False).iloc[0]
        nlay = int(gap.loc[gap.key == "lay", ["flagged: sounds worse", "flagged: sounds milder"]].sum(axis=1).iloc[0])
        lines.append(f"Of the {nlay} sentences where lay alarm departs from the tier, <b>{b.source}</b> finds the most: "
                     f"recall {b.recall:.0%}, precision {b['finds lay gap sentences: precision']:.0%}.")
    return lines