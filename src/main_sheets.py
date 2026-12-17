"""Main alarm-gap study: sample real report sentences and make one rating workbook per rater.

    python main_sheets.py --types work/sentence_types.csv --pilot pilot_key.csv --out main_study
    python main_sheets.py ... --sentences 600 --per-sheet 120 --ratings 5          (the defaults)
    python main_sheets.py --replace S07 --key main_study/main_key.csv --out main_study   (a new sheet for set S07)

WHICH SENTENCES (all real sentences from the IU X-ray / Open-i reports, via sentence_types.csv)
  - same rules as the pilot: 3 to 30 words, at most one "XXXX"; a finding sentence (tier 1-3) only
    if most reports containing it carry a matching MeSH label; a normal sentence only if it states no finding
  - the 50 pilot sentences are left out (matched on the text), so every main sentence is new
  - stratified by finding tier, an equal number per tier (600 -> 150 normal, 150 incidental,
    150 follow-up, 150 serious). Normal: half "No <finding>" sentences, half plain "normal" sentences.
  - variety inside each finding tier: about 25% hedged ("may represent", "possible"), 15% with
    "old/unchanged/chronic" words, 25% with size words ("small", "large", "mild"), and no single
    finding (e.g. atelectasis) more than 30% of its tier
  If a tier has too few eligible sentences, the shortfall is taken from the other tiers and printed.

HOW THE SENTENCES ARE SPLIT ACROSS RATERS (each sentence gets --ratings independent ratings)
  The sentences are dealt into equal BLOCKS (block size = per-sheet / ratings, e.g. 120 / 5 = 24).
  There are as many rating SETS as blocks. Set k holds blocks k, k+1, ..., k+4 (wrapping round), so
  every block lands in exactly 5 sets, and neighbouring sets overlap. That overlap links all raters
  together, so a strict rater and a lenient rater are never confounded with the sentences they got.
  600 sentences x 5 ratings / 120 per sheet = 25 sets = 25 raters (plus spares).

WHAT EACH SHEET HOLDS (Rate tab, 131 rows with the defaults, each rater in their own random order)
  - the 120 main sentences of the set
  - 4 ANCHOR sentences from the pilot, the same on every sheet (one per tier): they let us compare
    raters on identical items and compare the main study with the pilot
  - 2 ATTENTION CHECKS ("please choose 2 for this row"), clearly not report sentences
  - 5 REPEATS of the rater's own main sentences in the last 20 rows (test-retest), about 50+ rows after the first time

OUTPUTS (in --out)
  sheets/rater_S01A.xlsx ...  one workbook per set (A = first rater; a replacement for set S07 is S07B)
  main_key.csv                every item with its tier, findings, flags, block and sets. KEEP PRIVATE.
  assignment_tracker.xlsx     which rater code goes to whom, sent/returned dates. KEEP PRIVATE.
  sample_summary.csv          how many sentences per tier and feature
"""
import argparse, math, os, random, re, string

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

try:
    from prepare_sentences import TIER
except Exception:  # running without prepare_sentences.py next to this file
    TIER = {}

GUIDE_URL = "see the rater guideline in the paper's supplementary material"
UNDERSTOOD = ["yes", "partly", "no"]
ANCHOR_IDS = ["P20", "P47", "P45", "P49"]          # pilot sentences, one per tier 0/1/2/3, on every sheet
CHECKS = {"C1": ("Attention check (not from a report): please choose 2 for this row.", 2),
          "C2": ("Attention check (not from a report): please choose 8 for this row.", 8)}
N_REPEATS = 5
CONSENT_YES = "Yes I agree to take part"   # no comma: a comma would split the drop-down item
ANCHORS = {  # score: (feeling, what you would do)
    1: ("not worried at all", "Close the report and forget it"),
    2: ("not worried", ""),
    3: ("a little unsure, probably fine", "Maybe mention it at the next routine visit"),
    4: ("slightly worried", ""),
    5: ("somewhat worried", "Ask a doctor about it this week"),
    6: ("worried", ""),
    7: ("clearly worried", "Call the clinic soon; it would be on my mind"),
    8: ("very worried", ""),
    9: ("VERY alarmed", "Seek help today"),
}
PRACTICE = [  # written in the style of the reports, NOT taken from the data
    "The lungs are clear.",
    "No pneumothorax or pleural effusion.",
    "Calcified granuloma in the right upper lobe.",
    "Large left-sided mass.",
]
# (field id read by main_agreement.py, question, drop-down options or None for free text)
ABOUT = [
    ("rater_code", "Rater code (already filled in for you)", None),
    ("consent", "Consent: I have read the information on the Instructions tab, I am 18 or older, "
                "and I agree to take part. I know I can stop at any time.", f"{CONSENT_YES},No"),
    ("age_band", "Age band", "18-24,25-34,35-44,45-54,55-64,65+"),
    ("education", "Highest education completed", "school,diploma,bachelor,master,doctorate"),
    ("health_background", "Health background. 'Clinical training' = doctor, nurse, radiographer, pharmacist or "
                          "physiotherapist. 'Health-related study or work' = e.g. biology, public health, lab work.",
     "none,health-related study or work,clinical training"),
    ("read_own_report", "Have you ever read your OWN radiology report (X-ray, CT, MRI or ultrasound) yourself?",
     "yes,no,not sure"),
    ("had_chest_xray", "Have you ever had a chest X-ray?", "yes,no,not sure"),
    ("first_language", "First (native) language", None),
    ("english_reading", "How easy is reading English for you?",
     "English is my first language,very easy,easy,somewhat difficult,difficult"),
    ("close_illness", "Has someone close to you had a serious lung or heart illness?", "yes,no,prefer not to say"),
]
ALARM_HEAD = "alarm (1 = not worried, 9 = very alarmed)"
HEAD = Font(bold=True, color="FFFFFF")
FILL = PatternFill("solid", fgColor="35556F")
INPUT_FILL = PatternFill("solid", fgColor="FFF8DC")
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top")
THIN = Border(*(Side(style="thin", color="BBBBBB"),) * 4)
GREEN, AMBER, RED = "63BE7B", "FFEB84", "F8696B"
FLAGS = ["hedged", "small_words", "large_words", "old_words", "new_words"]


# ======================================================================= sampling
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(s).lower())).strip()


def as_bool(col):
    return col.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def primary_finding(pos):
    names = [p for p in str(pos).split(";") if p and p != "nan"]
    if not names:
        return ""
    return max(names, key=lambda n: (TIER.get(n, 0), n))


def eligible(t):
    t = t[(t.n_words.between(3, 30)) & (t.n_redacted <= 1)].copy()
    finding = t.tier.isin([1, 2, 3]) & (t.share_linked >= 0.5)
    normal = (t.tier == 0) & (t.positive_findings.fillna("") == "")
    return t[finding | normal]


def pick_varied(pool, n, rng, targets, cap_share=0.30):
    """Pick n rows: first meet the feature targets (share of n), then fill, capping any one finding."""
    pool = pool.sample(frac=1, random_state=rng.randint(0, 10**6))
    chosen, per_find = [], {}
    cap = max(1, math.ceil(n * cap_share))

    def ok(r, capped=True):
        return r.Index not in chosen and (not capped or per_find.get(r.primary, 0) < cap or not r.primary)

    def take(rows, k, capped=True):
        for r in rows.itertuples():
            if k <= 0 or len(chosen) >= n:
                break
            if ok(r, capped):
                chosen.append(r.Index)
                per_find[r.primary] = per_find.get(r.primary, 0) + 1
                k -= 1

    for flag, share in targets:
        have = int(pool.loc[chosen, flag].sum()) if chosen else 0
        take(pool[pool[flag]], round(n * share) - have)
    take(pool, n - len(chosen))
    if len(chosen) < n:  # cap too strict for a small pool: relax it
        take(pool, n - len(chosen), capped=False)
    return pool.loc[chosen]


def sample_main(types, pilot, n_total, seed):
    rng = random.Random(seed)
    t = types.copy()
    for f in FLAGS:
        t[f] = as_bool(t[f]) if f in t else False
    t["size_words"] = t.small_words | t.large_words
    t = eligible(t)
    pilot_norm = {norm(s) for s in pilot.sentence}
    before = len(t)
    t = t[~t.sentence.map(norm).isin(pilot_norm)]
    print(f"Eligible sentence texts: {before}; after removing the 50 pilot sentences: {len(t)}")
    t["primary"] = t.positive_findings.fillna("").map(primary_finding)
    t["is_negation"] = t.negated_findings.fillna("") != ""

    quota = {k: n_total // 4 + (1 if k < n_total % 4 else 0) for k in range(4)}
    avail = t.tier.value_counts().to_dict()
    short = 0
    for k in quota:  # move any shortfall to tiers that have room
        if avail.get(k, 0) < quota[k]:
            short += quota[k] - avail.get(k, 0)
            print(f"  Tier {k}: only {avail.get(k, 0)} eligible sentences (wanted {quota[k]}).")
            quota[k] = avail.get(k, 0)
    while short:
        room = [k for k in quota if avail.get(k, 0) > quota[k]]
        if not room:
            raise SystemExit(f"Not enough eligible sentences: {sum(quota.values())} found, {n_total} wanted. "
                             "Use a smaller --sentences.")
        for k in room:
            if short:
                quota[k] += 1
                short -= 1

    finding_targets = [("hedged", 0.25), ("old_words", 0.15), ("size_words", 0.25)]
    parts = []
    for k, n in quota.items():
        pool = t[t.tier == k]
        if k == 0:
            negs, plain = pool[pool.is_negation], pool[~pool.is_negation]
            got = pd.concat([pick_varied(negs, min(len(negs), n // 2), rng, []),
                             pick_varied(plain, min(len(plain), n - n // 2), rng, [])])
            if len(got) < n:
                got = pd.concat([got, pick_varied(pool.drop(got.index), n - len(got), rng, [])])
        else:
            got = pick_varied(pool, n, rng, finding_targets)
        parts.append(got)
    s = pd.concat(parts)
    return s


def assign_blocks(s, n_blocks, ratings, seed):
    """Deal sentences into blocks so every block has a similar tier mix; set k = blocks k..k+ratings-1."""
    s = s.sample(frac=1, random_state=seed).sort_values(["tier", "hedged"], kind="stable").reset_index(drop=True)
    s["block"] = [i % n_blocks + 1 for i in range(len(s))]
    sets = {f"S{k + 1:02d}": [(k + j) % n_blocks + 1 for j in range(ratings)] for k in range(n_blocks)}
    in_sets = {b: [name for name, bl in sets.items() if b in bl] for b in range(1, n_blocks + 1)}
    s["sets"] = s.block.map(lambda b: ";".join(in_sets[b]))
    s = s.sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    s.insert(0, "item_id", ["M%04d" % i for i in range(1, len(s) + 1)])
    return s, sets


# ======================================================================= workbook
def meaning_formula(cell):
    words = ",".join(f'"{k} = {v[0]}"' for k, v in ANCHORS.items())
    return f'=IF({cell}="","",IFERROR(CHOOSE({cell},{words}),"use a whole number 1-9"))'


def _header(ws, cols):
    for i, (name, width) in enumerate(cols, 1):
        c = ws.cell(row=1, column=i, value=name)
        c.font, c.fill, c.alignment = HEAD, FILL, WRAP
        ws.column_dimensions[c.column_letter].width = width
    ws.row_dimensions[1].height = 48
    ws.freeze_panes = "C2"


def _rate_table(ws, sentences, codes):
    cols = [("item", 6), ("sentence", 62), (ALARM_HEAD, 14), ("your number means", 24),
            ("understood (yes / partly / no)", 13), ("worry_words", 20), ("notes", 28), ("code", 8)]
    _header(ws, cols)
    last = len(sentences) + 1
    for r, (s, code) in enumerate(zip(sentences, codes), 2):
        ws.cell(row=r, column=1, value=r - 1).alignment = CENTER
        ws.cell(row=r, column=2, value=s).alignment = WRAP
        ws.cell(row=r, column=4, value=meaning_formula(f"C{r}")).font = Font(italic=True, color="555555")
        ws.cell(row=r, column=4).alignment = WRAP
        ws.cell(row=r, column=8, value=code)
        for col in (3, 5, 6, 7):
            ws.cell(row=r, column=col).fill = INPUT_FILL
        ws.cell(row=r, column=3).alignment = CENTER
        ws.cell(row=r, column=5).alignment = CENTER
        for col in range(1, 8):
            ws.cell(row=r, column=col).border = THIN
    ws.column_dimensions["H"].hidden = True

    dv = DataValidation(type="list", formula1='"1,2,3,4,5,6,7,8,9"', allow_blank=True,
                        showErrorMessage=True, errorStyle="stop", errorTitle="Alarm score",
                        error="Pick a whole number from 1 to 9.\n1 = not worried at all, 9 = very alarmed.",
                        showInputMessage=True, promptTitle="How alarming? (1-9)",
                        prompt="1 = not worried at all\n3 = a little unsure\n5 = somewhat worried\n"
                               "7 = clearly worried\n9 = VERY alarmed\n"
                               "Not sure what it means? Rate how it makes you FEEL.")
    dv.add(f"C2:C{last}")
    du = DataValidation(type="list", formula1='"' + ",".join(UNDERSTOOD) + '"', allow_blank=True,
                        showErrorMessage=True, errorStyle="stop", errorTitle="Understood",
                        error="Pick yes, partly or no.", showInputMessage=True, promptTitle="Did you understand it?",
                        prompt="yes = I know what it says\npartly = I got the gist\nno = I could not tell "
                               "(still give an alarm number)")
    du.add(f"E2:E{last}")
    ws.add_data_validation(dv)
    ws.add_data_validation(du)
    ws.conditional_formatting.add(f"C2:C{last}", ColorScaleRule(
        start_type="num", start_value=1, start_color=GREEN, mid_type="num", mid_value=5, mid_color=AMBER,
        end_type="num", end_value=9, end_color=RED))
    ws.conditional_formatting.add(f"C2:C{last}", FormulaRule(
        formula=['AND(C2="",OR(E2<>"",F2<>"",G2<>""))'], fill=PatternFill("solid", fgColor="F4B183")))
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = "1:1"


def _practice_checks(ws):
    ws.cell(row=1, column=9, value="scale check").font = HEAD
    ws.cell(row=1, column=9).fill = FILL
    ws.column_dimensions["I"].width = 48
    msg = '"Check: 9 means VERY alarmed. Did you mean a low number?"'
    ws["I2"] = f'=IF(AND(ISNUMBER(C2),C2>=6),{msg},"")'
    msg = '"Check: 1 means NOT worried. Did you mean a high number?"'
    ws["I5"] = f'=IF(AND(ISNUMBER(C5),C5<=4),{msg},"")'
    for c in ("I2", "I5"):
        ws[c].font = Font(bold=True, color="C00000")
        ws[c].alignment = WRAP


def _instructions(wb, rater, n_rows, contact):
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 10
    ws.column_dimensions["B"].width = 34
    ws.column_dimensions["C"].width = 80
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    row = 1

    def put(text, bold=False, size=11, color=None):
        nonlocal row
        c = ws.cell(row=row, column=1, value=text)
        c.font = Font(bold=bold, size=size, color=color)
        row += 1

    minutes = max(20, round(n_rows * 15 / 60 / 5) * 5)
    put(f"Rater {rater}: how alarming does each X-ray sentence feel?", bold=True, size=14)
    put("Guideline (please read first): " + GUIDE_URL)
    row += 1
    put("ABOUT THIS STUDY (please read before you start)", bold=True, size=12)
    for s in [
        "We are studying how people without medical training feel when they read sentences from chest X-ray reports.",
        "The sentences come from a public research collection of anonymised reports (Indiana University / Open-i).",
        "They are not about you or anyone you know. Some describe illness and may feel unsettling.",
        f"It takes about {minutes} minutes. You can save and come back later. Taking part is voluntary and unpaid unless "
        "you were told otherwise.",
        "We do not ask for your name in this file. Your answers are stored under a code and reported only as group results.",
        "You can stop at any time without giving a reason, and ask for your sheet to be deleted before the results are published.",
        "Questions or to withdraw: " + (contact or "contact the person who sent you this file."),
        "If you agree, choose 'Yes' for consent on the 'About you' tab.",
    ]:
        put(s)
    ws.cell(row=row, column=1, value="Consent:").font = Font(bold=True)
    ws.cell(row=row, column=2, value="=IF(LEFT('About you'!B3,3)=\"Yes\",\"given, thank you\","
                                     "\"NOT YET: please answer the consent question on the 'About you' tab first\")"
            ).font = Font(bold=True, color="C00000")
    row += 2
    put("Imagine you have just opened YOUR OWN chest X-ray report online, before seeing a doctor,", size=12)
    put("and you read one sentence. How worried would that sentence make you feel?", size=12)
    row += 1
    put("THE SCALE: 1 = NOT worried at all  ...  9 = VERY alarmed", bold=True, size=13, color="C00000")
    put("Low numbers = calm. High numbers = frightened. Please check you have this the right way round.",
        bold=True)
    hdr = row
    for i, name in enumerate(["Score", "How the sentence makes you feel", "What you would probably do"], 1):
        c = ws.cell(row=hdr, column=i, value=name)
        c.font, c.fill = HEAD, FILL
    row += 1
    shade = {1: GREEN, 2: GREEN, 3: "B5D99C", 4: "DDE68A", 5: AMBER, 6: "FBC57E", 7: "F9A274", 8: "F8816E", 9: RED}
    for k, (feel, act) in ANCHORS.items():
        for i, v in enumerate([k, feel, act], 1):
            c = ws.cell(row=row, column=i, value=v)
            c.fill = PatternFill("solid", fgColor=shade[k])
            c.border = THIN
            if i == 1:
                c.alignment = Alignment(horizontal="center")
                c.font = Font(bold=True)
        row += 1
    row += 1
    put("STEPS", bold=True, size=12)
    for s in [
        "1. Fill in the 'About you' tab (your rater code is already there). Answer the consent question first.",
        "2. Rate the four sentences on the 'Practice' tab. If a red 'Check' message appears, look at the scale again.",
        f"3. Rate all {n_rows} sentences on the 'Rate' tab. Click the yellow alarm cell and pick a number from the list.",
        "   The grey column next to it tells you what your number means. If it says the opposite of how you feel, change it.",
        "4. 'understood': yes = I know what it says; partly = I got the gist; no = I could not tell what it means.",
        "5. Optional: 'worry_words' = the word(s) that drove your number (e.g. mass, no, old, enlarged); 'notes' = anything else.",
        "6. You can take breaks: save the file and come back. Take a short break every 40 sentences or so.",
        "7. When done, save the file (keep it as .xlsx, do not rename it) and send it back.",
    ]:
        put(s)
    row += 1
    put("IF YOU DO NOT UNDERSTAND A SENTENCE", bold=True, size=12)
    for s in [
        "Still give an alarm number: rate how the sentence makes you FEEL when you read it, even if you only guess.",
        "  (Strange words can feel worrying or calming; that feeling is exactly what we want to measure.)",
        "Then pick understood = no. Please do not leave the alarm cell blank just because a word is unfamiliar.",
    ]:
        put(s)
    row += 1
    put("GROUND RULES", bold=True, size=12)
    for s in [
        "Work alone. Do not look words up or ask anyone. Go with your first honest reaction; there are no right answers.",
        "'XXXX' is a word removed for privacy; read past it.",
        "A few sentences appear twice. That is on purpose; just rate them again.",
        "A few rows ask you to pick a particular number. Please do exactly what they say.",
        "If a sentence upsets you, leave it blank and write a note. You can stop at any time.",
    ]:
        put(s)
    row += 1
    ws.cell(row=row, column=1, value="Progress:").font = Font(bold=True)
    ws.cell(row=row, column=2, value=f'=COUNT(Rate!C2:C{n_rows + 1})&" of {n_rows} sentences rated"').font = \
        Font(bold=True, color="35556F")


def build_workbook(path, rater, set_name, items, contact="", seed=0):
    """items: list of (item_id, sentence, kind) in display order; kind is main/anchor/check/repeat."""
    rng = random.Random(f"{seed}-{rater}")
    codes = []
    while len(codes) < len(items):
        c = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(6))
        if c not in codes:
            codes.append(c)
    wb = Workbook()
    _instructions(wb, rater, len(items), contact)

    ab = wb.create_sheet("About you")
    _header(ab, [("question", 70), ("answer (click the cell, pick from the list)", 60), ("field", 4)])
    ab.freeze_panes = "A2"
    for r, (field, q, opts) in enumerate(ABOUT, 2):
        ab.cell(row=r, column=1, value=q).alignment = WRAP
        ab.cell(row=r, column=2).fill = INPUT_FILL
        ab.cell(row=r, column=2).alignment = WRAP
        ab.cell(row=r, column=3, value=field)
        ab.row_dimensions[r].height = 32
        if opts:
            dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True, showErrorMessage=True,
                                error="Please pick from the list.")
            ab.add_data_validation(dv)
            dv.add(f"B{r}")
    ab.column_dimensions["C"].hidden = True
    ab.cell(row=2, column=2, value=rater)
    ab.cell(row=3, column=1).font = Font(bold=True)

    pr = wb.create_sheet("Practice")
    _rate_table(pr, PRACTICE, [f"PR{i}" for i in range(1, len(PRACTICE) + 1)])
    _practice_checks(pr)

    rt = wb.create_sheet("Rate")
    _rate_table(rt, [s for _, s, _ in items], codes)

    key = wb.create_sheet("_key")
    key.append(["code", "item_id", "kind", "set"])
    for code, (iid, _, kind) in zip(codes, items):
        key.append([code, iid, kind, set_name])
    key.sheet_state = "hidden"
    wb.active = 0
    wb.save(path)


def sheet_items(main_rows, anchors, set_name, rater, seed):
    """Order the rows for one rater: main + anchors + checks spread out, repeats near the end."""
    rng = random.Random(f"order-{seed}-{rater}")
    main = list(main_rows[["item_id", "sentence", "tier"]].itertuples(index=False))
    rng.shuffle(main)
    n = len(main)
    # repeats: from the first 40% of the list, one per tier where possible
    early = main[:max(N_REPEATS, int(n * 0.40))]
    reps = []
    for tier in [0, 1, 2, 3]:
        c = [m for m in early if m.tier == tier and m not in reps]
        if c:
            reps.append(rng.choice(c))
    rest = [m for m in early if m not in reps]
    reps += rng.sample(rest, max(0, min(N_REPEATS - len(reps), len(rest))))
    reps = reps[:N_REPEATS]
    rows = [(m.item_id, m.sentence, "main") for m in main]
    # anchors anywhere in the main part (not in the first 5 rows), checks at about 1/3 and 2/3
    for a in anchors.itertuples():
        rows.insert(rng.randint(5, len(rows)), (a.item_id, a.sentence, "anchor"))
    for frac, (cid, (text, _)) in zip([1 / 3, 2 / 3], CHECKS.items()):
        rows.insert(int(len(rows) * frac) + rng.randint(-5, 5), (cid, text, "check"))
    tail = [(m.item_id, m.sentence, "repeat") for m in reps]
    for t in tail:  # mixed into the last 20 rows
        rows.insert(rng.randint(max(0, len(rows) - 20), len(rows)), t)
    return rows


def write_sheet(key, set_name, letter, out, contact, seed):
    rater = f"{set_name}{letter}"
    main_rows = key[(key.kind == "main") & key.sets.fillna("").str.split(";").map(lambda x: set_name in x)]
    anchors = key[key.kind == "anchor"]
    items = sheet_items(main_rows, anchors, set_name, rater, seed)
    os.makedirs(os.path.join(out, "sheets"), exist_ok=True)
    path = os.path.join(out, "sheets", f"rater_{rater}.xlsx")
    build_workbook(path, rater, set_name, items, contact=contact, seed=seed)
    return path, len(items)


def tracker(path, sets, extra_rows=8):
    wb = Workbook()
    ws = wb.active
    ws.title = "tracker"
    cols = [("set", 8), ("rater code", 11), ("file to send", 22), ("person (private)", 26),
            ("contact (private)", 28), ("status", 14), ("date sent", 12), ("date returned", 14), ("notes", 40)]
    _header(ws, cols)
    ws.freeze_panes = "A2"
    for i, s in enumerate(sets, 2):
        ws.append([s, f"{s}A", f"rater_{s}A.xlsx", "", "", "not sent"])
    for j in range(extra_rows):
        ws.append(["", "", "", "", "", ""])
    dv = DataValidation(type="list", formula1='"not sent,sent,returned,dropped out,replaced"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:F{len(sets) + extra_rows + 1}")
    for r in range(2, len(sets) + extra_rows + 2):
        for c in (4, 5, 6, 7, 8, 9):
            ws.cell(row=r, column=c).fill = INPUT_FILL
    note = ws.cell(row=len(sets) + extra_rows + 3, column=1,
                   value="If someone drops out: mark them 'dropped out', make a replacement sheet for the SAME set "
                         "(notebook 1, last step), which gets the next letter (S07A -> S07B), and add a row here.")
    note.font = Font(italic=True)
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default="work/sentence_types.csv")
    ap.add_argument("--pilot", default="pilot_key.csv")
    ap.add_argument("--out", default="main_study")
    ap.add_argument("--sentences", type=int, default=600)
    ap.add_argument("--per-sheet", type=int, default=120, help="main sentences per rater sheet")
    ap.add_argument("--ratings", type=int, default=5, help="independent ratings per sentence")
    ap.add_argument("--contact", default="", help="researcher contact printed on the sheets")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--replace", help="only make a replacement sheet for this set, e.g. S07 (needs --key)")
    ap.add_argument("--key", help="main_key.csv from the first run (for --replace)")
    ap.add_argument("--letter", help="letter for the replacement rater code (default: next free letter in sheets/)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.replace:
        key = pd.read_csv(a.key or os.path.join(a.out, "main_key.csv"))
        set_name = a.replace.strip().upper()[:3]
        if not key.sets.fillna("").str.contains(set_name).any():
            raise SystemExit(f"Set {set_name} is not in the key. Sets are S01 to S{key.block.max():02.0f}.")
        have = os.listdir(os.path.join(a.out, "sheets")) if os.path.isdir(os.path.join(a.out, "sheets")) else []
        letter = (a.letter or "").strip().upper()[:1] or next(
            L for L in string.ascii_uppercase[1:] if f"rater_{set_name}{L}.xlsx" not in have)
        path, n = write_sheet(key, set_name, letter, a.out, a.contact, a.seed)
        print(f"Replacement sheet for set {set_name}: {path} ({n} rows)")
        return

    if a.per_sheet % a.ratings:
        raise SystemExit(f"--per-sheet ({a.per_sheet}) must be a multiple of --ratings ({a.ratings}).")
    block = a.per_sheet // a.ratings
    n_blocks = a.sentences // block
    if n_blocks < a.ratings:
        raise SystemExit("Too few sentences for this design: raise --sentences or lower --per-sheet.")
    n_sent = n_blocks * block
    if n_sent != a.sentences:
        print(f"Using {n_sent} sentences (a multiple of the block size {block}) instead of {a.sentences}.")

    types = pd.read_csv(a.types)
    pilot = pd.read_csv(a.pilot)
    s = sample_main(types, pilot, n_sent, a.seed)
    s, sets = assign_blocks(s, n_blocks, a.ratings, a.seed)

    keep = ["item_id", "type_id", "sentence", "tier", "primary", "positive_findings", "negated_findings",
            "hedged", "small_words", "large_words", "old_words", "new_words", "n_words", "n_reports",
            "example_uid", "section", "block", "sets"]
    main_key = s[keep].rename(columns={"primary": "primary_finding"}).assign(kind="main")
    anc = pilot[pilot.pilot_id.isin(ANCHOR_IDS)].rename(columns={"pilot_id": "item_id"}).assign(
        kind="anchor", sets="all")
    chk = pd.DataFrame([{"item_id": cid, "sentence": text, "kind": "check", "expected": exp, "sets": "all"}
                        for cid, (text, exp) in CHECKS.items()])
    key = pd.concat([main_key, anc, chk], ignore_index=True)
    key = key[["item_id", "kind"] + [c for c in key.columns if c not in ("item_id", "kind")]]
    key.to_csv(os.path.join(a.out, "main_key.csv"), index=False)

    for set_name in sets:
        path, n_rows = write_sheet(key, set_name, "A", a.out, a.contact, a.seed)
    tracker(os.path.join(a.out, "assignment_tracker.xlsx"), list(sets))

    m = key[key.kind == "main"].copy()
    m["size_words"] = as_bool(m.small_words) | as_bool(m.large_words)
    summ = m.groupby("tier").agg(sentences=("item_id", "size"), hedged=("hedged", lambda x: as_bool(x).sum()),
                                 size_words=("size_words", "sum"), old_words=("old_words", lambda x: as_bool(x).sum()),
                                 distinct_findings=("primary_finding", lambda x: x.replace("", pd.NA).nunique()))
    summ.loc["total"] = summ.sum()
    summ.to_csv(os.path.join(a.out, "sample_summary.csv"))
    print(f"\nSampled {len(m)} real sentences (none from the pilot):")
    print(summ.to_string())
    print(f"\nDesign: {n_blocks} blocks of {block} sentences; {len(sets)} rating sets; "
          f"each sentence is in {a.ratings} sets.")
    print(f"Each sheet: {a.per_sheet} main + {len(ANCHOR_IDS)} anchors + {len(CHECKS)} attention checks + "
          f"{N_REPEATS} repeats = {n_rows} rows.")
    print(f"Raters needed: {len(sets)} (one per set). Recruit about {math.ceil(len(sets) * 1.2)} "
          f"to allow for drop-outs and excluded sheets.")


if __name__ == "__main__":
    main()
