# Data codebook

All files are UTF-8 CSV. Licence: CC BY 4.0 (see `../DATA_LICENSE.md`). No Open-i report text is included.

## `sentences.csv` (606 rows): the study items

| column | meaning |
|---|---|
| `item_id` | `M0001`-`M0600` study sentences, `P20` `P45` `P47` `P49` anchor sentences (on every sheet), `C1` `C2` attention checks |
| `kind` | `main`, `anchor` or `check` |
| `type_id` | distinct-sentence ID from `src/prepare_sentences.py` (`sentence_types.csv`) |
| `example_uid`, `section` | IU X-ray report the sentence was taken from (`CXR253`) and its section (`findings` / `impression`) |
| `text_sha16`, `norm_sha16` | first 16 hex digits of SHA-256 of the exact text / of the lower-cased text with punctuation removed |
| `sentence` | empty for Open-i sentences (restore with `scripts/rebuild_sentences.py`); text for the attention checks |
| `tier` | finding tier: 0 normal / ruled out, 1 incidental, 2 follow-up, 3 possibly serious (authors' scheme, see paper) |
| `primary_finding`, `positive_findings`, `negated_findings` | findings detected in the sentence (`;`-separated, MeSH-style names) |
| `hedged`, `small_words`, `large_words`, `old_words`, `new_words` | wording flags (True/False) |
| `n_words` | words in the sentence |
| `n_reports` | number of reports in the collection containing this sentence |
| `block`, `sets` | design: block (1-25) and the five rating sets that contain the sentence |
| `expected` | correct answer for an attention check |

## `ratings.csv` (3,144 rows): every rating by the 24 included raters

| column | meaning |
|---|---|
| `rater` | rater code (`S01A`...; `S02A` excluded, not in this file) |
| `set` | rating set (sheet) |
| `item_id` | see `sentences.csv` |
| `kind` | `main` (2,880 ratings), `anchor` (96), `check` (48), `repeat` (120: the rater's own sentence shown again for test-retest) |
| `alarm` | "How worried would this sentence make you?" 1 = not worried at all ... 9 = very worried |
| `understood` | did the rater understand the sentence: `yes`, `partly`, `no` |

## `raters.csv` (25 rows): rater quality checks and inclusion

One row per returned sheet (25). `included` = used in the analysis; `reason` = why not. Columns: ratings
given (`main_rated`, `share_rated`), the rater's `mean` and `sd`, `scale_points_used`, `corr_with_others`
(Spearman with the mean of the other raters of the same sentences), `offset_vs_others`, `attention_passed`,
`practice_scale_flag`, `retest_mean_abs_diff`, `share_not_understood`, `health_background`.
Rater `S02A` was excluded by a rule fixed before analysis because both attention checks were failed in the
sheet as first returned; the check columns describe the sheet as analysed.

## `demographics_summary.csv`
Counts and shares of the 24 included raters by age band, education, health background, whether they had read
one of their own radiology reports, had a chest X-ray, and English reading ease.

## `sentence_means.csv` (600 rows)
Per study sentence: `tier`, `mean_alarm`, `sd`, `n` ratings, `median`, `share_not_understood` (share of `no`).
This is the target that the models in phase 2 predict.

## `pilot_sentences.csv` (50 rows)
The 50 pilot sentences (`P01`-`P50`), stored like `sentences.csv` (no text, fingerprints only). They were left
out of the main sample; four of them are the anchors. Used by `notebooks/1_make_main_sheets.ipynb`.
