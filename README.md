# The alarm gap

Code and data for the paper **"Perceived alarm versus clinical severity in chest radiograph reports: A lay-annotated
benchmark for transformer-based language models"** (submitted to *JASIST*).

We asked 24 lay readers how worried each of 600 chest X-ray report sentences would make them (1-9 scale,
2,880 ratings in an overlapping design). We then compared that alarm with the clinical weight of the finding
(a four-level finding tier), and tested how well a word list, a learned word list, fine-tuned encoders
(Bio_ClinicalBERT, RoBERTa) and an instruction-tuned LLM (Qwen3-4B) predict it. We also ran wording ablations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DrNiranjanKumar/alarm-gap/blob/main/notebooks/reproduce_paper.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25336170.svg)](https://doi.org/10.5281/zenodo.25336170)

## Reproduce the paper in one go

Open `notebooks/reproduce_paper.ipynb` in Google Colab (badge above), choose a **T4 GPU** runtime and
click **Runtime > Run all**. The notebook:

1. downloads the IU X-ray (Open-i) reports and restores the sentence text (`scripts/rebuild_sentences.py`);
2. rebuilds the agreement and alarm-gap analysis from `data/` (`scripts/make_report.py`), which takes about 1 minute;
3. trains and evaluates all predictors and runs the wording ablations, which takes about 45 minutes on a T4.

Phase 1 and the word-list models reproduce the paper's numbers exactly. GPU fine-tuning and LLM scoring are
not bit-for-bit deterministic, so those numbers may differ in the second decimal. The outputs of the run
reported in the paper are in `results/`.

To run locally instead (Python 3.10+):

```bash
pip install -r requirements.txt          # plus PyTorch for phases 2-3
python scripts/rebuild_sentences.py      # or: --reports indiana_reports.csv
python scripts/make_report.py            # writes main_report.xlsx (phase 1)
```

## Where each table and figure comes from

Table and figure numbers follow the submitted manuscript. Result files are in `results/`. The file names
come from the analysis notebook, so `table1_performance.csv` is paper Table 3, and so on.

| Paper | Result file | Code |
|---|---|---|
| Table 1, rater sample and reliability | `phase1_agreement/summary.csv`, `data/raters.csv` | `src/main_agreement.py` (`build_report`) |
| Table 2, mixed model of lay alarm | `phase1_agreement/model_preview.csv` | `src/main_agreement.py` |
| Figure 1, alarm by finding tier | `phase1_agreement/figures/fig_gap_by_tier.png`, `gap_by_tier.csv` | `src/plot_gap.py` |
| Figure 2, X-ray examples | not in repo (uses Open-i images) | `xray_figure/make_xray_figure.py`, `xray_figure/xray_examples.csv` |
| Figure 3, hedged vs plain wording | `phase1_agreement/figures/fig_gap_hedged.png`, `gap_by_feature.csv` | `src/plot_gap.py` |
| The 29 gap sentences (text and Table 5) | `phase1_agreement/gap_examples.csv` | `src/main_agreement.py` |
| Table 3, prediction of lay alarm | `phase2_models/table1_performance.csv` / `.tex` | `src/alarm_models.py` |
| Figure 4, predicted vs lay alarm | `phase2_models/figures/fig1_predicted_vs_lay.png` | `src/alarm_models.py` |
| Table 4, alarm by tier per model | `phase2_models/table2_by_tier.csv` | `src/alarm_models.py` |
| Table 5, departure from the tier | `phase2_models/table3_gap.csv`, `gap_per_sentence.csv` | `src/alarm_models.py` |
| Figure 5, the 29 gap sentences | `phase2_models/figures/fig3_gap_sentences.png` | `src/alarm_models.py` |
| Table 6, signed error by wording feature | `phase2_models/table4_wording.csv` | `src/alarm_models.py` |
| Table 7, wording ablations | `phase3_ablations/table5_wording_edits.csv`, `edited_sentences.csv` | `src/alarm_ablation.py` |
| Figure 6, change per wording edit | `phase3_ablations/figures/fig5_wording_edits.png` | `src/alarm_ablation.py` |
| Table 8, word-list component ablation | `phase3_ablations/table6_word_list_parts.csv` | `src/alarm_ablation.py` |
| Table 9, error types among gap sentences | `phase3_ablations/table7_gap_error_types.csv`, `gap_sentences.csv` | `src/alarm_ablation.py` |
| Out-of-fold predictions of every model | `phase2_models/predictions.csv` | `src/alarm_models.py` |
| Extra figures (not in the paper) | `phase2_models/figures/fig2_alarm_by_tier.png`, `fig4_wording_bias.png` | `src/alarm_models.py` |

Sentence-text columns were removed from the released result files (see Data below). `item_id` links every
row to `data/sentences.csv`.

## Repository layout

```
data/            sentence keys (no Open-i text), pilot key, ratings, rater checks, demographics summary  -> data/README.md
results/         every table (CSV) and figure of the paper run
src/
  prepare_sentences.py   split IU X-ray reports into sentences; finding detection, negation, tiers, wording flags
  main_sheets.py         stratified sampling of the 600 sentences and the 25 overlapping rating sheets
  main_agreement.py      rater checks and exclusion rules, Krippendorff's alpha, reliability, alarm gap, mixed model
  plot_gap.py            Figures 1 and 3
  alarm_models.py        predictors, 5-fold cross-validation, Tables 3-6, Figures 4-5
  alarm_ablation.py      wording edits, word-list ablation, gap error types, Tables 7-9, Figure 6
scripts/
  rebuild_sentences.py   restore sentence text from your own copy of the Open-i reports
  make_report.py         rebuild main_report.xlsx (phase 1) from data/
notebooks/
  reproduce_paper.ipynb       Colab: everything from the released data
  alarm_gap_all_in_one.ipynb  Colab: the notebook used for the paper (starts from the raw rating workbooks, not released)
  1_make_main_sheets.ipynb    Colab: sampling and rating-sheet generation used before data collection
xray_figure/     Figure 2 from the Open-i images (script, Colab notebook, the six example sentences)
```

## Data

- **Ratings** (`data/ratings.csv`): all 3,144 ratings by the 24 included raters (2,880 on study sentences,
  plus anchors, attention checks and test-retest repeats). Raters appear only as codes (`S01A`...). Free-text
  answers and individual demographics are not released.
- **Sentences** (`data/sentences.csv`): tier, findings, wording flags, design block, source report ID and a
  SHA-256 fingerprint for each sentence. **The report text itself is not redistributed**, because the IU X-ray
  collection is licensed CC BY-NC-ND 4.0. `scripts/rebuild_sentences.py` restores it from your own download.
- **Open-i reports and images**: download them from the
  [Open-i service of the U.S. National Library of Medicine](https://openi.nlm.nih.gov/faq) (`NLMCXR_reports.tgz`,
  `NLMCXR_png.tgz`) or the Kaggle mirror *Chest X-rays (Indiana University)* (`indiana_reports.csv`,
  `indiana_projections.csv`, `images/`). The rebuild script also tries the Hugging Face mirror `ykumards/open-i`.

Exclusion rules (fixed before analysis): sheets without consent are not read; a rater is excluded who rated
fewer than half of their sentences, failed both attention checks, had a rank correlation below 0.20 with the
other raters, or reported clinical training. Rater S02A was excluded under the attention-check rule (see
`data/raters.csv`).

The planned plain-language rewrite study described in the paper is still collecting data; its materials will
be added in a later release.

## Licence

Code: MIT (`LICENSE`). Ratings, keys and results: CC BY 4.0. Open-i text and images: not included,
CC BY-NC-ND 4.0. Details in `DATA_LICENSE.md`.

## Citation

Code and data: https://doi.org/10.5281/zenodo.25336170 (archived on Zenodo). See `CITATION.cff` (GitHub shows a "Cite this repository" button). Please also cite the source collection:
Demner-Fushman et al. (2016), *JAMIA* 23(2), 304-310, https://doi.org/10.1093/jamia/ocv080.
