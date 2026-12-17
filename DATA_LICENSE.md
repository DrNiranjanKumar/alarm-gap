# Data licence

| What | Licence |
|---|---|
| Code (`src/`, `scripts/`, `notebooks/`, `xray_figure/`) | MIT (see `LICENSE`) |
| Lay ratings, sentence keys, tiers, rater quality-control table, aggregated demographics, results tables (`data/`, `results/`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| IU X-ray (Open-i) report text and chest X-ray images | **not included**; [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), from the U.S. National Library of Medicine |

## Why the report text is not in this repository

The sentences come from the Indiana University chest X-ray collection distributed by Open-i
(Demner-Fushman et al., 2016). That collection is licensed CC BY-NC-ND 4.0, which does not allow
redistribution of adapted material. This repository therefore stores each sentence only as

- the report it came from (`example_uid`, for example `CXR253`) and its section (`findings` or `impression`), and
- a fingerprint: the first 16 hex digits of the SHA-256 of the exact sentence text (`text_sha16`) and of a
  lower-cased, punctuation-free version (`norm_sha16`).

`scripts/rebuild_sentences.py` splits your own copy of the reports exactly as the study did and restores the
600 study sentences and 4 anchor sentences by their fingerprints. Do not commit the restored file
(`data/sentences_with_text.csv` is in `.gitignore`).

The two attention-check rows (`C1`, `C2`) were written by the authors and are included as text.

The figures in `results/` and in the paper quote short sentence excerpts for illustration, with attribution,
as in the paper itself.

## Rater privacy

Raters are identified only by study codes (`S01A` to `S25A`). Free-text answers (worry words, notes),
individual demographic answers and file names are not released; `data/demographics_summary.csv` gives counts
for the included raters only.

## Citing the source data

Demner-Fushman, D., Kohli, M. D., Rosenman, M. B., Shooshan, S. E., Rodriguez, L., Antani, S., Thoma, G. R.,
& McDonald, C. J. (2016). Preparing a collection of radiology examinations for distribution and retrieval.
*Journal of the American Medical Informatics Association, 23*(2), 304-310. https://doi.org/10.1093/jamia/ocv080
