# Pixel Probe selective-classification study

Companion to the unmodified `app.py`. Python 3.12, standard library only. It creates no files, makes no external requests and uses no subprocess.

## Usage

    python3 study.py --bench     # compact JSON, target under 4 s
    python3 study.py 8000        # dashboard at http://127.0.0.1:8000/ (GET /api/demo for JSON)
    python3 -m unittest test_study

`digits.tra`, `fresh.tra` and `digits.tes` must sit next to `app.py`.

## Protocol

- Gallery: first 20 non-zero rows per class of `digits.tra` (200). Calibration: the next 10 per class (100).
- Validation: `fresh.tra`, 10 per class (100). Evaluation: first 10 per class of `digits.tes` (100).
- Exact-pixel duplicates across or within splits are dropped (priority gallery, calibration, validation, test) and counted in `removed_exact_pixel_duplicates`. The unit test asserts zero on the supplied files.
- Prediction: plurality vote over `app.Engine` multiprobe LSH top-5. Raw confidence is votes/5, and an empty result abstains and counts as wrong.
- Calibration (calibration split only): per vote-count bin, `(correct + 4*prior) / (n + 4)`. Brier before and after is reported for calibration (in-sample) and validation, then for test after the freeze.
- Threshold (validation only): the smallest t on a 0.00..1.00 grid with accepted error rate <= 0.02 and >= 30 accepted. If none qualifies, the study abstains on everything.
- `freeze()` receives no test data, and test labels are first read after it returns. A unit test shows that changing them leaves the frozen state and its digest identical.
- Reported on test: coverage, accepted errors, rejected errors, correct answers lost, the no-abstain baseline, and Wilson 95% intervals.

## Dashboard

The frozen benchmark is shown separately and is never changed. The `threshold` slider (0..1, step .01) is exploratory: it uses test labels, so it is not a benchmark. It shows accepted errors as thumbnails. `Export JSON` saves the frozen results plus the current exploratory view.

## Limitations

- The data is tiny, and only five distinct confidence levels exist, so the threshold choice is coarse and noisy.
- The datasets were used in earlier projects, so they are not globally unseen. No writer-independence claim is made.
- Choosing the smallest feasible threshold on 100 validation rows is optimistic, and the test error may exceed the target. Wilson intervals are descriptive and give no guarantee.
- Downside: abstaining discards correct answers, which is reported as `correct_lost`. Calibrated Brier on the calibration split is in-sample.
- Timing is wall-clock pure Python.

## Attribution and status

Written by Claude Code (Anthropic) at the user's request. It was written without executing anything, so the tests and the 4 s target are unverified until you run them. Data: UCI Optdigits, Alpaydin and Kaynak, doi:10.24432/C50P49, CC BY 4.0.
