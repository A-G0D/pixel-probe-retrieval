# Pixel Probe Lab

An interactive, versioned, incrementally updated LSH index lab. It is a companion to `app.py`: `lab.py` imports `app.py` (parsing, data selection, `Engine` hashing, `unit`, `dot`, constants) and does not modify it. State is separate; the lab never touches the `app.py` index.

## Usage

Files needed in one directory: `app.py`, `lab.py`, `digits.tra`, `digits.tes`.

    python3 lab.py 8000        # then open http://127.0.0.1:8000/
    python3 -m unittest test_lab -v

Python 3 standard library only. Serves on 127.0.0.1 only. No files are written, no subprocesses, no external requests.

## What it does

- Gallery: the 300 rows chosen by `app.load_app` (30 per class). Gallery ID = 0-based index in that list and is stable. The first 240 (g0..g239) start active.
- Queries: up to 100 rows from `digits.tes` as selected by `app.load_app`, minus any pixel-identical to a gallery row, zero images and duplicates.
- Index: 8 bits, 6 tables, seed 7 (`app.py` constants). Hash planes and centering mean are fixed from the first 240 gallery rows and never change, so inserts and deletes only edit buckets (sorted ID lists). Nothing is rebuilt.
- Evaluation: against the current active gallery, exact cosine top-5 versus Hamming-1 multiprobe LSH with exact rerank. Reports recall@5 and class P@5 (missing items count as wrong), candidates, empty probes, and a verdict (Strong >= 90% recall, Moderate >= 70%, else Weak; the verdict also states the candidate fraction).
- Measurements are reported separately: initial build, last update, exact scan, probe (hash plus bucket lookup), rerank, with per-query min/p50/p90/p95/max/mean.
- Buttons: `insert` adds the next inactive row (lowest ID, so removed rows are restored first), `delete` removes the selected gallery row (click a neighbour thumbnail to select it), `flag` marks or clears the selected query (`q`), `export` downloads the displayed state as JSON, `reload` refetches.
- Annotations are bound to the index version at which they were made; after any index change they are shown as stale. Annotations do not change the version.
- Export contains results, active IDs, active-ID digest, decisions, and the full version history (each entry has the active-ID digest, so the active set is reproducible from "first 240 IDs plus replayed inserts/deletes"). `results_digest` covers active IDs and results, excluding timing.

## API

- `GET /api/demo`: current state (version 0 on startup).
- `POST /api/insert` `{expected_version, id?}`, `POST /api/delete` `{expected_version, id}`, `POST /api/flag` `{expected_version, query, decision: "flagged"|"cleared"}`.

Writes require header `X-Pixel-Lab: 1`, `Content-Type: application/json`, a matching Host, and (if present) a same-origin Origin. No CORS headers are sent. Bodies are limited to 512 bytes with strict field types. A mismatched `expected_version` returns 409 and changes nothing; so do conflicts (inserting an active ID, deleting an inactive one) and out-of-range input (400). Limits: 500 index operations per run (429 after), at least 10 active rows. Mutation and evaluation run under one lock.

## Limitations

- Tiny benchmark (300 gallery images, at most 100 queries of 8x8 digits); it says little about large-scale ANN behaviour.
- Timings are single-run wall-clock measurements of pure Python, noisy, and cached per version: reloading the same version shows the same timings. Update times are for single operations.
- The hash function is frozen at the initial 240 rows; after many updates the centering may no longer match the active gallery. Parameters were not tuned.
- State is in memory and lost on restart. One shared state per server process, not per browser tab; the version check is what protects concurrent tabs.
- If every probed bucket is empty a query returns nothing and scores zero (no fallback).

## Data attribution

Optical Recognition of Handwritten Digits (Optdigits), E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, doi:10.24432/C50P49, licensed CC BY 4.0. The data files are not bundled here.

## Authorship

Written by Claude (Sonnet 5.5) via Claude Code from the user's specification and the existing `app.py`. The code and tests were not executed by the author while writing; run the unit tests and review before relying on any result.
