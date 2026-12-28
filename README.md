# Pixel Probe

A small local tool for inspecting approximate nearest-neighbour search on 8x8 handwritten digit images. It compares an exhaustive exact-cosine baseline against seeded random-hyperplane LSH, with and without Hamming-1 multiprobe. A single-page UI lets you step through individual queries and see which exact neighbours the index missed.

## Run

```
python3 app.py 8000
python3 -m unittest -v test_app
```

Python 3.12, standard library only. The server binds to `127.0.0.1` only, makes no outbound calls, writes no files, and uses no subprocesses. Put `digits.tra` and `digits.tes` next to `app.py`. They are read-only inputs. Open `http://127.0.0.1:8000/`.

## Data and attribution

Optical Recognition of Handwritten Digits (Optdigits), E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, doi:10.24432/C50P49, licensed CC BY 4.0. Each row has 64 integer pixels (8x8, row-major, 0..16) followed by the digit 0..9, with no header.

- Gallery: the first 30 rows per class of `digits.tra` (300 images).
- Demo queries: the first 10 rows per class of `digits.tes` (100 images).
- The code is MIT licensed (LICENSE supplied separately). The data remains under CC BY 4.0.

## Method

- Hashing: 6 tables x 8 random hyperplanes (Gaussian, `random.Random(7)`) over gallery-mean-centred pixels. Multiprobe also probes every bucket within Hamming distance 1 in each table (9 buckets per table instead of 1).
- Rerank: candidates are the union across tables, scored by exact cosine on L2-normalised raw pixels. Ties break by gallery order.
- No fallback: if all probed buckets are empty, the result is empty and counts as zero recall.
- Baseline: exhaustive cosine over the whole gallery.
- Metrics: recall@5 against the exact top-5 IDs, class precision@5 (missing results count as wrong), mean unique candidates and share of the gallery, probes and empty probes per query, zero-candidate queries, and measured build and query times.
- Parameters were fixed before any query results were seen (bits is roughly log2 of the gallery size). Nothing was tuned on the queries.
- Imports exclude queries whose pixels exactly match a gallery image (checked first) and then duplicate queries (first kept). Both counts are reported.
- The digest is a SHA-256 over the deterministic result: provenance, params, counts, metrics, gallery and per-query output. Timing is excluded because it varies between runs.

## API

- `GET /api/demo` returns the demo evaluation as JSON. It is computed once and cached.
- `POST /api/evaluate` takes a raw UTF-8 CSV body of at most 131072 bytes and 500 rows. Validation is strict: 65 ASCII integers per row, pixels 0..16, digit 0..9, no header, no all-zero images. Errors return `{"error": ...}` with status 400, 413 or 411.

The UI posts automatically when you pick a file. An error clears the view and disables export, so a stale result cannot be exported.

## Limitations

- The benchmark is tiny (300 gallery images, at most 500 queries), so results are indicative only and cannot show large-scale ANN behaviour.
- Timings are single-run, pure-Python wall-clock figures. They are noisy and not comparable to optimised libraries. Build time is measured once at server start, and the demo timings are cached from the first computation.
- Class precision measures label agreement, not recognition accuracy.
- Request handling is serialised by a lock so measurements do not overlap. Host-header checking guards against DNS rebinding, but this is not a hardened public server.
- If the data files are missing or malformed, the UI shows the error and does not fabricate results.

## Authorship

This code, its tests and this README were written by Claude (Anthropic) through Claude Code in response to a specification. When this text was produced, the code had not been executed and the tests had not been run, and no independent human review has taken place. Run the tests and check the output yourself before relying on any of it.
