#!/usr/bin/env python3
"""Pixel Probe selective-classification study; companion to the unmodified app.py.
Usage: python3 study.py --bench   |   python3 study.py PORT   (127.0.0.1 only, stdlib only, writes no files)
Written by Claude Code (Anthropic) at the user's request; see STUDY.md."""
import hashlib, http.server, json, math, os, secrets, sys, threading, time
import app

HERE = app.HERE
ERR_TARGET, MIN_SUPPORT, SHRINK, Z = 0.02, 30, 4.0, 1.96  # predeclared before any run
GRID = [i / 100 for i in range(101)]
JSON = "application/json; charset=utf-8"


def wilson(k, n, z=Z):
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rt(x):
    return None if x is None else round(x, 4)


def sha(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pick(rows, lo, hi):
    """Per class, keep non-zero rows whose within-class file-order index k satisfies lo <= k < hi."""
    cnt, out = [0] * 10, []
    for r in rows:
        if any(r[1]):
            k = cnt[r[2]]
            cnt[r[2]] += 1
            if lo <= k < hi:
                out.append(r)
    return out


def load(base=HERE):
    raw = {}
    for f in ("digits.tra", "fresh.tra", "digits.tes"):
        with open(os.path.join(base, f), "rb") as fh:
            b = fh.read()
        raw[f] = (app.parse_rows(b.decode("utf-8")), hashlib.sha256(b).hexdigest())
    tra, fresh, tes = raw["digits.tra"][0], raw["fresh.tra"][0], raw["digits.tes"][0]
    sp = {"gallery": pick(tra, 0, 20), "cal": pick(tra, 20, 30), "val": pick(fresh, 0, 10), "test": pick(tes, 0, 10)}
    return sp, {f: v[1] for f, v in raw.items()}


def dedupe(sp):
    """Drop rows whose pixels already appeared in an earlier split (priority gallery>cal>val>test) or earlier in the same split."""
    seen, out, removed = set(), {}, {}
    for name in ("gallery", "cal", "val", "test"):
        keep = []
        for r in sp[name]:
            if r[1] not in seen:
                seen.add(r[1])
                keep.append(r)
        out[name], removed[name] = keep, len(sp[name]) - len(keep)
    return out, removed


def features(eng, rows):
    """Plurality vote over multiprobe LSH top-5. Uses pixels only, never labels."""
    out = []
    for _, p, _l in rows:
        top, _ = eng.lsh(p, app.unit(p), True)
        s = {}
        for ns, i in top:
            c = s.setdefault(eng.labels[i], [0, 0.0])
            c[0] += 1
            c[1] -= ns
        pred = max(s, key=lambda c: (s[c][0], s[c][1], -c)) if s else None
        out.append({"pred": pred, "votes": s[pred][0] if s else 0})
    return out


def conf(x, cal=None):
    return x["votes"] / app.K if cal is None else cal[x["votes"]]


def brier(cs, oks):
    return round(sum((c - o) ** 2 for c, o in zip(cs, oks)) / len(cs), 6) if cs else None


def oks_of(feats, labels):
    return [x["pred"] == l for x, l in zip(feats, labels)]


def calibrate(feats, labels):
    """Binned shrinkage: per vote-count bin, (correct + S*prior) / (n + S). Calibration split only."""
    ok = oks_of(feats, labels)
    prior = sum(ok) / len(ok)
    cals, ns = [0.0], [0]
    for v in range(1, app.K + 1):
        idx = [j for j, x in enumerate(feats) if x["votes"] == v]
        cals.append(round((sum(ok[j] for j in idx) + SHRINK * prior) / (len(idx) + SHRINK), 6))
        ns.append(len(idx))
    return {"prior": round(prior, 6), "shrink": SHRINK, "cal": cals, "n_per_bin": ns}


def choose(confs, oks, has):
    """Smallest grid threshold whose accepted set meets the error target and minimum support; None = abstain-all."""
    for t in GRID:
        a = [o for c, o, h in zip(confs, oks, has) if h and c + 1e-9 >= t]
        if len(a) >= MIN_SUPPORT and (len(a) - sum(a)) / len(a) <= ERR_TARGET:
            return t
    return None


def summarize(confs, feats, labels, t):
    n, a, ae, rc, re_ = len(labels), 0, 0, 0, 0
    for c, x, l in zip(confs, feats, labels):
        ok = x["pred"] == l
        if t is not None and x["pred"] is not None and c + 1e-9 >= t:
            a += 1
            ae += not ok
        else:
            rc += ok
            re_ += not ok
    return {"n": n, "accepted": a, "accepted_errors": ae, "rejected": n - a, "rejected_errors": re_,
            "correct_lost": rc, "coverage": rt(a / n if n else 0), "coverage_wilson95": wilson(a, n),
            "accepted_error_rate": rt(ae / a if a else None), "accepted_error_wilson95": wilson(ae, a),
            "baseline_no_abstain_errors": ae + re_, "baseline_error_rate": rt((ae + re_) / n if n else 0)}


def freeze(fc, lc, fv, lv):
    """Takes only gallery-side calibration and validation data; test data cannot reach this function."""
    tab = calibrate(fc, lc)
    cc, cv = [conf(x, tab["cal"]) for x in fc], [conf(x, tab["cal"]) for x in fv]
    okc, okv = oks_of(fc, lc), oks_of(fv, lv)
    t = choose(cv, okv, [x["pred"] is not None for x in fv])
    fr = {"rule": f"smallest t in 0.00..1.00 (step .01) with validation accepted error rate <= {ERR_TARGET} and >= {MIN_SUPPORT} accepted; otherwise abstain on everything",
          "calibration": tab, "threshold": t, "fallback_abstain_all": t is None,
          "brier": {"calibration_in_sample": {"before": brier([conf(x) for x in fc], okc), "after": brier(cc, okc)},
                    "validation": {"before": brier([conf(x) for x in fv], okv), "after": brier(cv, okv)}},
          "validation": summarize(cv, fv, lv, t)}
    fr["digest"] = sha(fr)
    return fr


def run(sp):
    t0 = time.perf_counter()
    eng = app.Engine(sp["gallery"], {})
    lab = lambda k: [r[2] for r in sp[k]]
    fr = freeze(features(eng, sp["cal"]), lab("cal"), features(eng, sp["val"]), lab("val"))
    ft, lt = features(eng, sp["test"]), lab("test")  # test labels are first read here, after the freeze
    cal = fr["calibration"]["cal"]
    ct = [conf(x, cal) for x in ft]
    test = summarize(ct, ft, lt, fr["threshold"])
    ok = oks_of(ft, lt)
    test["brier_before"], test["brier_after"] = brier([conf(x) for x in ft], ok), brier(ct, ok)
    items = [{"label": l, "pred": x["pred"], "raw": conf(x), "cal": c, "px": app.hexpx(r[1])}
             for r, x, l, c in zip(sp["test"], ft, lt, ct)]
    return {"frozen": fr, "test": test, "items": items, "elapsed_s": round(time.perf_counter() - t0, 3)}


def study(base=HERE):
    sp, shas = load(base)
    sp, removed = dedupe(sp)
    res = run(sp)
    res.update(sizes={k: len(v) for k, v in sp.items()}, removed_exact_pixel_duplicates=removed,
               sha256=shas, dataset=app.DATASET,
               note="Data reused from earlier projects; not globally unseen. No writer-independence claim. No guarantees.")
    return res


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pixel Probe selective study</title>
<style nonce="__N__">body{font:15px system-ui,sans-serif;margin:0 auto;max-width:900px;padding:12px;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#eee;color:#111;padding:8px}#errs{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;font-size:12px;text-align:center}canvas.th{width:64px;height:64px;image-rendering:pixelated;border:1px solid #888}input[type=range]{width:min(100%,400px)}</style></head><body>
<h1>Selective classification study</h1><p id="status" role="status">Loading...</p>
<h2>Frozen benchmark</h2><p>Threshold fixed on validation data before test labels were read. Not changed by the slider.</p><pre id="frozen"></pre>
<h2>Exploratory review (uses test labels; not a benchmark)</h2>
<label for="threshold">Threshold</label> <input id="threshold" type="range" min="0" max="1" step="0.01" value="1"> <b id="tv">1.00</b>
<p id="explore"></p><div id="errs"></div><p><button id="export" disabled>Export JSON</button></p>
<script nonce="__N__">
const $=i=>document.getElementById(i);let D=null;
function thumb(px){const c=document.createElement('canvas');c.width=c.height=8;c.className='th';const x=c.getContext('2d');
for(let i=0;i<64;i++){const v=255-Math.round('0123456789abcdefg'.indexOf(px[i])*255/16);x.fillStyle='rgb('+v+','+v+','+v+')';x.fillRect(i%8,i>>3,1,1)}return c}
function ex(t){let a=0,e=0,l=0;const bad=[];for(const it of D.items){const acc=it.pred!==null&&it.cal+1e-9>=t,ok=it.pred===it.label;
if(acc){a++;if(!ok){e++;bad.push(it)}}else if(ok)l++}return{threshold:t,accepted:a,total:D.items.length,accepted_errors:e,correct_lost:l,errors:bad}}
function draw(){if(!D)return;const t=+$('threshold').value,s=ex(t);$('tv').textContent=t.toFixed(2);
$('explore').textContent='threshold '+t.toFixed(2)+': accepted '+s.accepted+'/'+s.total+', accepted errors '+s.accepted_errors+', correct answers lost '+s.correct_lost;
const b=$('errs');b.replaceChildren();if(!s.errors.length)b.textContent='No accepted errors at this threshold.';
for(const it of s.errors){const f=document.createElement('figure'),c=document.createElement('figcaption');f.append(thumb(it.px));c.textContent='true '+it.label+' / pred '+it.pred;f.append(c);b.append(f)}}
$('threshold').oninput=draw;
$('export').onclick=()=>{if(!D)return;const s=ex(+$('threshold').value);delete s.errors;
const u=URL.createObjectURL(new Blob([JSON.stringify({frozen_benchmark:{frozen:D.frozen,test:D.test},exploratory_not_a_benchmark:s,dataset:D.dataset,note:D.note},null,1)],{type:'application/json'}));
const a=document.createElement('a');a.href=u;a.download='study-results.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000)};
fetch('/api/demo').then(r=>r.ok?r.json():Promise.reject(new Error('HTTP '+r.status))).then(j=>{D=j;
$('frozen').textContent=JSON.stringify({threshold:j.frozen.threshold,fallback_abstain_all:j.frozen.fallback_abstain_all,sizes:j.sizes,test:j.test},null,1);
$('threshold').value=j.frozen.threshold===null?1:j.frozen.threshold;$('export').disabled=false;$('status').textContent='Ready. '+j.note;draw()})
.catch(e=>{$('status').textContent='Error: '+e.message});
</script></body></html>"""


def make_server(payload, port):
    body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, b, ct, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = self.server.server_address[1]
            if self.headers.get("Host", "") not in (f"127.0.0.1:{p}", f"localhost:{p}"):
                return self.send(403, b'{"error":"bad Host header"}', JSON)
            path = self.path.split("?", 1)[0]
            if path == "/":
                n = secrets.token_urlsafe(16)
                csp = (f"default-src 'none'; script-src 'nonce-{n}'; style-src 'nonce-{n}'; connect-src 'self'; "
                       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
                return self.send(200, PAGE.replace("__N__", n).encode(), "text/html; charset=utf-8",
                                 {"Content-Security-Policy": csp})
            if path == "/api/demo":
                return self.send(200, body, JSON)
            self.send(404, b'{"error":"not found"}', JSON)

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), H)


def main(argv):
    bench = argv[1:] == ["--bench"]
    if not bench and (len(argv) != 2 or not argv[1].isdigit() or int(argv[1]) > 65535):
        print("usage: python3 study.py --bench | PORT", file=sys.stderr)
        return 2
    try:
        res = study()
    except (OSError, ValueError) as e:
        print("cannot run study (needs digits.tra, fresh.tra, digits.tes beside app.py):", e, file=sys.stderr)
        return 1
    if bench:
        res.pop("items")
        print(json.dumps(res, separators=(",", ":"), allow_nan=False))
        return 0
    srv = make_server(res, int(argv[1]))
    print(f"Study dashboard on http://127.0.0.1:{srv.server_address[1]}/ (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
