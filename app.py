#!/usr/bin/env python3
"""Pixel Probe: approximate nearest-neighbour indexing and inspection for 8x8 digit images.

Usage: python3 app.py PORT   (serves on 127.0.0.1 only; standard library only; never writes files)
Reads digits.tra and digits.tes (UCI Optdigits) from the directory containing this file.
"""
import hashlib, http.client, http.server, json, math, os, random, re, secrets, sys, threading, time

DIM, K = 64, 5
MAX_BODY, MAX_ROWS = 128 * 1024, 500
BITS, TABLES, SEED = 8, 6, 7  # fixed a priori (bits ~ log2(300)); never tuned on queries
GALLERY_PER_CLASS, QUERY_PER_CLASS = 30, 10
HEX = "0123456789abcdefg"
HERE = os.path.dirname(os.path.abspath(__file__))
FIELD = re.compile(r"[0-9]{1,3}")
DATASET = {"dataset": "Optical Recognition of Handwritten Digits (Optdigits)",
           "authors": "E. Alpaydin, C. Kaynak (1998)", "doi": "10.24432/C50P49",
           "license": "CC BY 4.0", "source": "UCI Machine Learning Repository"}
CAVEATS = [
    "Tiny benchmark: 300 gallery images and at most 500 queries of 8x8 downsampled digits. It says little about large-scale ANN behaviour.",
    "Recall@5 is measured against exhaustive cosine top-5 on the same gallery. Class precision@5 is label agreement among returned items; missing items count as wrong.",
    "No fallback: if every probed bucket is empty the result is empty and scores zero. Empty probes are counted as work.",
    "Timings are single-run wall-clock measurements of pure Python, so they are noisy and not comparable to optimised libraries. Build time was measured once at server start.",
    "Index parameters (8 bits, 6 tables, seed 7, gallery-mean centering) were fixed before looking at any query results and were not tuned. Small samples mean differences between configurations may be noise.",
    "Queries identical in pixels to a gallery image are excluded, then duplicate queries are dropped (first kept). Uploaded files must use the same 65-column schema.",
]


class DataError(ValueError):
    pass


def parse_rows(text, max_rows=None):
    """Strict CSV: no header, 65 ASCII integers per row (64 pixels 0..16, digit 0..9)."""
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise DataError("no data rows")
    if max_rows is not None and len(lines) > max_rows:
        raise DataError(f"too many rows: {len(lines)} (limit {max_rows})")
    rows = []
    for no, line in enumerate(lines, 1):
        parts = line.rstrip("\r").split(",")
        if len(parts) != DIM + 1:
            raise DataError(f"line {no}: expected {DIM + 1} comma-separated integers, got {len(parts)}")
        vals = []
        for f in parts:
            if not FIELD.fullmatch(f):
                raise DataError(f"line {no}: invalid integer field {f[:20]!r}")
            vals.append(int(f))
        if max(vals[:DIM]) > 16:
            raise DataError(f"line {no}: pixel values must be 0..16")
        if vals[DIM] > 9:
            raise DataError(f"line {no}: digit label must be 0..9")
        rows.append((no, tuple(vals[:DIM]), vals[DIM]))
    return rows


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(p):
    n = math.sqrt(sum(v * v for v in p))
    return tuple(v / n for v in p) if n else None


def hexpx(p):
    return "".join(HEX[v] for v in p)


class Engine:
    """Seeded multi-table random-hyperplane LSH with exact cosine rerank, plus exhaustive baseline."""

    def __init__(self, rows, meta, bits=BITS, tables=TABLES, seed=SEED):
        t0 = time.perf_counter()
        self.meta, self.bits, self.ntab, self.seed = meta, bits, tables, seed
        self.px = [r[1] for r in rows]
        self.labels = [r[2] for r in rows]
        self.unit = [unit(p) for p in self.px]
        n = len(self.px)
        self.mean = [sum(p[j] for p in self.px) / n for j in range(DIM)]
        rng = random.Random(seed)
        self.planes = [[[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(bits)] for _ in range(tables)]
        self.tables = [{} for _ in range(tables)]
        for i, p in enumerate(self.px):
            for t in range(tables):
                self.tables[t].setdefault(self.sig(t, p), []).append(i)
        self.pixset = set(self.px)
        self.build_ms = (time.perf_counter() - t0) * 1000

    def sig(self, t, p):
        c = [v - m for v, m in zip(p, self.mean)]
        s = 0
        for b, plane in enumerate(self.planes[t]):
            if dot(c, plane) > 0:
                s |= 1 << b
        return s

    def exact(self, u):
        return sorted((-dot(u, g), i) for i, g in enumerate(self.unit))[:K]

    def lsh(self, p, u, multi):
        cand, total, probes, empty = set(), 0, 0, 0
        for t, tab in enumerate(self.tables):
            s = self.sig(t, p)
            keys = [s] + ([s ^ (1 << b) for b in range(self.bits)] if multi else [])
            for key in keys:
                probes += 1
                ids = tab.get(key)
                if not ids:
                    empty += 1
                    continue
                total += len(ids)
                cand.update(ids)
        top = sorted((-dot(u, self.unit[i]), i) for i in cand)[:K]
        return top, {"cand": len(cand), "cand_total": total, "probes": probes, "empty": empty}


def mean(xs):
    return round(sum(xs) / len(xs), 6)


def evaluate(eng, rows, qmeta):
    seen, kept, overlap, dups = set(), [], 0, 0
    for ln, p, l in rows:
        if not any(p):
            raise DataError(f"line {ln}: all-zero image has undefined cosine similarity")
        if p in eng.pixset:
            overlap += 1
        elif p in seen:
            dups += 1
        else:
            seen.add(p)
            kept.append((p, l))
    if not kept:
        raise DataError(f"no queries left after exclusions ({overlap} gallery overlaps, {dups} duplicates)")
    us = [unit(p) for p, _ in kept]
    t = time.perf_counter(); ex = [eng.exact(u) for u in us]; t_ex = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); pl = [eng.lsh(p, u, False) for (p, _), u in zip(kept, us)]; t_pl = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); mp = [eng.lsh(p, u, True) for (p, _), u in zip(kept, us)]; t_mp = (time.perf_counter() - t) * 1000
    n = len(eng.px)

    def entry(top, ex_ids, label, extra):
        ids = [i for _, i in top]
        s, kk = set(ids), len(ex_ids)
        d = {"top": [[i, round(-ns, 6) + 0.0] for ns, i in top],
             "recall": round(len(s & set(ex_ids)) / kk, 6),
             "precision": round(sum(eng.labels[i] == label for i in ids) / kk, 6),
             "missed": [i for i in ex_ids if i not in s]}
        d.update(extra)
        return d

    qs = []
    for (p, l), e, (tl, il), (tm, im) in zip(kept, ex, pl, mp):
        eid = [i for _, i in e]
        qs.append({"label": l, "px": hexpx(p),
                   "exact": entry(e, eid, l, {"cand": n, "cand_total": n, "probes": 0, "empty": 0}),
                   "lsh": entry(tl, eid, l, il), "multiprobe": entry(tm, eid, l, im)})

    def agg(k):
        es = [q[k] for q in qs]
        mc = mean([e["cand"] for e in es])
        return {"recall5": mean([e["recall"] for e in es]), "precision5": mean([e["precision"] for e in es]),
                "mean_candidates": mc, "candidate_fraction": round(mc / n, 6),
                "mean_probes": mean([e["probes"] for e in es]), "mean_empty_probes": mean([e["empty"] for e in es]),
                "zero_candidate_queries": sum(e["cand"] == 0 for e in es)}

    prov = dict(DATASET, **eng.meta, **qmeta)
    core = {"provenance": prov,
            "params": {"k": K, "bits": eng.bits, "tables": eng.ntab, "seed": eng.seed, "centering": "gallery mean (hashing only)",
                       "multiprobe_radius": 1, "rerank": "exact cosine on L2-normalised raw pixels; ties by gallery order",
                       "tuned_on_queries": False},
            "counts": {"queries_parsed": len(rows), "kept": len(kept), "excluded_gallery_overlap": overlap,
                       "duplicate_queries_removed": dups, "max_import_rows": MAX_ROWS},
            "metrics": {k: agg(k) for k in ("exact", "lsh", "multiprobe")},
            "gallery": [{"label": l, "px": hexpx(p)} for p, l in zip(eng.px, eng.labels)],
            "queries": qs, "caveats": CAVEATS}
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    q = len(kept)
    core["timing"] = {"build_ms": round(eng.build_ms, 3),
                      **{k: {"total_ms": round(v, 3), "per_query_ms": round(v / q, 4)}
                         for k, v in (("exact", t_ex), ("lsh", t_pl), ("multiprobe", t_mp))}}
    core["digest"] = {"algorithm": "sha256", "value": digest,
                      "covers": "provenance, params, counts, metrics, gallery, per-query results; excludes timing"}
    return core


class App:
    def __init__(self, engine, demo_rows=None, demo_meta=None, error=None):
        self.engine, self.demo_rows, self.demo_meta, self.error = engine, demo_rows, demo_meta, error
        self.lock, self._demo = threading.Lock(), None

    def demo(self):
        with self.lock:
            if self._demo is None:
                self._demo = evaluate(self.engine, self.demo_rows, self.demo_meta)
            return self._demo

    def upload(self, body):
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            raise DataError("body is not valid UTF-8")
        rows = parse_rows(text, MAX_ROWS)
        meta = {"query_source": "upload", "query_sha256": hashlib.sha256(body).hexdigest(), "query_rows_parsed": len(rows)}
        with self.lock:
            return evaluate(self.engine, rows, meta)


def read_selection(path, per_class):
    with open(path, "rb") as f:
        raw = f.read()
    rows = parse_rows(raw.decode("utf-8"))
    cnt, out = [0] * 10, []
    for r in rows:
        if cnt[r[2]] < per_class and any(r[1]):
            cnt[r[2]] += 1
            out.append(r)
    return out, hashlib.sha256(raw).hexdigest(), len(rows)


def load_app(base=HERE):
    try:
        g, gsha, gn = read_selection(os.path.join(base, "digits.tra"), GALLERY_PER_CLASS)
        q, qsha, qn = read_selection(os.path.join(base, "digits.tes"), QUERY_PER_CLASS)
        if not g or not q:
            raise DataError("data files contain no usable rows")
        gmeta = {"gallery_file": "digits.tra", "gallery_sha256": gsha, "gallery_rows_in_file": gn,
                 "gallery_selection": f"first {GALLERY_PER_CLASS} per class in file order", "gallery_size": len(g)}
        qmeta = {"query_source": "demo", "query_file": "digits.tes", "query_sha256": qsha, "query_rows_in_file": qn,
                 "query_selection": f"first {QUERY_PER_CLASS} per class in file order"}
        return App(Engine(g, gmeta), q, qmeta)
    except (OSError, ValueError) as e:
        return App(None, error=f"cannot load digits.tra / digits.tes next to app.py: {e}")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pixel Probe</title>
<style nonce="__N__">
:root{--bg:#f6f7f9;--fg:#1c2330;--mut:#5b6678;--card:#fff;--ac:#2057d6;--ok:#16794a;--bad:#b3261e;--ln:#d9dee7}
@media(prefers-color-scheme:dark){:root{--bg:#12151b;--fg:#e6e9ef;--mut:#9aa4b5;--card:#1b2029;--ac:#7aa2ff;--ok:#5fd39a;--bad:#ff8b84;--ln:#2d3544}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header,main{max-width:1100px;margin:auto;padding:12px 16px}h1{margin:.2em 0}h2{margin-top:1.6em}h3{margin:.2em 0}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center}.card{background:var(--card);border:1px solid var(--ln);border-radius:10px;padding:10px 12px}
button,select,.fl{font:inherit;padding:6px 12px;border:1px solid var(--ln);border-radius:8px;background:var(--card);color:var(--fg)}
button:not(:disabled),.fl{cursor:pointer}button:disabled{opacity:.45}.fl{border-color:var(--ac);color:var(--ac)}.fl input{display:none}
#status{padding:8px 12px;border-radius:8px;background:var(--card);border:1px solid var(--ln)}#status.err{color:var(--bad);border-color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}.grid small,small{color:var(--mut)}.grid b{display:block;font-size:1.2em}
.tw{overflow:auto;max-height:340px}.mw{overflow:auto}table{border-collapse:collapse;width:100%}th,td{padding:5px 9px;border-bottom:1px solid var(--ln);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{position:sticky;top:0;background:var(--card)}tr.on td{background:rgba(32,87,214,.14)}.lk{border:0;padding:0;color:var(--ac);text-decoration:underline}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px;margin-top:10px}.row{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
figure{margin:0;text-align:center;padding:3px;border:2px solid transparent;border-radius:6px;font-size:12px}figure.extra{border:2px dashed var(--mut)}figure.miss{border:2px solid var(--bad)}
canvas.th{width:48px;height:48px;image-rendering:pixelated;border:1px solid var(--ln);background:#fff}canvas.big{width:96px;height:96px}
.ok{color:var(--ok)}.bad{color:var(--bad)}.qbox{display:flex;gap:12px;align-items:center}

html,body{max-width:100%}header,main{min-width:0}main>*,header>*{min-width:0;max-width:100%}p,li,small,h1,h2,h3,b,figcaption,#status,#timing,.card,option{overflow-wrap:anywhere;word-break:break-word}.grid>*,.cols>*,.bar>*,.qbox>*,.row>*{min-width:0;max-width:100%}.grid{grid-template-columns:repeat(auto-fit,minmax(min(160px,100%),1fr))}.cols{grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))}.bar select,#q{max-width:100%;min-width:0}.qbox{flex-wrap:wrap}.mw,.tw{max-width:100%;min-width:0;overflow-x:auto;-webkit-overflow-scrolling:touch}.mw table,.tw table{width:max-content;min-width:100%}@media(max-width:480px){header,main{padding-left:12px;padding-right:12px}.bar{gap:8px}.bar button,.bar .fl{max-width:100%}.bar label{max-width:100%}}
</style></head><body>
<header><h1>Pixel Probe</h1><p>Approximate nearest-neighbour search over 8x8 handwritten digits: random-hyperplane LSH versus exhaustive cosine.</p>
<div class="bar"><label class="fl">Import queries (CSV)<input type="file" id="file" accept=".csv,.txt,.tes,.tra,text/csv,text/plain"></label>
<button id="export" disabled>Export JSON</button><button id="demo">Reload demo</button></div>
<p><small>CSV: no header, 64 pixels (0-16) then digit (0-9) per row, max 500 rows, 128 KiB.</small></p>
<div id="status" role="status" aria-live="polite">Loading demo...</div></header>
<main id="result" hidden>
<div id="summary" class="grid"></div>
<h2>Exact vs indexed</h2><div class="card mw"><table id="metrics"></table></div><p id="timing"><small></small></p>
<h2>Caveats</h2><ul id="cav"></ul>
<h2>Inspect a query</h2>
<div class="bar"><button id="prev">Prev</button><select id="q" aria-label="Query"></select><button id="next">Next</button>
<label><input type="checkbox" id="miss"> only queries with misses</label></div>
<p><small>Dashed outline: returned but not in the exact top-5. Red outline: exact neighbour missed. Green/red captions: digit matches/differs from the query.</small></p>
<div id="detail"></div>
<h2>All queries</h2><div class="card tw"><table id="qt"></table></div>
</main>
<script nonce="__N__">
const $=i=>document.getElementById(i),M=[['exact','Exact cosine (baseline)'],['lsh','LSH'],['multiprobe','LSH + Hamming-1 multiprobe']];
let cur=null,sel=0;
const h=(t,a,...k)=>{const e=document.createElement(t);for(const[x,v]of Object.entries(a||{}))e.setAttribute(x,v);e.append(...k);return e};
const st=(m,bad)=>{const s=$('status');s.textContent=m;s.className=bad?'err':''};
const pc=x=>(100*x).toFixed(1)+'%';
function thumb(px,cls){const c=h('canvas',{width:8,height:8,class:'th '+(cls||'')}),x=c.getContext('2d');
 for(let i=0;i<64;i++){const v=255-Math.round('0123456789abcdefg'.indexOf(px[i])*255/16);x.fillStyle='rgb('+v+','+v+','+v+')';x.fillRect(i%8,i>>3,1,1)}return c}
function clear(){cur=null;$('export').disabled=true;$('result').hidden=true}
async function run(url,opt,label){
 clear();st('Working...');
 try{const r=await fetch(url,opt);const j=await r.json().catch(()=>({error:'non-JSON response (HTTP '+r.status+')'}));
  if(!r.ok)throw new Error(j.error||'HTTP '+r.status);
  cur=j;sel=0;$('miss').checked=false;render();$('export').disabled=false;
  st((label||'Demo')+': '+j.counts.kept+' queries evaluated, '+j.counts.excluded_gallery_overlap+' gallery overlaps and '+j.counts.duplicate_queries_removed+' duplicates excluded.')}
 catch(e){clear();st('Error: '+e.message,true)}}
function render(){
 const r=cur,c=r.counts,p=r.provenance;$('result').hidden=false;
 $('summary').replaceChildren(...[['Gallery',p.gallery_size+' digits ('+p.gallery_selection+')'],['Queries evaluated',c.kept+' of '+c.queries_parsed+' parsed'],
  ['Excluded: gallery overlap',c.excluded_gallery_overlap],['Excluded: duplicates',c.duplicate_queries_removed],['Query source',p.query_source],
  ['Index','bits '+r.params.bits+', tables '+r.params.tables+', seed '+r.params.seed],['Digest sha256',r.digest.value.slice(0,16)+'...'],
  ['Dataset',p.dataset+', '+p.authors+', doi:'+p.doi+', '+p.license]].map(([a,b])=>{const d=h('div',{class:'card'},h('small',{},a),h('b',{},String(b)));if(a.startsWith('Digest'))d.title=r.digest.value;return d}));
 const hd=['Method','Recall@5 vs exact','Class P@5','Mean cosine evals','% of gallery','Probes/query','Empty probes/query','Zero-candidate queries','ms/query'];
 const rows=M.map(([k,n])=>{const m=r.metrics[k],ix=k!=='exact';
  return h('tr',{},...[n,pc(m.recall5),pc(m.precision5),m.mean_candidates.toFixed(1),pc(m.candidate_fraction),ix?m.mean_probes.toFixed(1):'-',ix?m.mean_empty_probes.toFixed(1):'-',ix?m.zero_candidate_queries:'-',r.timing[k].per_query_ms.toFixed(3)].map(v=>h('td',{},String(v))))});
 $('metrics').replaceChildren(h('tr',{},...hd.map(x=>h('th',{},x))),...rows);
 $('timing').firstChild.textContent='Measured once: index build '+r.timing.build_ms.toFixed(2)+' ms (at server start); totals over '+c.kept+' queries: exact '+r.timing.exact.total_ms.toFixed(1)+' ms, LSH '+r.timing.lsh.total_ms.toFixed(1)+' ms, multiprobe '+r.timing.multiprobe.total_ms.toFixed(1)+' ms.';
 $('cav').replaceChildren(...r.caveats.map(t=>h('li',{},t)));
 const q=r.queries;
 $('qt').replaceChildren(h('tr',{},...['Query','Digit','Exact top-1 digit','LSH recall','LSH cands','Multiprobe recall','Multiprobe cands'].map(x=>h('th',{},x))),
  ...q.map((x,i)=>{const b=h('button',{class:'lk'},'#'+(i+1));b.onclick=()=>{sel=i;$('miss').checked=false;fillSel();window.scrollTo({top:$('q').offsetTop-20,behavior:'smooth'})};
   return h('tr',{},h('td',{},b),...[x.label,r.gallery[x.exact.top[0][0]].label,pc(x.lsh.recall),x.lsh.cand,pc(x.multiprobe.recall),x.multiprobe.cand].map(v=>h('td',{},String(v))))}));
 fillSel()}
function fillSel(){const o=$('q'),only=$('miss').checked;o.replaceChildren();
 cur.queries.forEach((q,i)=>{if(only&&!q.lsh.missed.length&&!q.multiprobe.missed.length)return;
  o.append(h('option',{value:i},'#'+(i+1)+' - digit '+q.label+' - missed '+q.lsh.missed.length+' / '+q.multiprobe.missed.length))});
 if(!o.options.length){$('detail').replaceChildren(h('p',{},'No queries with misses.'));return}
 if(![...o.options].some(x=>+x.value===sel))sel=+o.options[0].value;o.value=sel;show()}
function step(d){const o=$('q');if(!o.options.length)return;const n=o.options.length;o.selectedIndex=(o.selectedIndex+d+n)%n;sel=+o.value;show()}
function show(){const q=cur.queries[sel],ex=new Set(q.exact.top.map(t=>t[0])),d=$('detail');
 d.replaceChildren(h('div',{class:'qbox'},thumb(q.px,'big'),h('div',{},h('b',{},'Query #'+(sel+1)),h('div',{},'True digit '+q.label))));
 const g=h('div',{class:'cols'});
 for(const[k,n]of M){const m=q[k],ix=k!=='exact',col=h('section',{class:'card'},h('h3',{},n));
  col.append(h('small',{},ix?'recall@5 '+pc(m.recall)+' | precision@5 '+pc(m.precision)+' | candidates '+m.cand+' | empty probes '+m.empty+'/'+m.probes:'precision@5 '+pc(m.precision)+' | candidates '+m.cand));
  const row=h('div',{class:'row'});
  m.top.forEach(([id,s],j)=>{const gi=cur.gallery[id];row.append(h('figure',{class:ix&&!ex.has(id)?'extra':''},thumb(gi.px),h('figcaption',{class:gi.label===q.label?'ok':'bad'},'#'+(j+1)+' d'+gi.label+' '+s.toFixed(3))))});
  col.append(row);if(!m.top.length)col.append(h('p',{},'No candidates returned (no fallback).'));
  if(ix&&m.missed.length){col.append(h('small',{},'Missed exact neighbours:'));
   const r2=h('div',{class:'row'});m.missed.forEach(id=>r2.append(h('figure',{class:'miss'},thumb(cur.gallery[id].px),h('figcaption',{},'d'+cur.gallery[id].label))));col.append(r2)}
  g.append(col)}
 d.append(g)}
$('q').onchange=()=>{sel=+$('q').value;show()};$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('miss').onchange=fillSel;
$('demo').onclick=()=>run('/api/demo');
$('file').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
 if(f.size>131072){clear();st('Error: file is '+f.size+' bytes; limit is 131072.',true);return}
 run('/api/evaluate',{method:'POST',headers:{'Content-Type':'text/csv'},body:await f.arrayBuffer()},f.name)};
$('export').onclick=()=>{if(!cur)return;const u=URL.createObjectURL(new Blob([JSON.stringify(cur,null,1)],{type:'application/json'}));
 const a=h('a',{href:u,download:'pixel-probe-'+cur.digest.value.slice(0,12)+'.json'});document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000)};
run('/api/demo');
</script></body></html>"""


def make_handler(app):
    class H(http.server.BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, allow_nan=False, separators=(",", ":")).encode(), "application/json; charset=utf-8")

        def _host_ok(self):
            port = self.server.server_address[1]
            return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "bad Host header"})
            path = self.path.split("?", 1)[0]
            if path == "/":
                n = secrets.token_urlsafe(16)
                csp = (f"default-src 'none'; script-src 'nonce-{n}'; style-src 'nonce-{n}'; connect-src 'self'; "
                       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
                return self._send(200, PAGE.replace("__N__", n).encode(), "text/html; charset=utf-8",
                                  {"Content-Security-Policy": csp})
            if path == "/api/demo":
                if app.error:
                    return self._json(503, {"error": app.error})
                try:
                    return self._json(200, app.demo())
                except DataError as e:
                    return self._json(500, {"error": str(e)})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return self._json(403, {"error": "bad Host header"})
            if self.path.split("?", 1)[0] != "/api/evaluate":
                return self._json(404, {"error": "not found"})
            if app.error:
                return self._json(503, {"error": app.error})
            cl = self.headers.get("Content-Length")
            if cl is None:
                self.close_connection = True
                return self._json(411, {"error": "Content-Length required"})
            if not cl.isdigit():
                self.close_connection = True
                return self._json(400, {"error": "invalid Content-Length"})
            if int(cl) > MAX_BODY:
                self.close_connection = True
                return self._json(413, {"error": f"body exceeds {MAX_BODY} bytes"})
            body = self.rfile.read(int(cl))
            if len(body) != int(cl):
                return self._json(400, {"error": "truncated body"})
            try:
                self._json(200, app.upload(body))
            except DataError as e:
                self._json(400, {"error": str(e)})
            except Exception:
                self._json(500, {"error": "internal error"})

    return H


def make_server(app, port):
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))


def main(argv):
    if len(argv) != 2 or not argv[1].isdigit() or int(argv[1]) > 65535:
        print("usage: python3 app.py PORT", file=sys.stderr)
        return 2
    app = load_app()
    if app.error:
        print("warning:", app.error, file=sys.stderr)
    srv = make_server(app, int(argv[1]))
    print(f"Pixel Probe on http://127.0.0.1:{srv.server_address[1]}/ (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
