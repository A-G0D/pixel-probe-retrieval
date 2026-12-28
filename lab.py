#!/usr/bin/env python3
"""Pixel Probe Lab: versioned, incremental LSH index lab built on app.py.

Usage: python3 lab.py PORT   (127.0.0.1 only; standard library only; never writes files or spawns processes)
Needs app.py, digits.tra and digits.tes in the same directory. app.py is imported, not modified.
"""
import bisect, hashlib, http.server, json, secrets, sys, threading, time
import app as pp

K, INITIAL, NQ = pp.K, 240, 100
MAX_OPS, MIN_ACTIVE, MAX_BODY = 500, 10, 512
HEXC = "0123456789abcdefg"


class LabError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def load_data(base=pp.HERE):
    """Reuse app.load_app for parsing/selection; returns (gallery, queries, meta) with held-out queries only."""
    a = pp.load_app(base)
    if a.error:
        raise pp.DataError(a.error)
    e, seen, qs = a.engine, set(), []
    for _, p, l in a.demo_rows:
        if p in e.pixset or p in seen or not any(p):
            continue
        seen.add(p)
        qs.append((p, l))
    qs = qs[:NQ]
    if not qs or len(e.px) < INITIAL + 1:
        raise pp.DataError("not enough gallery/query rows")
    meta = dict(pp.DATASET, **e.meta, **a.demo_meta, lab_initial_active=INITIAL, lab_queries=len(qs))
    return list(zip(e.px, e.labels)), qs, meta


def digest_ids(ids):
    return hashlib.sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()


class Index:
    """Own LSH buckets keyed by stable gallery ID. Hash function (planes, mean) is fixed from the first
    INITIAL rows, so inserts/deletes touch only buckets and never change signatures."""

    def __init__(self, gallery, active_ids):
        t0 = time.perf_counter()
        self.gallery = gallery
        self.labels = [l for _, l in gallery]
        self.units = [pp.unit(p) for p, _ in gallery]
        self.h = pp.Engine([(i + 1, p, l) for i, (p, l) in enumerate(gallery[:INITIAL])], {})
        self.tables = [{} for _ in range(pp.TABLES)]
        self.sigs, self.active = {}, set()
        for i in sorted(active_ids):
            self.add(i)
        self.build_ms = (time.perf_counter() - t0) * 1000

    def signature(self, p):
        return tuple(self.h.sig(t, p) for t in range(pp.TABLES))

    def add(self, i):
        sg = self.signature(self.gallery[i][0])  # compute first; mutation below cannot fail
        self.sigs[i] = sg
        for t, s in enumerate(sg):
            bisect.insort(self.tables[t].setdefault(s, []), i)
        self.active.add(i)

    def remove(self, i):
        for t, s in enumerate(self.sigs.pop(i)):
            b = self.tables[t][s]
            b.remove(i)
            if not b:
                del self.tables[t][s]
        self.active.discard(i)

    def snapshot(self):
        return [sorted((s, tuple(b)) for s, b in tab.items()) for tab in self.tables]


def _dist(xs):
    s = sorted(xs)
    n = len(s)
    pick = lambda f: s[min(n - 1, int(f * (n - 1) + 0.5))]
    d = {"min": s[0], "p50": pick(.5), "p90": pick(.9), "p95": pick(.95), "max": s[-1], "mean": sum(s) / n}
    return {k: round(v, 6) for k, v in d.items()}


def verdict(rec, frac):
    label = "Strong" if rec >= .9 else "Moderate" if rec >= .7 else "Weak"
    return {"label": label, "text": f"multiprobe recovered {rec * 100:.1f}% of the exact top-5 while scoring {frac * 100:.1f}% of the active gallery"}


def evaluate(ix, queries):
    pc, act, per, tm = time.perf_counter, sorted(ix.active), [], []
    for p, l in queries:
        u = pp.unit(p)
        t0 = pc()
        ex = sorted((-pp.dot(u, ix.units[i]), i) for i in act)[:K]
        t1 = pc()
        sigs, cand, probes, empty = ix.signature(p), set(), 0, 0
        for tab, s in zip(ix.tables, sigs):
            for key in [s] + [s ^ (1 << b) for b in range(pp.BITS)]:
                probes += 1
                ids = tab.get(key)
                if ids:
                    cand.update(ids)
                else:
                    empty += 1
        t2 = pc()
        top = sorted((-pp.dot(u, ix.units[i]), i) for i in cand)[:K]
        t3 = pc()
        eid, tid = [i for _, i in ex], [i for _, i in top]
        per.append({"label": l, "exact": [[i, round(-s, 6) + 0.0] for s, i in ex],
                    "multiprobe": [[i, round(-s, 6) + 0.0] for s, i in top],
                    "recall": round(len(set(eid) & set(tid)) / K, 6),
                    "p5_exact": round(sum(ix.labels[i] == l for i in eid) / K, 6),
                    "p5_multiprobe": round(sum(ix.labels[i] == l for i in tid) / K, 6),
                    "cand": len(cand), "probes": probes, "empty": empty})
        tm.append({"exact": (t1 - t0) * 1000, "probe": (t2 - t1) * 1000, "rerank": (t3 - t2) * 1000})
    n, m = len(act), lambda k: round(sum(q[k] for q in per) / len(per), 6)
    summ = {"active": n, "queries": len(per), "recall5_mean": m("recall"), "p5_exact_mean": m("p5_exact"),
            "p5_multiprobe_mean": m("p5_multiprobe"), "mean_candidates": m("cand"),
            "candidate_fraction": round(m("cand") / n, 6), "mean_empty_probes": m("empty"),
            "zero_candidate_queries": sum(q["cand"] == 0 for q in per),
            "recall_dist": _dist([q["recall"] for q in per]), "candidate_dist": _dist([q["cand"] for q in per])}
    res = {"per_query": per, "summary": summ, "verdict": verdict(summ["recall5_mean"], summ["candidate_fraction"])}
    timing = {"exact_total_ms": round(sum(t["exact"] for t in tm), 3), "probe_total_ms": round(sum(t["probe"] for t in tm), 3),
              "rerank_total_ms": round(sum(t["rerank"] for t in tm), 3),
              "dist": {k: _dist([t[k] for t in tm]) for k in ("exact", "probe", "rerank")},
              "per_query_ms": [{k: round(v, 4) for k, v in t.items()} for t in tm]}
    return res, timing


def results_digest(active_ids, res):
    blob = json.dumps({"active": sorted(active_ids), "results": res}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class Lab:
    def __init__(self, gallery, queries, meta):
        if not queries:
            raise pp.DataError("no held-out queries")
        self.gallery, self.queries, self.meta = gallery, queries, meta
        self.gpx = ["".join(HEXC[v] for v in p) for p, _ in gallery]
        self.qpx = ["".join(HEXC[v] for v in p) for p, _ in queries]
        self.lock = threading.RLock()
        self.ix = Index(gallery, range(INITIAL))
        self.version, self.decisions, self.history, self._cache = 0, {}, [], None
        self._rec("build", None, self.ix.build_ms)

    def _rec(self, op, gid, ms):
        self.history.append({"version": self.version, "op": op, "id": gid, "active_count": len(self.ix.active),
                             "active_digest": digest_ids(self.ix.active), "ms": round(ms, 4)})

    def _check(self, expected):
        if expected != self.version:
            raise LabError(409, f"stale version: request has {expected}, current is {self.version}")

    def _room(self):
        if len(self.history) - 1 >= MAX_OPS:
            raise LabError(429, f"operation limit reached ({MAX_OPS})")

    def _gid(self, gid):
        if not 0 <= gid < len(self.gallery):
            raise LabError(400, f"gallery id out of range 0..{len(self.gallery) - 1}")

    def insert(self, expected, gid=None):
        with self.lock:
            self._check(expected)
            self._room()
            if gid is None:
                free = [i for i in range(len(self.gallery)) if i not in self.ix.active]
                if not free:
                    raise LabError(409, "no inactive rows to insert")
                gid = free[0]
            self._gid(gid)
            if gid in self.ix.active:
                raise LabError(409, f"gallery id {gid} is already active")
            t = time.perf_counter()
            self.ix.add(gid)
            ms = (time.perf_counter() - t) * 1000
            self.version += 1
            self._rec("insert", gid, ms)
            return self.state()

    def delete(self, expected, gid):
        with self.lock:
            self._check(expected)
            self._room()
            self._gid(gid)
            if gid not in self.ix.active:
                raise LabError(409, f"gallery id {gid} is not active")
            if len(self.ix.active) <= MIN_ACTIVE:
                raise LabError(409, f"at least {MIN_ACTIVE} active rows are required")
            t = time.perf_counter()
            self.ix.remove(gid)
            ms = (time.perf_counter() - t) * 1000
            self.version += 1
            self._rec("delete", gid, ms)
            return self.state()

    def flag(self, expected, q, decision):
        with self.lock:
            self._check(expected)
            if not 0 <= q < len(self.queries):
                raise LabError(400, "query index out of range")
            if decision not in ("flagged", "cleared"):
                raise LabError(400, "decision must be 'flagged' or 'cleared'")
            if decision == "cleared":
                self.decisions.pop(q, None)
            else:
                self.decisions[q] = {"decision": decision, "version": self.version}
            return self.state()

    def state(self):
        with self.lock:
            if not self._cache or self._cache[0] != self.version:
                self._cache = (self.version,) + evaluate(self.ix, self.queries)
            _, res, tim = self._cache
            act = sorted(self.ix.active)
            upd = [h["ms"] for h in self.history[1:]]
            return {"version": self.version, "provenance": self.meta,
                    "params": {"k": K, "bits": pp.BITS, "tables": pp.TABLES, "seed": pp.SEED, "multiprobe_radius": 1,
                               "hash_fixed_from": f"first {INITIAL} gallery rows (mean and planes never change)",
                               "initial_active": INITIAL, "max_ops": MAX_OPS, "min_active": MIN_ACTIVE},
                    "active_ids": act, "active_digest": digest_ids(act),
                    "next_inactive": next((i for i in range(len(self.gallery)) if i not in self.ix.active), None),
                    "gallery": [{"id": i, "label": l, "px": self.gpx[i], "active": i in self.ix.active}
                                for i, (_, l) in enumerate(self.gallery)],
                    "queries": [{"label": l, "px": self.qpx[i]} for i, (_, l) in enumerate(self.queries)],
                    "results": res, "results_digest": results_digest(act, res),
                    "timing": dict(tim, initial_build_ms=self.history[0]["ms"], last_update_ms=upd[-1] if upd else None,
                                   note="measured when this version was first evaluated; single run, pure Python"),
                    "decisions": [{"query": q, "decision": d["decision"], "version": d["version"],
                                   "stale": d["version"] != self.version} for q, d in sorted(self.decisions.items())],
                    "history": list(self.history)}


SPEC = {"/api/insert": {"expected_version": (int, True), "id": (int, False)},
        "/api/delete": {"expected_version": (int, True), "id": (int, True)},
        "/api/flag": {"expected_version": (int, True), "query": (int, True), "decision": (str, True)}}


def parse_body(raw, spec):
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise LabError(400, "body must be UTF-8 JSON")
    if not isinstance(d, dict):
        raise LabError(400, "body must be a JSON object")
    for k, v in d.items():
        if k not in spec or type(v) is not spec[k][0]:
            raise LabError(400, f"bad or unknown field {k!r}")
    for k, (_, req) in spec.items():
        if req and k not in d:
            raise LabError(400, f"missing field {k!r}")
    return d


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pixel Probe Lab</title>
<style nonce="__N__">
:root{--bg:#f6f7f9;--fg:#1c2330;--mut:#5b6678;--card:#fff;--ac:#2057d6;--ok:#16794a;--bad:#b3261e;--ln:#d9dee7}
@media(prefers-color-scheme:dark){:root{--bg:#12151b;--fg:#e6e9ef;--mut:#9aa4b5;--card:#1b2029;--ac:#7aa2ff;--ok:#5fd39a;--bad:#ff8b84;--ln:#2d3544}}
*{box-sizing:border-box}html,body{max-width:100%;overflow-x:hidden}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header,main{max-width:1100px;margin:auto;padding:10px 12px;min-width:0}h1{margin:.2em 0}h2{margin-top:1.4em}h3{margin:.2em 0}
p,li,small,h1,h2,h3,b,figcaption,#status,.card,option,button{overflow-wrap:anywhere}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.bar>*{min-width:0;max-width:100%}
.card{background:var(--card);border:1px solid var(--ln);border-radius:10px;padding:8px 10px;min-width:0}
button,select{font:inherit;padding:6px 10px;border:1px solid var(--ln);border-radius:8px;background:var(--card);color:var(--fg);max-width:100%}
button:not(:disabled){cursor:pointer}button:disabled{opacity:.45}
#status{padding:8px 12px;border-radius:8px;background:var(--card);border:1px solid var(--ln);margin-top:8px}#status.err{color:var(--bad);border-color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,100%),1fr));gap:8px}.grid>*{min-width:0}.grid b{display:block;font-size:1.15em}small{color:var(--mut)}
.mw{overflow-x:auto;max-width:100%;max-height:340px;overflow-y:auto}table{border-collapse:collapse;width:max-content;min-width:100%}
th,td{padding:4px 8px;border-bottom:1px solid var(--ln);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{position:sticky;top:0;background:var(--card)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:8px;margin-top:8px}.cols>*{min-width:0}
.row{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}figure{margin:0;text-align:center;font-size:12px}
figure button{padding:3px;border:2px solid transparent}figure.sel button{border-color:var(--ac)}figure.off button{border-style:dashed}
canvas.th{width:44px;height:44px;image-rendering:pixelated;border:1px solid var(--ln);background:#fff;display:block}canvas.big{width:88px;height:88px}
.ok{color:var(--ok)}.bad{color:var(--bad)}.v{font-weight:600;border-left-width:6px}.v-strong{border-left-color:var(--ok)}.v-moderate{border-left-color:#b7791f}.v-weak{border-left-color:var(--bad)}
</style></head><body>
<header><h1>Pixel Probe Lab</h1><p><small>Incremental LSH index: insert, delete and annotate against exact cosine on held-out digits.</small></p>
<div class="bar"><button id="insert" disabled>Insert next inactive</button><button id="delete" disabled>Delete selected</button>
<button id="export" disabled>Export JSON</button><button id="reload">Reload</button></div>
<div id="status" role="status" aria-live="polite">Loading...</div></header>
<main id="result" hidden>
<div id="verdict" class="card v"></div><div id="summary" class="grid"></div>
<h2>Measured work (separate stages)</h2><div class="card mw"><table id="timing"></table></div>
<h2>Per-query distributions</h2><div class="card mw"><table id="dist"></table></div>
<h2>Inspect a query</h2>
<div class="bar"><label for="q">Query</label><select id="q"></select><button id="flag" disabled>Flag query</button></div>
<p id="decision"></p><p id="selg"><small></small></p><div id="detail"></div>
<h2>Version history</h2><div class="card mw"><table id="hist"></table></div>
</main>
<script nonce="__N__">
const $=i=>document.getElementById(i),HX='0123456789abcdefg';
const h=(t,a,...k)=>{const e=document.createElement(t);for(const[x,v]of Object.entries(a||{}))e.setAttribute(x,v);e.append(...k);return e};
let cur=null,sq=0,sg=null,busy=false;
const pc=x=>(100*x).toFixed(1)+'%',f=(x,d)=>x==null?'-':Number(x).toFixed(d==null?3:d);
function st(m,bad){const s=$('status');s.textContent=m;s.className=bad?'err':''}
function stale(){cur=null;$('export').disabled=true;$('insert').disabled=true;$('delete').disabled=true;$('flag').disabled=true;$('result').hidden=true}
function thumb(px,cls){const c=h('canvas',{width:8,height:8,class:'th '+(cls||'')}),x=c.getContext('2d');
 for(let i=0;i<64;i++){const v=255-Math.round(HX.indexOf(px[i])*255/16);x.fillStyle='rgb('+v+','+v+','+v+')';x.fillRect(i%8,i>>3,1,1)}return c}
function tbl(id,hd,rows){$(id).replaceChildren(h('tr',{},...hd.map(x=>h('th',{},x))),...rows.map(r=>h('tr',{},...r.map(v=>h('td',{},String(v))))))}
async function call(url,opt){
 $('export').disabled=true;
 try{const r=await fetch(url,opt),j=await r.json().catch(()=>({error:'non-JSON response (HTTP '+r.status+')'}));
  if(!r.ok)throw new Error(j.error||'HTTP '+r.status);
  cur=j;render();return true}
 catch(e){stale();st('Error: '+e.message+' (results hidden and export disabled; press Reload)',true);return false}}
async function send(path,body,msg){if(!cur||busy)return;busy=true;
 const ok=await call(path,{method:'POST',headers:{'Content-Type':'application/json','X-Pixel-Lab':'1'},body:JSON.stringify(Object.assign({expected_version:cur.version},body))});
 busy=false;if(ok){buttons();st(msg+' Now at version '+cur.version+'.')}}
function buttons(){if(!cur)return;const g=cur.gallery[sg];
 $('insert').disabled=cur.next_inactive==null;$('insert').textContent=cur.next_inactive==null?'No inactive rows':'Insert next inactive (g'+cur.next_inactive+')';
 $('delete').disabled=!(g&&g.active)||cur.active_ids.length<=cur.params.min_active;$('flag').disabled=false;$('export').disabled=false;
 const d=cur.decisions.find(x=>x.query===sq);$('flag').textContent=d&&!d.stale?'Clear flag':'Flag query'}
function render(){
 const r=cur,s=r.results.summary,v=r.results.verdict,t=r.timing;$('result').hidden=false;
 $('verdict').className='card v v-'+v.label.toLowerCase();$('verdict').textContent='Verdict: '+v.label+' - '+v.text+' (version '+r.version+').';
 $('summary').replaceChildren(...[['Version',r.version],['Active gallery',s.active+' of '+r.gallery.length],['Held-out queries',s.queries],['Multiprobe recall@5',pc(s.recall5_mean)],
  ['Exact class P@5',pc(s.p5_exact_mean)],['Multiprobe class P@5',pc(s.p5_multiprobe_mean)],['Mean candidates',f(s.mean_candidates,1)],
  ['Zero-candidate queries',s.zero_candidate_queries],['Active IDs sha256',r.active_digest.slice(0,16)+'...']].map(([a,b])=>h('div',{class:'card'},h('small',{},a),h('b',{},String(b)))));
 tbl('timing',['Stage','Measured ms'],[['Initial build (240 rows)',f(t.initial_build_ms)],['Last update (insert/delete)',f(t.last_update_ms)],['Exact scan, all queries',f(t.exact_total_ms)],['Probe (hash + buckets), all queries',f(t.probe_total_ms)],['Rerank candidates, all queries',f(t.rerank_total_ms)]]);
 const D=[['recall@5',s.recall_dist,x=>f(x)],['candidates',s.candidate_dist,x=>f(x,1)],['exact ms',t.dist.exact,x=>f(x,4)],['probe ms',t.dist.probe,x=>f(x,4)],['rerank ms',t.dist.rerank,x=>f(x,4)]];
 tbl('dist',['Per query','min','p50','p90','p95','max','mean'],D.map(([n,d,g])=>[n,...['min','p50','p90','p95','max','mean'].map(k=>g(d[k]))]));
 tbl('hist',['Version','Op','Gallery ID','Active','Active digest','ms'],r.history.map(e=>[e.version,e.op,e.id==null?'-':'g'+e.id,e.active_count,e.active_digest.slice(0,12),f(e.ms)]));
 const o=$('q');o.replaceChildren(...r.results.per_query.map((q,i)=>{const d=r.decisions.find(x=>x.query===i);
  return h('option',{value:i},'#'+(i+1)+' digit '+q.label+' recall '+pc(q.recall)+(d?(d.stale?' [flag stale]':' [flagged]'):''))}));
 if(sq>=r.queries.length)sq=0;o.value=sq;
 if(sg==null||!r.gallery[sg])sg=r.results.per_query[sq].exact[0][0];
 show();buttons()}
function show(){const r=cur,q=r.results.per_query[sq],d=$('detail'),ex=new Set(q.exact.map(x=>x[0]));
 const dc=r.decisions.find(x=>x.query===sq);
 $('decision').textContent=dc?'Decision: '+dc.decision+' at version '+dc.version+(dc.stale?' (stale: index is now at version '+r.version+')':' (current)'):'No decision for this query.';
 const g=r.gallery[sg];$('selg').firstChild?0:$('selg').append(h('small'));
 $('selg').firstChild.textContent='Selected gallery g'+sg+' (digit '+g.label+', '+(g.active?'active':'inactive')+'). Click a neighbour to select it.';
 d.replaceChildren(h('div',{class:'bar'},thumb(r.queries[sq].px,'big'),h('div',{},h('b',{},'Query #'+(sq+1)),h('div',{},'True digit '+q.label))));
 const cols=h('div',{class:'cols'});
 for(const[k,n]of [['exact','Exact cosine'],['multiprobe','Multiprobe LSH']]){
  const col=h('section',{class:'card'},h('h3',{},n),h('small',{},k==='exact'?'class P@5 '+pc(q.p5_exact):'recall@5 '+pc(q.recall)+' | P@5 '+pc(q.p5_multiprobe)+' | candidates '+q.cand+' | empty probes '+q.empty+'/'+q.probes)),row=h('div',{class:'row'});
  q[k].forEach(([id,sc],j)=>{const gi=r.gallery[id],b=h('button',{type:'button','aria-label':'Select gallery '+id},thumb(gi.px));
   b.onclick=()=>{sg=id;show();buttons()};
   row.append(h('figure',{class:(id===sg?'sel ':'')+(k!=='exact'&&!ex.has(id)?'off':'')},b,h('figcaption',{class:gi.label===q.label?'ok':'bad'},'#'+(j+1)+' g'+id+' d'+gi.label+' '+sc.toFixed(3))))});
  col.append(row);if(!q[k].length)col.append(h('p',{},'No candidates returned (no fallback).'));cols.append(col)}
 d.append(cols)}
$('q').onchange=()=>{sq=+$('q').value;sg=cur.results.per_query[sq].exact[0][0];show();buttons()};
$('insert').onclick=()=>send('/api/insert',{},'Inserted next inactive row.');
$('delete').onclick=()=>{const id=sg;send('/api/delete',{id},'Deleted g'+id+'.')};
$('flag').onclick=()=>{const d=cur.decisions.find(x=>x.query===sq);send('/api/flag',{query:sq,decision:d&&!d.stale?'cleared':'flagged'},'Annotation saved for query #'+(sq+1)+'.')};
$('reload').onclick=async()=>{if(await call('/api/demo'))st('Loaded version '+cur.version+'.')};
$('export').onclick=()=>{if(!cur)return;const u=URL.createObjectURL(new Blob([JSON.stringify(cur,null,1)],{type:'application/json'}));
 const a=h('a',{href:u,download:'pixel-lab-v'+cur.version+'-'+cur.results_digest.slice(0,12)+'.json'});document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000)};
$('reload').onclick();
</script></body></html>"""


def make_handler(lab):
    class H(http.server.BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype, extra=None):
            self.send_response(code)
            for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                         "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, allow_nan=False, separators=(",", ":")).encode(), "application/json; charset=utf-8")

        def _hosts(self):
            p = self.server.server_address[1]
            return (f"127.0.0.1:{p}", f"localhost:{p}")

        def do_GET(self):
            if self.headers.get("Host", "") not in self._hosts():
                return self._json(403, {"error": "bad Host header"})
            path = self.path.split("?", 1)[0]
            if path == "/":
                n = secrets.token_urlsafe(16)
                csp = (f"default-src 'none'; script-src 'nonce-{n}'; style-src 'nonce-{n}'; connect-src 'self'; "
                       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
                return self._send(200, PAGE.replace("__N__", n).encode(), "text/html; charset=utf-8", {"Content-Security-Policy": csp})
            if path == "/api/demo":
                return self._json(200, lab.state())
            self._json(404, {"error": "not found"})

        def do_POST(self):
            hosts = self._hosts()
            if self.headers.get("Host", "") not in hosts:
                return self._json(403, {"error": "bad Host header"})
            path = self.path.split("?", 1)[0]
            if path not in SPEC:
                return self._json(404, {"error": "not found"})
            self.close_connection = True
            origin = self.headers.get("Origin")
            if origin is not None and origin not in ["http://" + x for x in hosts]:
                return self._json(403, {"error": "cross-origin write refused"})
            if self.headers.get("X-Pixel-Lab") != "1":
                return self._json(403, {"error": "missing X-Pixel-Lab: 1 header"})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json"})
            cl = self.headers.get("Content-Length")
            if cl is None:
                return self._json(411, {"error": "Content-Length required"})
            if not cl.isdigit():
                return self._json(400, {"error": "invalid Content-Length"})
            if int(cl) > MAX_BODY:
                return self._json(413, {"error": f"body exceeds {MAX_BODY} bytes"})
            body = self.rfile.read(int(cl))
            if len(body) != int(cl):
                return self._json(400, {"error": "truncated body"})
            try:
                d = parse_body(body, SPEC[path])
                if path == "/api/insert":
                    out = lab.insert(d["expected_version"], d.get("id"))
                elif path == "/api/delete":
                    out = lab.delete(d["expected_version"], d["id"])
                else:
                    out = lab.flag(d["expected_version"], d["query"], d["decision"])
                self._json(200, out)
            except LabError as e:
                self._json(e.code, {"error": str(e), "version": lab.version})
            except Exception:
                self._json(500, {"error": "internal error"})

    return H


def make_server(lab, port):
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(lab))


def main(argv):
    if len(argv) != 2 or not argv[1].isdigit() or int(argv[1]) > 65535:
        print("usage: python3 lab.py PORT", file=sys.stderr)
        return 2
    try:
        lab = Lab(*load_data())
    except (pp.DataError, OSError) as e:
        print("error:", e, file=sys.stderr)
        return 1
    srv = make_server(lab, int(argv[1]))
    print(f"Pixel Probe Lab on http://127.0.0.1:{srv.server_address[1]}/ (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
