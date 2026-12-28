#!/usr/bin/env python3
"""Tests for lab.py. Run: python3 -m unittest test_lab -v   (needs app.py, digits.tra, digits.tes alongside)."""
import http.client, json, os, threading, unittest

import app as pp
import lab as L

DATA = None


def setUpModule():
    global DATA
    for f in ("digits.tra", "digits.tes"):
        if not os.path.exists(os.path.join(pp.HERE, f)):
            raise unittest.SkipTest(f + " not found")
    DATA = L.load_data()


def mk():
    return L.Lab(*DATA)


def fresh_parity(tc, lab):
    fr = L.Index(lab.gallery, sorted(lab.ix.active))
    tc.assertEqual(fr.snapshot(), lab.ix.snapshot())
    tc.assertEqual(L.evaluate(fr, lab.queries)[0], L.evaluate(lab.ix, lab.queries)[0])


class CoreTests(unittest.TestCase):
    def test_initial_state(self):
        s = mk().state()
        self.assertEqual(s["version"], 0)
        self.assertEqual(s["active_ids"], list(range(240)))
        self.assertEqual(s["next_inactive"], 240)
        self.assertLessEqual(len(s["queries"]), 100)
        self.assertEqual(len(s["results"]["per_query"]), len(s["queries"]))
        self.assertEqual(s["history"][0]["op"], "build")
        json.dumps(s, allow_nan=False)

    def test_queries_are_held_out(self):
        gal = {p for p, _ in DATA[0]}
        self.assertTrue(all(p not in gal for p, _ in DATA[1]))
        self.assertEqual(len({p for p, _ in DATA[1]}), len(DATA[1]))

    def test_exact_matches_independent_brute_force(self):
        lab = mk()
        s = lab.state()
        for qi in (0, 5, len(lab.queries) - 1):
            u = pp.unit(lab.queries[qi][0])
            want = sorted((-pp.dot(u, pp.unit(lab.gallery[i][0])), i) for i in s["active_ids"])[:5]
            self.assertEqual([i for _, i in want], [i for i, _ in s["results"]["per_query"][qi]["exact"]])

    def test_metrics_bounds_and_stage_timings(self):
        s = mk().state()
        for q in s["results"]["per_query"]:
            self.assertTrue(0 <= q["recall"] <= 1 and 0 <= q["p5_multiprobe"] <= 1)
            self.assertEqual(q["probes"], pp.TABLES * (pp.BITS + 1))
            self.assertTrue(set(i for i, _ in q["multiprobe"]) <= set(s["active_ids"]))
        t = s["timing"]
        for k in ("exact_total_ms", "probe_total_ms", "rerank_total_ms", "initial_build_ms"):
            self.assertGreaterEqual(t[k], 0)
        self.assertEqual(set(t["dist"]), {"exact", "probe", "rerank"})
        self.assertEqual(len(t["per_query_ms"]), len(s["queries"]))
        self.assertIn(s["results"]["verdict"]["label"], ("Strong", "Moderate", "Weak"))

    def test_incremental_parity_with_fresh_rebuild(self):
        lab = mk()
        v = 0
        for step in ("i", "i", ("d", 3), ("d", 100), ("r", 3), "i", ("d", 239), ("d", 0), ("r", 0)):
            if step == "i":
                lab.insert(v)
            elif step[0] == "d":
                lab.delete(v, step[1])
            else:
                lab.insert(v, step[1])
            v += 1
            fresh_parity(self, lab)
        self.assertEqual(lab.version, v)

    def test_replay_of_history_reproduces_active_ids(self):
        lab = mk()
        lab.insert(0); lab.delete(1, 7); lab.insert(2, 7); lab.delete(3, 50)
        act = set(range(240))
        for e in lab.history[1:]:
            (act.add if e["op"] == "insert" else act.discard)(e["id"])
            self.assertEqual(L.digest_ids(act), e["active_digest"])
            self.assertEqual(len(act), e["active_count"])
        self.assertEqual(sorted(act), lab.state()["active_ids"])

    def test_stale_requests_do_not_mutate(self):
        lab = mk()
        lab.insert(0)
        before = (lab.ix.snapshot(), len(lab.history), dict(lab.decisions), lab.version)
        for fn in (lambda: lab.insert(0), lambda: lab.delete(0, 1), lambda: lab.flag(0, 0, "flagged"), lambda: lab.insert(99, 5)):
            with self.assertRaises(L.LabError) as c:
                fn()
            self.assertEqual(c.exception.code, 409)
        self.assertEqual(before, (lab.ix.snapshot(), len(lab.history), dict(lab.decisions), lab.version))

    def test_conflicts_and_bounds_are_atomic(self):
        lab = mk()
        before = (lab.ix.snapshot(), len(lab.history))
        cases = [(lambda: lab.insert(0, 5), 409), (lambda: lab.delete(0, 250), 409), (lambda: lab.delete(0, 9999), 400),
                 (lambda: lab.insert(0, -1), 400), (lambda: lab.flag(0, 10 ** 6, "flagged"), 400), (lambda: lab.flag(0, 0, "bogus"), 400)]
        for fn, code in cases:
            with self.assertRaises(L.LabError) as c:
                fn()
            self.assertEqual(c.exception.code, code)
        self.assertEqual(before, (lab.ix.snapshot(), len(lab.history)))
        small = mk()
        old = L.MIN_ACTIVE
        L.MIN_ACTIVE = 239
        try:
            small.delete(0, 0)
            with self.assertRaises(L.LabError) as c:
                small.delete(1, 1)
            self.assertEqual(c.exception.code, 409)
        finally:
            L.MIN_ACTIVE = old

    def test_operation_limit(self):
        lab = mk()
        old = L.MAX_OPS
        L.MAX_OPS = 2
        try:
            lab.insert(0); lab.insert(1)
            with self.assertRaises(L.LabError) as c:
                lab.insert(2)
            self.assertEqual(c.exception.code, 429)
            self.assertEqual(lab.version, 2)
        finally:
            L.MAX_OPS = old

    def test_decisions_bind_to_version(self):
        lab = mk()
        s = lab.flag(0, 2, "flagged")
        self.assertEqual(s["decisions"], [{"query": 2, "decision": "flagged", "version": 0, "stale": False}])
        self.assertEqual(s["version"], 0)
        s = lab.insert(0)
        self.assertTrue(s["decisions"][0]["stale"])
        s = lab.flag(1, 2, "cleared")
        self.assertEqual(s["decisions"], [])

    def test_state_has_no_shared_state_with_app(self):
        lab = mk()
        a = pp.load_app()
        n = len(a.engine.px)
        lab.insert(0)
        self.assertEqual(len(a.engine.px), n)


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = mk()
        cls.srv = L.make_server(cls.lab, 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close()

    def req(self, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        h = {"Host": host or f"127.0.0.1:{self.port}"}
        h.update(headers or {})
        c.putrequest(method, path, skip_host=True)
        for k, v in h.items():
            c.putheader(k, v)
        data = json.dumps(body).encode() if body is not None else None
        if data is not None:
            c.putheader("Content-Length", str(len(data)))
        c.endheaders(data)
        r = c.getresponse()
        raw = r.read()
        out = (r.status, dict(r.getheaders()), raw)
        c.close()
        return out

    def post(self, path, body, **kw):
        h = {"Content-Type": "application/json", "X-Pixel-Lab": "1"}
        h.update(kw.pop("headers", {}))
        return self.req("POST", path, body, h, **kw)

    def test_bound_to_loopback(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_page_and_demo(self):
        code, hd, raw = self.req("GET", "/")
        page = raw.decode()
        self.assertEqual(code, 200)
        for i in ("insert", "delete", "flag", "q", "export", "status"):
            self.assertIn(f'id="{i}"', page)
        self.assertNotIn("innerHTML", page)
        self.assertNotIn("http://", page.replace("http://127", ""))
        self.assertIn("nonce-", hd["Content-Security-Policy"])
        self.assertNotIn("Access-Control-Allow-Origin", hd)
        code, _, raw = self.req("GET", "/api/demo")
        self.assertEqual(code, 200)
        self.assertIn("results", json.loads(raw))

    def test_host_header_checked(self):
        self.assertEqual(self.req("GET", "/api/demo", host="evil.example")[0], 403)
        self.assertEqual(self.post("/api/insert", {"expected_version": 0}, host="evil.example")[0], 403)

    def test_cross_origin_and_header_requirements(self):
        v = self.lab.version
        b = {"expected_version": v}
        self.assertEqual(self.req("POST", "/api/insert", b, {"Content-Type": "application/json"})[0], 403)
        self.assertEqual(self.post("/api/insert", b, headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.post("/api/insert", b, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.lab.version, v)

    def test_strict_input(self):
        v = self.lab.version
        for body in ({}, {"expected_version": True}, {"expected_version": v, "id": 1.5}, {"expected_version": v, "x": 1},
                     {"expected_version": str(v)}, [1]):
            self.assertEqual(self.post("/api/insert", body)[0], 400, body)
        big = {"expected_version": v, "pad": "x" * 1000}
        self.assertEqual(self.post("/api/insert", big)[0], 413)
        self.assertEqual(self.lab.version, v)

    def test_mutation_then_stale_conflict(self):
        v = self.lab.version
        code, _, raw = self.post("/api/insert", {"expected_version": v})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["version"], v + 1)
        snap = self.lab.ix.snapshot()
        code, _, raw = self.post("/api/insert", {"expected_version": v})
        self.assertEqual(code, 409)
        self.assertEqual(json.loads(raw)["version"], v + 1)
        self.assertEqual(self.lab.ix.snapshot(), snap)
        code, _, raw = self.post("/api/delete", {"expected_version": v + 1, "id": 240})
        self.assertEqual(code, 200)
        fresh_parity(self, self.lab)
        code, _, raw = self.post("/api/flag", {"expected_version": v + 2, "query": 1, "decision": "flagged"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["decisions"][0]["query"], 1)

    def test_unsupported_method_and_route(self):
        self.assertEqual(self.req("OPTIONS", "/api/insert")[0], 501)
        self.assertEqual(self.req("GET", "/nope")[0], 404)


if __name__ == "__main__":
    unittest.main()
