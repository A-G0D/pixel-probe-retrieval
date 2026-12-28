import http.client, json, random, threading, unittest

import app


def synth(n_per=6, seed=1):
    rng = random.Random(seed)
    rows = []
    for c in range(10):
        for _ in range(n_per):
            px = tuple((12 if c * 6 <= j < c * 6 + 6 else 0) + rng.randint(0, 3) for j in range(64))
            rows.append((len(rows) + 1, px, c))
    return rows


def csv(rows):
    return "\n".join(",".join(map(str, p + (l,))) for _, p, l in rows) + "\n"


def unit_row(*head):
    return tuple(head) + (0,) * (64 - len(head))


class ParseTests(unittest.TestCase):
    def test_valid(self):
        rows = synth()
        out = app.parse_rows(csv(rows))
        self.assertEqual(len(out), 60)
        self.assertEqual(out[7][1:], rows[7][1:])

    def test_crlf_bom_trailing_blank(self):
        text = "\ufeff" + csv(synth(1)).replace("\n", "\r\n") + "\n\n"
        self.assertEqual(len(app.parse_rows(text)), 10)

    def test_invalid(self):
        good = ",".join(["1"] * 64) + ",3"
        bad = {"short": "1,2,3", "pixel": ",".join(["17"] + ["1"] * 63) + ",3", "label": ",".join(["1"] * 64) + ",10",
               "float": ",".join(["1.5"] + ["1"] * 63) + ",3", "neg": ",".join(["-1"] + ["1"] * 63) + ",3",
               "nan": ",".join(["nan"] + ["1"] * 63) + ",3", "space": ",".join([" 1"] + ["1"] * 63) + ",3",
               "unicode": ",".join(["\u0663"] + ["1"] * 63) + ",3", "empty": "", "blank_inside": good + "\n\n" + good}
        for name, text in bad.items():
            with self.subTest(name):
                with self.assertRaises(app.DataError):
                    app.parse_rows(text)

    def test_row_limit(self):
        line = ",".join(["1"] * 64) + ",3"
        self.assertEqual(len(app.parse_rows("\n".join([line] * 500), app.MAX_ROWS)), 500)
        with self.assertRaises(app.DataError):
            app.parse_rows("\n".join([line] * 501), app.MAX_ROWS)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.g = synth(6, 1)
        self.eng = app.Engine(self.g, {"gallery_size": 60})

    def test_stable_ties(self):
        rows = [(1, unit_row(1), 0), (2, unit_row(2), 1), (3, unit_row(0, 1), 2)]
        eng = app.Engine(rows, {})
        top = eng.exact(app.unit(unit_row(3)))
        self.assertEqual([i for _, i in top], [0, 1, 2])
        self.assertEqual(top[0][0], top[1][0])

    def test_self_is_nearest(self):
        self.assertEqual(self.eng.exact(app.unit(self.g[5][1]))[0][1], 5)

    def test_multiprobe_superset_and_sorted(self):
        for _, p, _l in synth(3, 2):
            u = app.unit(p)
            t1, i1 = self.eng.lsh(p, u, False)
            t2, i2 = self.eng.lsh(p, u, True)
            self.assertGreaterEqual(i2["cand"], i1["cand"])
            self.assertEqual(i1["probes"], app.TABLES)
            self.assertEqual(i2["probes"], app.TABLES * (app.BITS + 1))
            self.assertEqual(t2, sorted(t2))

    def test_no_fallback_on_empty_buckets(self):
        self.eng.tables = [{} for _ in range(app.TABLES)]
        p = self.g[0][1]
        top, info = self.eng.lsh(p, app.unit(p), True)
        self.assertEqual(top, [])
        self.assertEqual((info["cand"], info["empty"]), (0, info["probes"]))

    def test_seed_determinism(self):
        other = app.Engine(self.g, {})
        self.assertEqual(self.eng.planes, other.planes)
        self.assertEqual(self.eng.tables, other.tables)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.g = synth(6, 1)
        self.eng = app.Engine(self.g, {"gallery_size": 60})
        self.q = synth(3, 2)

    def test_exclusions_counted(self):
        rows = self.q + [self.g[0], self.q[0]]
        r = app.evaluate(self.eng, rows, {})
        c = r["counts"]
        self.assertEqual((c["kept"], c["excluded_gallery_overlap"], c["duplicate_queries_removed"]), (30, 1, 1))

    def test_all_excluded(self):
        with self.assertRaises(app.DataError):
            app.evaluate(self.eng, [self.g[0], self.g[1]], {})

    def test_zero_image_rejected(self):
        with self.assertRaises(app.DataError):
            app.evaluate(self.eng, [(1, (0,) * 64, 0)], {})

    def test_metrics(self):
        r = app.evaluate(self.eng, self.q, {})
        m = r["metrics"]
        self.assertEqual(m["exact"]["recall5"], 1.0)
        self.assertGreaterEqual(m["multiprobe"]["recall5"], m["lsh"]["recall5"])
        for k in m:
            self.assertTrue(0 <= m[k]["precision5"] <= 1 and 0 <= m[k]["candidate_fraction"] <= 1)
        q0 = r["queries"][0]
        manual = sum(r["gallery"][i]["label"] == q0["label"] for i, _ in q0["exact"]["top"]) / 5
        self.assertEqual(q0["exact"]["precision"], manual)
        self.assertEqual(len(r["gallery"]), 60)

    def test_digest(self):
        a = app.evaluate(self.eng, self.q, {})
        b = app.evaluate(self.eng, self.q, {})
        c = app.evaluate(self.eng, self.q[:-1], {})
        self.assertEqual(a["digest"]["value"], b["digest"]["value"])
        self.assertNotEqual(a["digest"]["value"], c["digest"]["value"])
        self.assertIn("build_ms", a["timing"])


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        eng = app.Engine(synth(6, 1), {"gallery_size": 60})
        cls.srv = app.make_server(app.App(eng, synth(3, 2), {"query_source": "demo"}), 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def test_loopback_only(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_page_ids(self):
        s, d = self.req("GET", "/")
        self.assertEqual(s, 200)
        for needle in (b'id="file"', b'id="export"', b'id="status"'):
            self.assertIn(needle, d)

    def test_demo_and_upload(self):
        s, d = self.req("GET", "/api/demo")
        self.assertEqual(s, 200)
        self.assertEqual(json.loads(d)["counts"]["kept"], 30)
        s, d = self.req("POST", "/api/evaluate", csv(synth(2, 5)).encode())
        self.assertEqual(s, 200)
        self.assertEqual(json.loads(d)["provenance"]["query_source"], "upload")

    def test_errors(self):
        self.assertEqual(self.req("POST", "/api/evaluate", b"1,2,3")[0], 400)
        self.assertEqual(self.req("POST", "/api/evaluate", b"\xff\xfe")[0], 400)
        self.assertEqual(self.req("POST", "/api/evaluate", b"x" * (app.MAX_BODY + 1))[0], 413)
        self.assertEqual(self.req("GET", "/nope")[0], 404)
        self.assertEqual(self.req("GET", "/api/demo", headers={"Host": "evil.example"})[0], 403)


if __name__ == "__main__":
    unittest.main()
