import http.client, os, random, threading, unittest
from unittest import mock
import study


def synth(seed, n):
    protos = [[random.Random(c).randint(0, 16) for _ in range(64)] for c in range(10)]
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        c = i % 10
        px = tuple(min(16, max(0, v + rng.randint(-5, 5))) for v in protos[c])
        rows.append((i + 1, px, c))
    return rows


def make():
    return {"gallery": synth(10, 200), "cal": synth(11, 100), "val": synth(12, 100), "test": synth(13, 100)}


class StudyTests(unittest.TestCase):
    def test_wilson(self):
        self.assertEqual(study.wilson(0, 0), [0.0, 1.0])
        lo, hi = study.wilson(5, 50)
        self.assertTrue(lo < 0.1 < hi)
        lo, hi = study.wilson(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.05)

    def test_brier(self):
        self.assertEqual(study.brier([1, 0], [1, 0]), 0)
        self.assertEqual(study.brier([0.5, 0.5], [1, 0]), 0.25)

    def test_choose_smallest_feasible_and_none(self):
        has = [True] * 40
        self.assertEqual(study.choose([1.0] * 40, [True] * 40, has), 0.0)
        self.assertIsNone(study.choose([1.0] * 40, [True] * 38 + [False] * 2, has))  # 5% > target

    def test_splits_disjoint(self):
        sp = make()
        sp["val"].append(sp["gallery"][0])
        sp["test"].append(sp["cal"][0])
        out, removed = study.dedupe(sp)
        self.assertEqual((removed["val"], removed["test"]), (1, 1))
        names = list(out)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse({r[1] for r in out[a]} & {r[1] for r in out[b]})

    def test_test_labels_do_not_change_freeze(self):
        sp, sp2 = make(), make()
        sp2["test"] = [(n, p, (l + 1) % 10) for n, p, l in sp2["test"]]
        r1, r2 = study.run(sp), study.run(sp2)
        self.assertEqual(r1["frozen"], r2["frozen"])
        self.assertEqual(r1["frozen"]["digest"], r2["frozen"]["digest"])
        self.assertEqual(r1["frozen"]["calibration"], r2["frozen"]["calibration"])
        self.assertEqual(r1["test"]["accepted"], r2["test"]["accepted"])  # decisions never see labels

    def test_zero_acceptance(self):
        s = study.summarize([0.9] * 4, [{"pred": 1, "votes": 4}] * 4, [1, 1, 2, 3], None)
        self.assertEqual((s["accepted"], s["coverage"], s["accepted_error_rate"]), (0, 0, None))
        self.assertEqual((s["correct_lost"], s["rejected_errors"]), (2, 2))
        self.assertEqual(s["accepted_error_wilson95"], [0.0, 1.0])
        with mock.patch.object(study, "MIN_SUPPORT", 10 ** 6):
            r = study.run(make())
        self.assertTrue(r["frozen"]["fallback_abstain_all"])
        self.assertIsNone(r["frozen"]["threshold"])
        self.assertEqual(r["test"]["accepted"], 0)
        self.assertEqual(r["test"]["rejected"], r["test"]["n"])

    def test_error_accounting(self):
        t = study.run(make())["test"]
        self.assertEqual(t["accepted"] + t["rejected"], t["n"])
        self.assertEqual(t["accepted_errors"] + t["rejected_errors"], t["baseline_no_abstain_errors"])
        self.assertEqual(t["correct_lost"] + t["rejected_errors"], t["rejected"])
        self.assertLessEqual(t["accepted_errors"], t["accepted"])

    def test_server(self):
        srv = study.make_server({"a": 1}, 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
            c.request("GET", "/api/demo")
            r = c.getresponse()
            self.assertEqual((r.status, r.read()), (200, b'{"a":1}'))
            c.request("GET", "/")
            page = c.getresponse().read().decode()
            self.assertIn('id="threshold"', page)
            self.assertIn('id="export"', page)
            c.request("GET", "/api/demo", headers={"Host": "evil.example"})
            r = c.getresponse()
            r.read()
            self.assertEqual(r.status, 403)
        finally:
            srv.shutdown()
            srv.server_close()

    @unittest.skipUnless(all(os.path.exists(os.path.join(study.HERE, f)) for f in ("digits.tra", "fresh.tra", "digits.tes")), "data files absent")
    def test_real_data(self):
        sp, _ = study.load()
        self.assertEqual({k: len(v) for k, v in sp.items()}, {"gallery": 200, "cal": 100, "val": 100, "test": 100})
        _, removed = study.dedupe(sp)
        self.assertEqual(sum(removed.values()), 0)


if __name__ == "__main__":
    unittest.main()
