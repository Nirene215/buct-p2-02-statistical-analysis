"""Offline, synthetic regression checks. Run with python -B scripts/selftest.py."""
import csv
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest

from check import audit, contract
from cohort import settings, prepare, endpoint
from inference import analyze
from run import run, adjust
from source import compare_rows, load_source, SourceError


class Checks(unittest.TestCase):
    def test_example_and_replay(self):
        example = Path(__file__).resolve().parents[1] / "example" / "plan.json"
        with example.with_name("length.csv").open(encoding="utf-8", newline="") as fp:
            raw = [r for r in csv.DictReader(fp) if r["length_mm"] != "NA"]
        simple = [[float(r["length_mm"]) for r in raw if r["method"] == g] for g in ("A","B")]
        naive = sum(simple[0])/len(simple[0]) - sum(simple[1])/len(simple[1])
        self.assertAlmostEqual(naive, 76/6-73/7)
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a", Path(temp) / "b"
            self.assertEqual(run(example, a), 0)
            self.assertEqual(run(a / "replay.json", b), 0)
            res = audit(a)
            self.assertEqual(res["measures"], audit(b)["measures"])
            d = res["measures"][0]
            self.assertEqual(d["n_used"], 12)
            self.assertEqual(d["flow"]["A"]["missing"], 1)
            self.assertEqual(d["flow"]["A"]["iqr_flags"], 1)
            self.assertEqual(d["sensitivity"]["A"]["n"], 5)
            test = d["inference"]["primary"]
            self.assertAlmostEqual(test["effect"]["estimate"], 13/6)
            print(f"合成示例仅去缺测 n={len(raw)}，差={naive:.6f} mm。"
                  f"依字典处理 n={d['n_used']}，差={test['effect']['estimate']:.6f} mm。")
            self.assertAlmostEqual(test["standard_error"], math.sqrt((56/3+3.5)/6))
            self.assertLess(test["effect"]["ci"][0], 0)
            self.assertGreater(test["effect"]["ci"][1], 0)
            with (b / "clean.csv").open("a", encoding="utf-8") as fp:
                fp.write("\n")
            with self.assertRaises(ValueError):
                audit(b)

    def test_pairs(self):
        cfg = settings(dict(case_id="unit", source={"path":"in.csv"}, dictionary="demo",
                            design="paired", design_basis="independent pairs", group="g",
                            levels=["after","before"], pair_id="id", measures=[{"field":"x","unit":"g"}]))
        rows = [dict(id=i, g=g, x=x) for i,g,x in [
            ("01","before",6), ("03","after",11), ("02","after",11), ("04","before",11),
            ("03","before",8), ("01","after",7), ("02","before",9), ("04","after",None)]]
        rec, q = prepare(rows,cfg)
        gs, log, clean, d = endpoint(rows,rec,q,cfg,cfg["measures"][0])
        self.assertEqual(d["paired"]["difference"]["n"], 3)
        self.assertEqual(d["flow"]["before"]["unpaired"], 1)
        self.assertEqual([r["pair"] for r in clean[:3]], [r["pair"] for r in clean[3:]])
        t = analyze(gs, paired=True, method="mean")["primary"]
        self.assertAlmostEqual(t["statistic"], 2*math.sqrt(3))
        self.assertEqual(t["df"], 2)
        self.assertAlmostEqual(t["effect"]["estimate"], 2)
        self.assertTrue(endpoint(rows,rec,q,cfg,{"field":"x"})[3]["hold"])
        self.assertTrue(endpoint(rows,rec,q,dict(cfg,missing_limit=.2),cfg["measures"][0])[3]["hold"])
        self.assertTrue(prepare(rows+[dict(id="01",g="before",x=5)],cfg)[1]["hold"])

    def test_methods(self):
        groups = {"a":[1,2,3],"b":[3,4,5],"c":[5,6,7]}
        r = analyze(groups, method="equal_var", resamples=1000)
        self.assertAlmostEqual(r["primary"]["statistic"], 12)
        self.assertEqual(r["primary"]["df"], [2,6])
        self.assertAlmostEqual(r["primary"]["effect"]["estimate"], .8)
        self.assertEqual(len(r["pairwise"]), 3)
        self.assertTrue(all(t["p"] <= t["p_adjusted"] <= 1 for t in r["pairwise"]))
        ranks = analyze({"a":[1,1,1], "b":[2,2,2]}, method="rank")["primary"]
        self.assertAlmostEqual(ranks["p"], 2/20)
        self.assertEqual(ranks["effect"]["estimate"], -1)
        self.assertEqual(analyze({"a":[1,1],"b":[2,2]},method="mean")["status"], "not_estimable")
        family = [{"inference":{"primary":{"p":p}}} for p in [.02,.01,.5]]
        adjust(family)
        self.assertEqual([r["inference"]["primary"]["p_holm_endpoints"] for r in family],[.04,.03,.5])

    def test_missing_codes(self):
        cfg = settings(dict(case_id="codes", source={"path":"in.csv"}, dictionary="demo",
                            measures=[{"field":"x","unit":"g","missing":[-999]}]))
        rows = [dict(x=x) for x in [-999.0,"-999.00","",None,"broken","0"]]
        rec, q = prepare(rows,cfg)
        gs, _, _, d = endpoint(rows,rec,q,cfg,cfg["measures"][0])
        self.assertEqual(gs["All"], [0])
        self.assertEqual(d["flow"]["All"]["missing"], 4)
        self.assertEqual(d["flow"]["All"]["invalid"], 1)

    def test_sql(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = sqlite3.connect(root/"x.db")
            try:
                db.execute("CREATE TABLE readings (v REAL)")
                db.executemany("INSERT INTO readings VALUES (?)", [(2,),(2,),(3,)])
                db.commit()
            finally:
                db.close()
            data, ev = load_source({"path":"x.db","table":"readings"},root,None)
            sample = [{"v":"3"},{"v":"2"},{"v":"2"}]
            self.assertTrue(compare_rows(sample,data,numeric=["v"])["match"])
            self.assertFalse(compare_rows(sample[:-1],data,numeric=["v"])["match"])
            with self.assertRaises(SourceError):
                load_source({"path":"x.db","query":"SELECT absent FROM readings"},root,None)

    def test_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            case, output = Path(temp)/"case.json", Path(temp)/"result.json"
            case.write_text(json.dumps({"case_id":"local","output_contract":{"required_fields":["value"]}}))
            output.write_text(json.dumps({"case_id":"local"}))
            with self.assertRaises(ValueError):
                contract(case,output)
            output.write_text(json.dumps({"case_id":"local","value":1}))
            contract(case,output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
