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
from corrections import adjust_p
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
        r = analyze(groups, method="equal_var", resamples=1000, pairwise=True)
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

    def test_classification(self):
        from tables import analyze as analyze_table, verify
        groups={"A":["yes"]*4+["no"]*2,"B":["no"]*6}
        t=analyze_table(groups,kind="binary",levels=["yes","no"],event="yes",alpha=.05,
                        seed=5,resamples=1000,pairwise=False,adjustment="holm")
        verify(t,groups)
        self.assertAlmostEqual(t["primary"]["p"],2*math.comb(6,4)/math.comb(12,4))
        self.assertAlmostEqual(t["primary"]["effect"]["estimate"],4/6)
        self.assertTrue(t["primary"]["effects"]["OR"]["unbounded_upper"])
        groups={"A":list("abc"*12),"B":list("aabbbc"*6),"C":list("abcccc"*6)}
        t=analyze_table(groups,kind="categorical",levels=list("abc"),event=None,alpha=.05,
                        seed=5,resamples=1000,pairwise=True,adjustment="bh")
        verify(t,groups)
        self.assertEqual(t["primary"]["df"],4)
        self.assertEqual(len(t["pairwise"]),3)
        self.assertIsNotNone(t["primary"]["effect"]["ci"])

    def test_models(self):
        from models import analyze as model, verify
        xs=list(range(15))
        data={"x":xs,"y":[4+2*x+(-1)**x for x in xs]}
        for kind,method in [("correlation","pearson"),("correlation","spearman"),("regression","ols")]:
            obj=model(data,kind=kind,field="y",units={"x":"s","y":"g"},method=method,resamples=1000)
            self.assertIsNotNone(obj["primary"])
            verify(obj,data)
            if method=="ols":
                self.assertAlmostEqual(obj["coefficients"][1]["estimate"],2.)

    def test_adjustment_and_wilcoxon(self):
        self.assertEqual(adjust_p([.03,.01,.6],"bh"),[.045,.03,.6])
        paired=analyze({"a":[2,4,6,8],"b":[1,2,3,4]},paired=True,method="wilcoxon")
        self.assertAlmostEqual(paired["primary"]["p"],2/16)
        tied=analyze({"a":[.4]*6+[.2],"b":[.3]*7},paired=True,method="wilcoxon")
        self.assertEqual(tied["primary"]["statistic"],4)
        self.assertAlmostEqual(tied["primary"]["p"],.125)
        independent=analyze({"a":[1,2,3],"b":[4,5,6],"c":[7,8,9]},method="rank",resamples=1000)
        self.assertEqual(independent["pairwise"],[])

    def test_events(self):
        import events
        self.assertEqual(events._km(range(1,25),[1]*24,.05)["median"],12)
        m=dict(kind="time_to_event",status_field="done",method="logrank",unit="d")
        xs={"A":[1,2,3],"B":[1,3,4]}
        aux={"A":{"done":[1,1,0]},"B":{"done":[0,1,1]}}
        r=events.analyze(xs,aux,m,.05)
        self.assertAlmostEqual(r["by_group"]["A"]["curve"][1]["survival"],1/3)
        self.assertEqual(r["by_group"]["B"]["median"],3)
        self.assertAlmostEqual(r["primary"]["statistic"],(1/2+1/2-1/3)**2/(1/4+1/4+2/9))
        m=dict(kind="count",method="poisson",exposure="t",exposure_unit="d",unit="件")
        r=events.analyze({"A":[1,3],"B":[1,1]}, {"A":{"t":[2,2]},"B":{"t":[2,2]}},m,.05)
        self.assertAlmostEqual(r["primary"]["effect"]["estimate"],2)
        self.assertAlmostEqual(r["primary"]["p"],44/64)

    def test_safeguards(self):
        from cohort import route
        cfg=settings(dict(case_id="local",design="independent",group="g",subject_id="id",design_basis="demo",
                          dictionary={"y":{"kind":"binary","event":"Y"}},source={"path":"demo.csv"},
                          measures=[{"field":"y"}]))
        rows=[dict(g="A",id="1",y="N"),dict(g="B",id="1",y="Y")]
        records,q=prepare(rows,cfg)
        self.assertTrue(q["hold"])
        self.assertEqual(route(rows,records,cfg,cfg["measures"][0])["kind"],"binary")
        binary_rows=[dict(g="A",id="1",y="1"),dict(g="B",id="2",y="0")]
        rec2,_=prepare(binary_rows,cfg)
        self.assertTrue(route(binary_rows,rec2,cfg,{"field":"y","unit":"1"})["unconfirmed"])
        other=settings(dict(case_id="codes",source={"path":"demo.csv"},dictionary="demo",
                            measures=[dict(field="y",unit="g")],missing=[-999]))
        self.assertEqual(settings(other),other)
        records,q=prepare([{"y":"-999.0"},{"y":"2"}],other)
        self.assertEqual(endpoint([{"y":"-999.0"},{"y":"2"}],records,q,other,other["measures"][0])[0]["All"],[2.])
        with self.assertRaises(ValueError):
            settings(dict(cfg,measures=[{"field":"y","kind":"continuous"}]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
