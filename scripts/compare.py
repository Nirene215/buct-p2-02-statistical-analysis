"""Reproducible, local script comparison on the bundled artificial measurements only."""
import argparse
import contextlib
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import statistics

from scipy import stats

from check import audit
from run import run, dump


def compare(out):
    base=Path(__file__).resolve().parents[1]/"example"
    out.mkdir(parents=True,exist_ok=False)
    with (base/"length.csv").open(encoding="utf-8",newline="") as fp:
        rows=list(csv.DictReader(fp))
    groups={g:[float(r["length_mm"]) for r in it if r["length_mm"]!="NA"]
            for g,it in groupby(sorted(rows,key=lambda r:r["method"]),key=lambda r:r["method"])}
    baseline=stats.ttest_ind(groups["A"],groups["B"])
    simple={"n":list(map(len,groups.values())),"groups":groups,"t":float(baseline.statistic),
            "p":float(baseline.pvalue),"method":"scipy.stats.ttest_ind default (pooled variance)"}
    dump(out/"baseline.json",simple)
    with (out/"verification.log").open("w",encoding="utf-8") as log, contextlib.redirect_stdout(log):
        code=run(base/"plan.json",out/"skill")
        if code!=0:
            raise ValueError("示例未成功，请核查 skill/run.log")
        res=audit(out/"skill")
    measure=res["measures"][0]
    inf=measure["inference"]
    t=inf["primary"]
    report=(out/"skill"/"report.md").read_text(encoding="utf-8")
    # Independent reconstruction by specimen ID. One reading per unit is the demo rule.
    unit={r["specimen"]:r for r in rows if r["length_mm"]!="NA"}
    a,b=[[float(r["length_mm"]) for r in unit.values() if r["method"]==g] for g in ("A","B")]
    ref=stats.ttest_ind(a,b,equal_var=False)
    delta=statistics.mean(a)-statistics.mean(b)
    def evaluate(raw):
        test,control=(simple,True) if raw else (t,False)
        observed=[test["t"] if control else test["statistic"],test["p"]]
        checks=dict(n=test["n"]==[len(a),len(b)],
                    variance_policy=test["method"]=="Welch t",
                    diagnostics=not control and bool(inf["diagnostics"]["shapiro"]) and
                        inf["diagnostics"]["levene_median"]["p"] is not None,
                    t_and_p=all(math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12)
                                for x,y in zip(observed,[ref.statistic,ref.pvalue])),
                    effect_and_ci=not control and math.isclose(test["effect"]["estimate"],delta) and
                        all(math.isclose(x,y) for x,y in zip(test["effect"]["ci"],ref.confidence_interval())),
                    report=not control and all(f"{x:.5g}" in report for x in
                        (test["statistic"],test["p"],test["effect"]["estimate"],*test["effect"]["ci"])))
        return checks
    comparison={"scope":"synthetic example only, script baseline, no platform agent comparison",
        "references":{"n":[len(a),len(b)],"mean_difference":delta,"welch_t":float(ref.statistic),
                      "p":float(ref.pvalue),"ci":list(map(float,ref.confidence_interval()))},
        "baseline":evaluate(True),"skill":evaluate(False)}
    dump(out/"comparison.json",comparison)
    if not all(comparison["skill"].values()):
        raise ArithmeticError("示例与独立计算不一致")
    return comparison


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    print(json.dumps(compare(ap.parse_args().out),indent=2,ensure_ascii=False))
