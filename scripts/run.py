"""Run one declared study plan into a fresh output folder. All paths in plan are plan-relative."""
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import sqlite3
import sys
import time
import traceback
import warnings

from source import load_source, SourceError, compare_rows, inspect_source
from report import render, interpret
from check import read
from corrections import adjust_p

VERSION = "2.0.0"


def dump(path, obj):
    s = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(s + "\n", encoding="utf-8")
    tmp.replace(path)


def table(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False,allow_nan=False) if isinstance(v, (list,dict)) else v
                        for k, v in row.items()})


def versions():
    env = dict(python=platform.python_version(), platform=platform.platform(), sqlite=sqlite3.sqlite_version)
    for pkg in ("numpy", "scipy", "matplotlib", "jsonschema"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    return env


def adjust(results, method="holm"):
    """Reserve unresolved tests as non-rejections in the prespecified family."""
    family = [r for r in results if r.get("planned_test",True)]
    if len(family)<2:
        return
    mains = [(r.get("inference") or {}).get("primary") for r in family]
    adjusted = adjust_p([t["p"] if t else 1. for t in mains],method)
    for t,p in zip(mains,adjusted):
        if t:
            t.update(family_size=len(mains),p_adjusted_endpoints=p,endpoint_adjustment=method)
            t[f"p_{method}_endpoints"] = p


def variables(used, field, aux):
    return {field:[r["value"] for r in used],
            **{k:[r["aux"][k] for r in used] for k in aux}}


def by_group(used, groups, aux):
    return {g:{k:[r["aux"][k] for r in used if r["level"]==g] for k in aux} for g in groups}


def infer(gs,used,d,cfg,m):
    kind,method = m["kind"],m.get("method","auto")
    common = {k:cfg[k] for k in ("alpha","seed","resamples")}
    pairs = m.get("pairwise",cfg["pairwise"])
    if kind=="continuous":
        from inference import analyze
        return analyze(gs,method=method,paired=bool(cfg["pair_id"]),pairwise=pairs,
                       adjustment=cfg["adjustment"],sensitivity=m.get("sensitivity",cfg["sensitivity"]),**common)
    if kind in ("binary","categorical"):
        import tables
        from cohort import label
        return tables.analyze(gs,kind=kind,levels=d["categories"],event=label(m.get("event")) or None,
                              benefit=m.get("benefit"),pairwise=pairs,adjustment=cfg["adjustment"],**common)
    if kind in ("correlation","regression"):
        import models
        data = variables(used,d["field"],d["aux_fields"])
        return models.analyze(data,kind=kind,field=d["field"],units={d["field"]:d["unit"],**m["predictors"]},
                              method=method,**common)
    import events
    return events.analyze(gs,by_group(used,gs,d["aux_fields"]),m,cfg["alpha"])


def draw_result(gs,used,d,cfg,m,target):
    kind, inf = m["kind"], d["inference"] or {}
    kwargs = dict(path=target,seed=cfg["seed"])
    if kind in ("binary","categorical"):
        import tables
        if inf.get("primary"):
            return tables.draw(inf,field=d["field"],**kwargs)
        from plots import frequencies
        return frequencies(d,**kwargs)
    if kind in ("correlation","regression") and inf.get("primary"):
        import models
        return models.draw(inf, variables(used,d["field"],d["aux_fields"]),**kwargs)
    if kind in ("count","time_to_event") and inf.get("by_group"):
        import events
        return events.draw(inf,field=d["field"],**kwargs)
    if kind=="time_to_event":
        return None
    if m.get("chart")=="mean_ci":
        from plots import means
        return means(d,alpha=cfg["alpha"],**kwargs)
    from plots import draw
    return draw(gs,field=d["field"],unit=d["unit"] or "?",paired=bool(d["paired"]),**kwargs)


def run(plan, out):
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError(f"输出目录非空，请改用新目录保留旧记录 {out}")
    res = dict(case_id=None, version=VERSION, status="partial", stage="init",
               environment=versions(), issues=[], measures=[])
    logpath = out / "run.log"

    def log(msg):
        with logpath.open("a", encoding="utf-8") as fp:
            print(datetime.now(timezone.utc).isoformat(), msg, file=fp)

    def save(stage):
        res["stage"] = stage
        dump(out / "analysis.json", res)
        log(stage)

    cfg = {}
    save("reading_plan")
    try:
        here = Path(__file__).resolve().parent
        (out / "scripts").mkdir()
        for name in ("run.py","check.py","cohort.py","source.py","plots.py","inference.py","report.py",
                     "corrections.py","tables.py","models.py","events.py"):
            shutil.copyfile(here / name, out / "scripts" / name)
        if (here.parent / "requirements.txt").is_file():
            shutil.copyfile(here.parent / "requirements.txt", out / "requirements.txt")
        original = read(plan)
        res["case_id"] = original.get("case_id")
        dump(out / "plan.json", original)
        from cohort import settings, prepare, endpoint, route
        cfg = settings(deepcopy(original))
        dump(out / "rules.json", cfg)
        save("reading_source")
        rows, res["source"] = load_source(cfg["source"], plan.parent, out)
        if not rows:
            raise ValueError("原表或查询返回零条记录，保留来源与字段，不进行推断。")
        replay = deepcopy(cfg)
        replay["source"]["path"] = res["source"]["snapshot"]
        check = cfg["crosscheck"]
        if check is not None:
            save("crosschecking")
            try:
                other, res["other_source"] = load_source(check["source"], plan.parent, out)
                replay["crosscheck"]["source"]["path"] = res["other_source"]["snapshot"]
                res["crosscheck"] = compare_rows(rows, other, mapping=check.get("mapping"), numeric=check.get("numeric", []))
            except (KeyError, TypeError, ValueError, OSError) as err:
                res.setdefault("other_source", getattr(err, "evidence", {"status": "failed", "error": str(err)}))
                res["crosscheck"] = {"match": False, "error": str(err)}
                if res["other_source"].get("snapshot"):
                    replay["crosscheck"]["source"]["path"] = res["other_source"]["snapshot"]
                else:
                    replay["crosscheck"] = None
                    res["issues"].append("无第二源快照，replay.json 只能复算主源，须另行重查第二源。")
        dump(out / "replay.json", replay)
        save("building_cohorts")
        records, q = prepare(rows, cfg)
        res["quality"] = q
        res["field_audit"] = {k:{"observed_types":data,"global_missing":q["global_missing"][k],
             "dictionary":cfg["dictionary"].get(k) if isinstance(cfg["dictionary"],dict) else cfg["dictionary"]}
             for k,data in res["source"]["types"].items()}
        table(out / "records.csv", records)
        if check is not None and not res["crosscheck"]["match"]:
            q["hold"].append("来源核对未通过，未拼接或替换主源。核实投影、精度、版本与缺失码后重跑。")
        if cfg["design"] != "describe" and len(q["levels"]) > 20:
            q["hold"].append("分组超过 20 个水平，先排除 ID、连续字段及重复测量，另定对比族。")
        save("analyzing")
        audit, clean, summaries = [], [], []
        for index, m in enumerate(cfg["measures"], 1):
            try:
                m = route(rows,records,cfg,m)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    gs, entries, used, d = endpoint(rows, records, q, cfg, m)
                    d["planned_test"] = cfg["design"]!="describe" and (
                        m["kind"]!="time_to_event" or m.get("method")=="logrank")
                    d["inference"] = None
                    if (cfg["design"]!="describe" or m.get("method")=="km") and not d["hold"]:
                        d["inference"] = infer(gs,used,d,cfg,m)
                    d["warnings"].extend(str(w.message) for w in caught)
                d["status"] = "partial" if d["hold"] or (
                    d["inference"] and d["inference"]["status"] != "ok") else "ok"
                json.dumps(d, allow_nan=False)
                audit.extend(entries)
                clean.extend(used)
                for g, s in d["summary"].items():
                    summaries.append(dict(field=d["field"], unit=d["unit"], level=g, **s))
                if cfg["plot"] and d["n_used"]:
                    try:
                        target = out / f"distribution_{index:02d}.png"
                        notes = draw_result(gs,used,d,cfg,m,target)
                        if notes is not None:
                            d["warnings"].extend(notes)
                            d["figure"] = target.name
                            d["figure_n"] = {g:len(v) for g,v in gs.items()}
                    except Exception as err:
                        d["warnings"].append(f"绘图失败 {err}")
                        d["status"] = "partial"
                        log(traceback.format_exc())
            except Exception as err:
                log(traceback.format_exc())
                d = {"field":m["field"],"error":str(err),"status":"partial" if isinstance(err,ValueError) else "failed"}
            res["measures"].append(d)
            save(f"measure_{index}_{d['status']}")
        if audit:
            table(out / "audit.csv", audit)
            table(out / "clean.csv", clean, ["row","level","pair","field","raw","value","unit","flags","aux_raw","aux"])
            table(out / "summary.csv", summaries, ["field", "unit", "level", "n", "counts","mean", "sd", "se",
                  "median", "q1", "q3", "iqr", "mad", "minimum", "maximum", "span", "skew", "excess_kurtosis", "mean_t_ci"])
        adjust(res["measures"],cfg["adjustment"])
        for d, m in zip(res["measures"], cfg["measures"]):
            if "error" not in d:
                d["interpretation"] = interpret(d, cfg, m)
        statuses = {d["status"] for d in res["measures"]}
        res["status"] = "ok" if statuses == {"ok"} else "failed" if statuses == {"failed"} else "partial"
        save("reporting")
        render(read(out/"analysis.json"), cfg, out)
        res["stage"] = "finished"
    except Exception as err:
        log(traceback.format_exc())
        if isinstance(err, SourceError):
            res["source"] = err.evidence
            res["failure_kind"] = err.evidence["status"]
        elif isinstance(err, (FileNotFoundError, ModuleNotFoundError)):
            res["failure_kind"] = "missing"
        elif isinstance(err, (ValueError, KeyError)):
            res["failure_kind"] = "ambiguous"
        else:
            res["failure_kind"] = "failed"
        res["issues"].append(f"{type(err).__name__} {err}")
        res["status"] = "partial" if res["measures"] or (res.get("source",{}).get("status")=="ok"
                        and res["failure_kind"]=="ambiguous") else "failed"
    res["elapsed_seconds"] = round(time.monotonic() - start, 4)
    save(res["stage"])
    log(f"status={res['status']} elapsed={res['elapsed_seconds']}")
    manifest = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    dump(out / "sha256.json", manifest)
    print(json.dumps({"case_id": res["case_id"], "status": res["status"], "issues": res["issues"],
                      "file": str(out / "analysis.json")}, ensure_ascii=False))
    return {"ok": 0, "partial": 2, "failed": 1}[res["status"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path, nargs="?")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--inspect", type=Path, nargs="+", metavar="FILE")
    args = ap.parse_args()
    if args.inspect:
        code = 0
        for p in args.inspect:
            try:
                ev = inspect_source(p)
            except SourceError as exc:
                ev, code = exc.evidence, 1
            print(json.dumps(ev, ensure_ascii=False, indent=2, allow_nan=False))
        sys.exit(code)
    if not args.plan or not args.out:
        ap.error("需指定 PLAN 和 --out，或 --inspect FILE ...")
    try:
        sys.exit(run(args.plan.resolve(), args.out.resolve()))
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
