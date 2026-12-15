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

VERSION = "1.0.0"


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
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                        for k, v in row.items()})


def versions():
    env = dict(python=platform.python_version(), platform=platform.platform(), sqlite=sqlite3.sqlite_version)
    for pkg in ("numpy", "scipy", "matplotlib", "jsonschema"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    return env


def adjust(results):
    """Holm across planned primary endpoints. Reserve unresolved tests as non-rejections."""
    if len(results) < 2:
        return
    mains = [(r.get("inference") or {}).get("primary") for r in results]
    ordered = sorted([t for t in mains if t], key=lambda t: t["p"])
    prev = 0.0
    for i, t in enumerate(ordered):
        prev = max(prev, min(1.0, (len(mains)-i)*t["p"]))
        t["p_holm_endpoints"] = prev
        t["family_size"] = len(mains)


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
        for name in ("run.py", "check.py", "cohort.py", "source.py", "plots.py", "inference.py", "report.py"):
            shutil.copyfile(here / name, out / "scripts" / name)
        if (here.parent / "requirements.txt").is_file():
            shutil.copyfile(here.parent / "requirements.txt", out / "requirements.txt")
        original = read(plan)
        res["case_id"] = original.get("case_id")
        dump(out / "plan.json", original)
        from cohort import settings, prepare, endpoint
        from inference import analyze
        cfg = settings(deepcopy(original))
        dump(out / "rules.json", cfg)
        save("reading_source")
        rows, res["source"] = load_source(cfg["source"], plan.parent, out)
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
        table(out / "records.csv", records)
        if check is not None and not res["crosscheck"]["match"]:
            q["hold"].append("来源核对未通过，未拼接或替换主源。核实投影、精度、版本与缺失码后重跑。")
        if cfg["design"] != "describe" and len(q["levels"]) > 20:
            q["hold"].append("分组超过 20 个水平，先排除 ID、连续字段及重复测量，另定对比族。")
        save("analyzing")
        audit, clean, summaries = [], [], []
        for index, m in enumerate(cfg["measures"], 1):
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    gs, entries, used, d = endpoint(rows, records, q, cfg, m)
                    d["warnings"].extend(str(w.message) for w in caught)
                d["inference"] = None
                if cfg["design"] != "describe" and not d["hold"]:
                    d["inference"] = analyze(gs, method=m.get("method", "auto"), paired=bool(cfg["pair_id"]),
                                             alpha=cfg["alpha"], seed=cfg["seed"], resamples=cfg["resamples"])
                d["status"] = "partial" if d["hold"] or (
                    d["inference"] and d["inference"]["status"] != "ok") else "ok"
                json.dumps(d, allow_nan=False)
                audit.extend(entries)
                clean.extend(used)
                for g, s in d["summary"].items():
                    summaries.append(dict(field=d["field"], unit=d["unit"], level=g, **s))
                if cfg["plot"] and d["n_used"]:
                    try:
                        from plots import draw
                        target = out / f"distribution_{index:02d}.png"
                        d["warnings"].extend(draw(gs, field=m["field"], unit=d["unit"] or "?",
                                                  paired=bool(cfg["pair_id"]), path=target, seed=cfg["seed"]))
                        d["figure"] = target.name
                    except Exception as err:
                        d["warnings"].append(f"绘图失败 {err}")
                        d["status"] = "partial"
                        log(traceback.format_exc())
            except Exception as err:
                log(traceback.format_exc())
                d = {"field": m["field"], "error": str(err), "status": "failed"}
            res["measures"].append(d)
            save(f"measure_{index}_{d['status']}")
        if audit:
            table(out / "audit.csv", audit)
            table(out / "clean.csv", clean, ["row", "level", "pair", "field", "raw", "value", "unit", "flags"])
            table(out / "summary.csv", summaries, ["field", "unit", "level", "n", "mean", "sd", "se",
                  "median", "q1", "q3", "iqr", "mad", "minimum", "maximum", "span", "skew", "excess_kurtosis", "mean_t_ci"])
        adjust(res["measures"])
        for d, m in zip(res["measures"], cfg["measures"]):
            if "error" not in d:
                d["interpretation"] = interpret(d, cfg, m)
        statuses = {d["status"] for d in res["measures"]}
        res["status"] = "ok" if statuses == {"ok"} else "failed" if statuses == {"failed"} else "partial"
        save("reporting")
        render(res, cfg, out)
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
        res["status"] = "partial" if res["measures"] else "failed"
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
