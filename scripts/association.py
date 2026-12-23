"""Explicit same-row Pearson / Spearman / simple OLS analysis of independent units."""
import argparse
from collections import Counter
from decimal import Decimal
from itertools import permutations
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import scipy
from scipy import stats

from check import read
from cohort import fence, finite, label, missing_value, outside, require
from source import load_source, SourceError


ASSUMPTIONS = {
    "pearson": "线性相关。零相关双侧检验假设二元正态，Fisher z 区间为近似区间。",
    "spearman": "用平均秩描述单调关联。独立性零假设下 y 可交换，完整对可独立重抽。",
    "ols": "含截距的条件均值线性，给定 x 的误差均值为零、独立、同方差且近似正态。",
}


def settings(plan):
    cfg = dict(id=None, missing=[], seed=42, resamples=4000, alpha=0.05,
               design_basis="", dictionary="")
    extra = set(plan) - set(cfg) - {"case_id", "source", "x", "y", "x_unit", "y_unit", "method"}
    require(not extra, f"未知配置字段 {sorted(extra)}")
    cfg.update(plan)
    require(type(cfg.get("case_id")) in (str, int, float) and label(cfg["case_id"]), "需填写 case_id")
    require(isinstance(cfg.get("source"), dict) and cfg["source"].get("path"), "需指定 source.path")
    require(cfg.get("method") in ASSUMPTIONS, "method 必须显式指定 pearson / spearman / ols")
    for k in ("x", "y", "x_unit", "y_unit"):
        require(isinstance(cfg.get(k), str) and cfg[k].strip(), f"需明确 {k}")
    fields = [cfg["x"], cfg["y"]]
    if cfg["id"] is not None:
        require(isinstance(cfg["id"], str) and cfg["id"].strip(), "id 应为列名")
        fields.append(cfg["id"])
    require(len(set(fields)) == len(fields), "x、y 与 id 不能是同一列")
    require(isinstance(cfg["missing"], list) and all(
        v is None or type(v) in (int, float, str) for v in cfg["missing"]), "missing 应为缺失码数组")
    require(type(cfg["seed"]) is int and 0 <= cfg["seed"] < 2**32, "seed 应为无符号 32 位整数")
    require(type(cfg["resamples"]) is int and cfg["resamples"] >= 1000, "resamples 至少 1000")
    a = cfg["alpha"]
    require(type(a) in (float, int) and 0 < a < 1 and 1-a/2 < 1, "alpha 超出可计算的 (0,1) 范围")
    return cfg


def pairs(rows, cfg, report):
    tokens = {"", *(label(v) for v in cfg["missing"])}
    codes = {Decimal(str(v)) for v in cfg["missing"] if type(v) in (int, float)}
    audit, issues, notes = report["audit"], report["issues"], report["warnings"]
    columns = set(report["source"]["columns"])
    absent = sorted({cfg["x"], cfg["y"], cfg["id"]} - columns - {None})
    if absent:
        issues.append(f"数据源缺列 {absent}，请核对字段映射或查询投影。")
    for key in ("x_unit", "y_unit"):
        if cfg[key].strip().lower() in {"?", "？", "unknown", "未知", "不明", "待确认", "na", "n/a"}:
            issues.append(f"{key} 未知，核对字典与量纲后再解读。")
    ids = Counter()
    for i, row in enumerate(rows, 1):
        entry = dict(row=i, exclude=[], flags=[])
        if cfg["id"]:
            ident = entry["id"] = label(row.get(cfg["id"]))
            if ident in tokens:
                entry["flags"].append("missing_id")
            else:
                ids[ident] += 1
        for name in ("x", "y"):
            raw = entry["raw_" + name] = row.get(cfg[name])
            if cfg[name] not in columns:
                entry[name] = None
                entry["exclude"].append("absent_" + name)
                continue
            missing = missing_value(raw, tokens, codes)
            entry[name] = None if missing else finite(raw)
            if entry[name] is None:
                entry["exclude"].append(("missing_" if missing else "invalid_") + name)
        audit.append(entry)
    for rec in audit:
        if ids[rec.get("id")] > 1:
            rec["flags"].append("duplicate_id")
    used = [r for r in audit if not r["exclude"]]
    if not cfg["id"]:
        notes.append("未指定 id，未核查独立单位唯一性。需从设计和原始记录确认，数值相同的行均保留。")
    elif any(r["flags"] for r in used):
        issues.append("有效对涉及缺失或重复 id，暂停推断。先核查独立单位、连接或重复测量。")
    counts = Counter(k for r in audit for k in r["exclude"])
    q = report["quality"] = dict(n_input=len(rows), n_used=len(used), n_excluded=len(rows)-len(used),
                                 missing_columns=absent, reasons_overlap=dict(counts), tie_excess={}, fences={})
    if counts:
        notes.append("仅用同一行 x、y 均有效的完整对。未插补，选择性缺失会影响外推。")
    if counts["invalid_x"] or counts["invalid_y"]:
        notes.append("无效数值与约定缺失分开记录，需回查原表、单位及检测限。")
    if len(used) < 2:
        issues.append("有效对不足 2，无法估计关联。")
    elif len(used) < 10:
        notes.append("有效对少于 10，小样本区间和诊断可能很不稳定。")
    for key in ("dictionary", "design_basis"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            issues.append(f"缺少 {key}，请核实字段语义与独立性依据。")
    arrays = []
    for k in ("x", "y"):
        a = np.array([r[k] for r in used], dtype=float)
        arrays.append(a)
        q["tie_excess"][k] = len(a) - len(np.unique(a))
        limits = q["fences"][k] = fence(a)
        for r in used:
            if outside(r[k], limits):
                r["flags"].append("outside_iqr_" + k)
        if len(a) and a.min() == a.max():
            issues.append(f"{k} 零方差，暂停关联推断，核查舍入与检测限。")
        elif len(a) and cfg["method"] != "spearman" and np.ptp(a) <= 1e-13*np.max(np.abs(a)):
            issues.append(f"{k} 近常量，请核对有效精度后重算。")
    if any("outside_iqr_" in flag for r in used for flag in r["flags"]):
        notes.append("保留超出 1.5 IQR 围栏的点。核对原值与影响，另报有依据的敏感性分析。")
    if any(q["tie_excess"].values()):
        notes.append("存在并列值，核对测量分辨率。Spearman 在原样本和每次重抽中均取平均秩。")
    return arrays[0], arrays[1], used


def pearson(x, y, cfg, report):
    n = len(x)
    r, p = map(float, stats.pearsonr(x, y))
    result = dict(estimate=r, ci=None, ci_method="Fisher z", p=p if n > 2 else None,
                  test="two-sided Pearson, H0: rho = 0", df=n-2 if n > 2 else None)
    if n < 4:
        report["issues"].append("Fisher z 区间需 n > 3。仅两对时不做检验。")
    elif 1 - abs(r) <= 16*np.finfo(float).eps:
        report["issues"].append("完全或数值上接近完全线性关联，Fisher z 区间不可可靠估计。")
    else:
        half = stats.norm.isf(cfg["alpha"]/2) / math.sqrt(n-3)
        result["ci"] = [math.tanh(math.atanh(r)+d) for d in (-half, half)]
    return result


def spearman(x, y, cfg, report):
    n, b, seed = len(x), cfg["resamples"], cfg["seed"]
    u, v = (stats.rankdata(a, method="average") - (n+1)/2 for a in (x, y))
    observed = float(u @ v)
    rho = observed / math.sqrt(float(u @ u)*float(v @ v))
    result = dict(estimate=rho, p=None, ci=None, ci_method="paired percentile bootstrap",
                  test="two-sided |rho_s| permutation, H0: independence", df=None)
    if n < 3:
        report["issues"].append("仅两对，只报告描述性秩相关。")
        return result
    # Half-integer ranks make the unnormalized permutation comparison exact.
    if n <= 8:
        total = math.factorial(n)
        extreme = sum(abs(float(u @ perm)) >= abs(observed) for perm in permutations(v))
        result.update(p=extreme/total, permutation=dict(exact=True, total=total, extreme=extreme))
    else:
        rng = np.random.default_rng([seed, 1])
        extreme = sum(abs(float(u @ rng.permutation(v))) >= abs(observed) for _ in range(b))
        p = (extreme+1)/(b+1)
        result.update(p=p, permutation=dict(exact=False, total=b, extreme=extreme,
                                          mc_se=math.sqrt(p*(1-p)/b)))
        if abs(p-cfg["alpha"]) <= 2*result["permutation"]["mc_se"]:
            report["warnings"].append("置换 p 靠近 alpha，增加重抽次数并保留本次结果。")
    if n < 4:
        report["issues"].append("有效对少于 4，不报告秩相关的重抽区间。")
        return result
    # Resample whole rows and recompute both ranks, including newly induced ties.
    rng = np.random.default_rng(seed)
    batch = max(1, 50000//n)
    values = []
    for start in range(0, b, batch):
        ix = rng.integers(n, size=(min(batch, b-start), n))
        a, d = (stats.rankdata(z[ix], axis=1, method="average")-(n+1)/2 for z in (x, y))
        den = np.sqrt(np.sum(a*a, axis=1)*np.sum(d*d, axis=1))
        valid = den > 0
        values.extend((np.sum(a*d, axis=1)[valid]/den[valid]).tolist())
    result["bootstrap"] = dict(seed=seed, requested=b, valid=len(values), degenerate=b-len(values))
    if len(values) < .95*b:
        report["issues"].append("有效重抽不足 95%，常量重样本过多，区间留空。")
    else:
        t = cfg["alpha"]/2
        lo, hi = np.quantile(values, [t, 1-t], method="linear")
        if hi-lo <= 16*np.finfo(float).eps:
            report["issues"].append("重抽区间退化，无法可靠量化不确定性。")
        else:
            result["ci"] = [float(lo), float(hi)]
    return result


def ols(x, y, used, cfg, report):
    n = len(x)
    df = n-2
    mx, my = x.mean(), y.mean()
    u, v = x-mx, y-my
    xx, yy = u @ u, v @ v
    slope = (u @ v)/xx
    intercept = my-slope*mx
    residual = v-slope*u
    sse = residual @ residual
    h = 1/n + u*u/xx
    diag = dict(sse=float(sse), residual_se=None, shapiro=None, variance_lm=None)
    result = dict(df=df, r_squared=float(1-sse/yy), diagnostics=diag,
                  test="two-sided coefficient t, H0: beta = 0", ci_method="Student t",
                  slope=dict(estimate=float(slope), unit=f'{cfg["y_unit"]}/{cfg["x_unit"]}'),
                  intercept=dict(estimate=float(intercept), unit=cfg["y_unit"]))
    for key in ("slope", "intercept"):
        result[key].update(se=None, t=None, p=None, ci=None)
    for i, row in enumerate(used):
        row.update(fitted=float(my+slope*u[i]), residual=float(residual[i]), leverage=float(h[i]),
                   standardized_residual=None, cooks_d=None)
        if h[i] > 4/n:
            row["flags"].append("high_leverage")
    notes = report["warnings"]
    if x.min() > 0 or x.max() < 0:
        notes.append("x=0 超出观测范围，截距涉及外推。")
    if df < 1 or sse <= (64*np.finfo(float).eps)**2*yy:
        report["issues"].append("残差自由度不足或残差近零。仅保留描述性拟合，不报告 t 推断及残差分布检验。")
        return result
    sigma = diag["residual_se"] = math.sqrt(sse/df)
    crit = stats.t.isf(cfg["alpha"]/2, df)
    for key, se in (("slope", sigma/math.sqrt(xx)), ("intercept", sigma*math.hypot(1/math.sqrt(n), mx/math.sqrt(xx)))):
        beta = result[key]["estimate"]
        t = beta/se
        result[key].update(se=float(se), t=float(t), p=float(2*stats.t.sf(abs(t), df)),
                           ci=[float(beta-crit*se), float(beta+crit*se)])
    for i, row in enumerate(used):
        if 1-h[i] <= 1e-12:
            row["flags"].append("unit_leverage")
            continue
        z = residual[i]/(sigma*math.sqrt(1-h[i]))
        cook = z*z*h[i]/(2*(1-h[i]))
        row.update(standardized_residual=float(z), cooks_d=float(cook))
        if abs(z) > 2 or cook > 4/n:
            row["flags"].append("review_influence")
    if any(set(r["flags"]) & {"high_leverage", "unit_leverage", "review_influence"} for r in used):
        notes.append("存在需复核的杠杆或影响点，均已保留。杠杆近 1 时标准化残差和 Cook 距离留空。")
    z = residual/sigma
    if n <= 5000:
        w, p = stats.shapiro(z)
        diag["shapiro"] = dict(w=float(w), p=float(p))
    else:
        notes.append("n > 5000，未计算 Shapiro–Wilk。")
    squares = z*z
    if np.ptp(squares) > 1e-12*np.max(squares):
        # Studentized Breusch–Pagan: n times auxiliary R² for e² ~ 1 + x.
        lm = n*float(np.corrcoef(x, squares)[0, 1])**2
        diag["variance_lm"] = dict(statistic=lm, df=1, p=float(stats.chi2.sf(lm, 1)))
    else:
        notes.append("平方残差近常量，方差辅助回归无法估计。")
    notes.append("残差检验只作探索。查看残差与拟合值图及采样顺序，核查曲率、异方差、相关误差和影响点。")
    return result


def analyze(path):
    report = dict(case_id=None, method=None, status="failed", source=None, plan=None, quality=None,
                  audit=[], result=None, assumptions=[], warnings=[], issues=[],
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__))
    try:
        plan = read(path)
        require(isinstance(plan, dict), "计划必须是 JSON 对象")
        report.update(case_id=plan.get("case_id"), method=plan.get("method"))
        cfg = settings(plan)
        method = cfg["method"]
        report.update(plan=cfg, confidence=1-cfg["alpha"],
                      assumptions=["每行对应一个独立单位，x 与 y 同行配对。", ASSUMPTIONS[method],
                                   "完整对代表目标样本。关联不支持单独作因果判断。"])
        rows, src = load_source(cfg["source"], path.parent, None)
        src.pop("preview", None)
        report["source"] = src
        report["status"] = "partial"
        with np.errstate(over="raise", invalid="raise", divide="raise"), warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            x, y, used = pairs(rows, cfg, report)
            if not report["issues"]:
                if method == "ols":
                    value = ols(x, y, used, cfg, report)
                else:
                    value = (pearson if method == "pearson" else spearman)(x, y, cfg, report)
                json.dumps(value, allow_nan=False)
                report["result"] = value
                if not report["issues"]:
                    report["status"] = "ok"
    except SourceError as exc:
        report["source"] = exc.evidence
        report["issues"].append(str(exc))
    except (ValueError, TypeError, ArithmeticError, OSError, RuntimeWarning) as exc:
        report["issues"].append(f"{type(exc).__name__}: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.out.exists() or args.out.is_symlink() or args.out.resolve() == args.plan.resolve():
            raise FileExistsError("请提供新的输出文件，不能覆盖计划或已有文件")
        report = analyze(args.plan.resolve())
        content = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            out.write(content + "\n")
        print(json.dumps(dict(status=report["status"], file=str(args.out), issues=report["issues"])))
        return {"ok": 0, "partial": 2, "failed": 1}[report["status"]]
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
