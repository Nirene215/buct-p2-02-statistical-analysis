"""按预先声明的 0/1 编码，比较两个独立组的事件比例。"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from check import ensure, read
from source import SourceError, load_source


def label(value):
    return "" if value is None else str(value).strip()


def code(value):
    """Treat a literal 0 or 1 with an optional decimal .0 suffix as the same code."""
    text = label(value)
    return text[0] if re.fullmatch(r"[01](?:\.0+)?", text) else text


def settings(plan):
    required = {"case_id", "source", "dictionary", "design", "design_basis", "group", "levels",
                "outcome", "event", "non_event"}
    ensure(isinstance(plan, dict), "计划必须为 JSON 对象")
    ensure(plan.get("design") == "independent",
           "必须确认 design 为 independent。配对、匹配、分层、聚类、加权或重复测量设计不适用。")
    ensure(required <= plan.keys(), f"缺少配置 {sorted(required - plan.keys())}")
    extra = plan.keys() - required - {"id", "missing", "alpha"}
    ensure(not extra, f"不支持配置 {sorted(extra)}。仅处理独立两组，不能忽略配对、匹配、分层或权重。")
    ensure(type(plan["case_id"]) in (str, int) and label(plan["case_id"]), "需提供原始 case_id")
    ensure(isinstance(plan["source"], dict) and isinstance(plan["source"].get("path"), str)
           and plan["source"]["path"].strip(), "需提供 source.path")
    fields = ["group", "outcome"] + (["id"] if "id" in plan else [])
    for key in fields + ["dictionary", "design_basis"]:
        ensure(isinstance(plan[key], str) and plan[key].strip(), f"{key} 必须为非空文本")
    ensure(len({plan[k] for k in fields}) == len(fields), "group、outcome、id 须为不同的列")
    levels, missing = plan["levels"], plan.get("missing", [])
    ensure(isinstance(levels, list) and len(levels) == 2, "levels 必须是两个有序组别")
    ensure(isinstance(missing, list), "missing 必须为缺失码数组")
    outcomes = [plan["event"], plan["non_event"]]
    ensure(not any(isinstance(v, (dict, list, bool)) for v in levels + outcomes + missing),
           "请按字典明确使用 0/1 编码和标量缺失码，不接受布尔值")
    nulls = {""} | {label(v) for v in missing}
    ensure(not {code(v) for v in missing}.intersection({"0", "1"}), "0/1 不能同时作为缺失码")
    levels, outcomes = list(map(code, levels)), list(map(code, outcomes))
    for values in (levels, outcomes):
        ensure(set(values) == {"0", "1"}, "两组和两类结局均须使用明确的 0/1 编码，各不相同")
    alpha = plan.get("alpha", .05)
    ensure(type(alpha) in (float, int) and 0 < alpha < 1 and 1 - alpha/2 < 1,
           "alpha 必须在 (0,1) 内，且双精度能区分 1 与 1−alpha/2")
    return dict(plan, levels=levels, event=outcomes[0], non_event=outcomes[1],
                missing=sorted(nulls), id=plan.get("id"), alpha=alpha)


def tabulate(rows, r):
    levels, categories = r["levels"], [r["event"], r["non_event"]]
    missing, key = set(r["missing"]), r["id"]
    issues, warnings = r["issues"], r["warnings"]
    fields = {r["group"], r["outcome"], key} - {None}
    absent = fields - set(r["source"]["columns"])
    if absent:
        r.update(missing_fields=sorted(absent), n_input=len(rows), n_used=None,
                 n_excluded=None, table=None, groups={}, exclusions=None)
        issues.append(f"数据已读取，缺少列 {sorted(absent)}，无法确定分母与四格表。")
        return
    if key:
        ids = Counter(label(row[key]) for row in rows)
    else:
        columns = r["source"]["columns"]
        distinct = {tuple((type(row[k]), row[k]) for k in columns) for row in rows}
        r["exact_extra_rows"] = len(rows) - len(distinct)
        warnings.append("未给 id，无法核验单位唯一性。已统计整行相同的额外记录，相同观测可来自不同单位，未自动去重。")
    groups = {g: dict(total=0, n=0, event=0, non_event=0, excluded=0,
                      missing_outcome=0, invalid_outcome=0) for g in levels}
    exclusions, counts = [], Counter()
    cell_rows = {k: [] for k in "abcd"}
    for i, row in enumerate(rows, 1):
        g, y = code(row[r["group"]]), code(row[r["outcome"]])
        reasons = []
        if g not in groups:
            reasons.append("missing_group" if g in missing else "outside_levels")
        else:
            groups[g]["total"] += 1
        if key:
            unit = label(row[key])
            if unit in missing:
                reasons.append("missing_id")
            elif ids[unit] > 1:
                reasons.append("duplicate_id")
        if y not in categories:
            reason = "missing_outcome" if y in missing else "invalid_outcome"
            reasons.append(reason)
            if g in groups:
                groups[g][reason] += 1
        if reasons:
            if g in groups:
                groups[g]["excluded"] += 1
            exclusions.append(dict(row=i, level=g or None, raw_group=row[r["group"]],
                                   raw_outcome=row[r["outcome"]], reasons=reasons))
            counts.update(reasons)
        else:
            groups[g]["n"] += 1
            groups[g]["event" if y == categories[0] else "non_event"] += 1
            cell = "abcd"[2*levels.index(g)+categories.index(y)]
            cell_rows[cell].append(i)

    if counts["duplicate_id"]:
        issues.append("原始记录存在重复 id，全部冲突行已隔离。请核对重复、配对或聚类设计，暂停推断。")
    if counts["outside_levels"] or counts["invalid_outcome"]:
        issues.append("存在未声明为缺失的非 0/1 分组或结局码，暂停推断。请核对字典，多分类需另选方法。")
    if exclusions:
        warnings.append("仅分析两组完整有效行。请核查排除原因及组间损失差异，选择偏倚可能影响估计。")
    for g, s in groups.items():
        n = s["n"]
        s["risk"] = s["event"]/n if n else None
        s["row_proportions"] = [s[k]/n if n else None for k in ("event", "non_event")]
        ensure(n == s["event"] + s["non_event"] == s["total"] - s["excluded"], "组内行数不守恒")
        if not n:
            issues.append(f"组 {g} 无有效分母，无法比较。")
    table = [[s["event"], s["non_event"]] for s in groups.values()]
    margins = [sum(col) for col in zip(*table)]
    used = sum(margins)
    ensure(used + len(exclusions) == len(rows), "总行数不守恒")
    cells = {k: len(v) for k, v in cell_rows.items()}
    ensure(list(cells.values()) == table[0]+table[1], "原始行定位与四格计数不一致")
    r.update(n_input=len(rows), n_used=used, n_excluded=len(exclusions),
             exclusions=exclusions, reasons_overlap=dict(counts), groups=groups,
             table=table, cells=cells, cell_rows=cell_rows, column_totals=margins,
             column_proportions=[[x/n if n else None for x, n in zip(row, margins)] for row in table],
             expected=[[sum(row)*n/used for n in margins] for row in table] if used else None)


def wilson(k, n, z):
    middle = k + z*z/2
    half = z * math.sqrt(k*(n-k)/n + z*z/4)
    return [(middle-half)/(n+z*z) if k else 0., (middle+half)/(n+z*z) if k < n else 1.]


def ratio(numerator, denominator, estimate, variance, z, correction, method):
    """Retain the unadjusted point separately from the point used for the log CI."""
    raw = numerator/denominator if denominator else None
    state = "finite" if denominator else ("positive_infinity" if numerator else "undefined")
    se = math.sqrt(variance)
    center = math.log(estimate)
    return dict(estimate=estimate, raw_estimate=raw, raw_estimate_state=state,
                correction=correction, se_log=se, ci_method=method, unit="无量纲",
                ci=[math.exp(center-z*se), math.exp(center+z*se)])


def analyze(r):
    import scipy
    from scipy import stats

    r["scipy_version"] = scipy.__version__
    (a, b), (c, d) = r["table"]
    n, m, alpha = a+b, c+d, r["alpha"]
    p, q = a/n, c/m
    z = float(stats.norm.isf(alpha/2))
    (pl, pu), (ql, qu) = wilson(a, n, z), wilson(c, m, z)
    for group, interval in zip(r["groups"].values(), ([pl, pu], [ql, qu])):
        group["risk_wilson_ci"] = interval
    rd = p - q
    effects = r["effects"]
    effects["RD"] = dict(estimate=rd, unit="比例差，乘 100 为百分点",
                         ci=[max(-1., rd - math.hypot(p-pl, qu-q)),
                             min(1., rd + math.hypot(pu-p, q-ql))],
                         ci_method="Newcombe-Wilson")

    if not min(r["column_totals"]):
        r["issues"].append("结局恒定，缺少列边际变异。仅保留原比例与 RD，未做关联检验或 RR、OR 推断。")
        return

    smallest = min(min(row) for row in r["expected"])
    sparse = []
    if n + m < 40:
        sparse.append("总有效 n < 40")
    if smallest < 5:
        sparse.append("最小期望频数 < 5")
    if min(a, b, c, d) < 5:
        sparse.append("最小观察频数 < 5")
    if sparse:
        result = stats.fisher_exact(r["table"], alternative="two-sided")
        r["test"] = dict(method="Fisher exact", reason="、".join(sparse), alternative="two-sided",
                         statistic=a, statistic_name="固定边际下第一组事件数", df=None,
                         p=float(result.pvalue), continuity_correction=False)
    else:
        chi, value, df, _ = stats.chi2_contingency(r["table"], correction=False)
        r["test"] = dict(method="Pearson chi-square", reason="总有效 n ≥ 40，所有期望和观察频数均 ≥ 5",
                         alternative="two-sided", statistic=float(chi), statistic_name="χ²",
                         df=int(df), p=float(value), continuity_correction=False)

    # Haldane–Anscombe adjustment affects only RR, OR and their standard errors.
    h = 0.5 if min(a, b, c, d) == 0 else 0.0
    A, B, C, D = (x+h for x in (a, b, c, d))
    N, M = A+B, C+D
    r["ratio_table"] = [[A, B], [C, D]]
    if h:
        r["warnings"].append("存在零格，RR、OR 的点估计和对数区间使用四格各加 0.5 的校正。"
                             "原始分母、风险、RD、期望数及 Fisher 检验均未校正。")
    if sparse:
        r["warnings"].append("样本小或频数稀疏，比值的对数区间仅为近似，可能很不稳定。"
                             "检验和区间构造不同，不从区间反推 Fisher p 值。")
    effects["RR"] = ratio(a*m, c*n, (A*M)/(C*N), B/(A*N)+D/(C*M), z, h, "Katz log")
    effects["OR"] = ratio(a*d, b*c, (A*D)/(B*C), 1/A+1/B+1/C+1/D, z, h, "Woolf log")


def run(plan_path, target):
    result = dict(case_id=None, status="failed", source=None, issues=[], warnings=[],
                  expected=None, test=None, effects={})
    try:
        plan = read(plan_path)
        if isinstance(plan, dict):
            result["case_id"] = plan.get("case_id")
        cfg = settings(plan)
        spec = cfg.pop("source")
        source_path = (plan_path.parent / spec["path"]).resolve()
        if source_path == target.resolve() or source_path in target.resolve().parents:
            raise FileExistsError("输出路径与数据源冲突")
        result.update(cfg, confidence_level=1-cfg["alpha"], exposed=cfg["levels"][0],
                      control=cfg["levels"][1], python_version=sys.version.split()[0],
                      plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                      unit="每个独立观察单位贡献一行，组内事件数除以该组有效单位数",
                      direction="levels[0] 为暴露组，levels[1] 为对照组。RD 为暴露减对照，RR 和 OR 为暴露除以对照。",
                      assumptions=["两组互斥，组内外单位独立，每单位仅计一次，结局定义和观察窗一致。",
                                   "按组抽样，组内可估事件概率。完整行能代表目标组时才可外推。",
                                   "双侧检验两组事件概率相等。区间逐项报告，与检验并非同一方法反演。"])
        rows, evidence = load_source(spec, plan_path.parent, None)
        evidence.pop("preview", None)
        result["source"] = evidence
        tabulate(rows, result)
        if not result["issues"]:
            analyze(result)
        result["status"] = "partial" if result["issues"] else "ok"
    except FileExistsError:
        raise
    except (ValueError, TypeError, ArithmeticError, OSError, ImportError, RuntimeError) as exc:
        if isinstance(exc, SourceError):
            result["source"] = exc.evidence
        result["issues"].append(f"{type(exc).__name__}: {exc}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="新 JSON 文件，拒绝覆盖")
    args = parser.parse_args()
    try:
        if (args.out.resolve() == args.plan.resolve() or args.plan.resolve() in args.out.resolve().parents
                or args.out.exists() or args.out.is_symlink()):
            raise FileExistsError(f"请使用新的输出文件 {args.out}")
        result = run(args.plan, args.out)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", errors="backslashreplace") as stream:
            stream.write(payload + "\n")
        print(result["status"])
        return {"ok": 0, "partial": 2, "failed": 1}[result["status"]]
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
