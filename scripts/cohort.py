"""Preserve record identity and build a separate denominator for every endpoint."""
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
import math

import numpy as np
from scipy import stats


def label(value):
    return "" if value is None else str(value).strip()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def finite(value):
    try:
        x = float(value)
        return x if math.isfinite(x) and not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        return None


def missing_value(value, tokens, numeric_codes):
    if label(value) in tokens:
        return True
    if numeric_codes:
        try:
            x = Decimal(label(value))
            return x.is_finite() and x in numeric_codes
        except InvalidOperation:
            pass
    return False


def settings(plan):
    """Canonicalize defaults. Fail closed on misspelled policy knobs."""
    cfg = dict(design="describe", group=None, levels=[], pair_id=None, key=[],
               duplicates="review", duplicate_basis="", missing=[""], dates={},
               dictionary="", design_basis="", seed=42, resamples=4000, alpha=0.05,
               missing_limit=0.30, plot=True, crosscheck=None)
    extra = set(plan) - set(cfg) - {"case_id", "source", "measures"}
    require(not extra, f"未知配置字段 {sorted(extra)}")
    cfg.update(plan)
    require(label(cfg.get("case_id")), "需填写 case_id")
    require(isinstance(cfg.get("source"), dict) and cfg["source"].get("path"), "需指定 source.path")
    if cfg["crosscheck"] is not None:
        cross = cfg["crosscheck"]
        require(isinstance(cross, dict) and "source" in cross and set(cross) <= {"source", "mapping", "numeric"},
                "crosscheck 须含 source，可另指定 mapping 和 numeric")
    require(cfg["design"] in ("describe", "independent", "paired"), "design 应为 describe / independent / paired")
    require(cfg["design"] == "describe" or cfg["group"], "比较任务需指定 group")
    require(bool(cfg["pair_id"]) == (cfg["design"] == "paired"), "仅配对分析指定 pair_id，且必须提供")
    require(not cfg["group"] or cfg["group"] != cfg["pair_id"], "配对标识与组别不可相同")
    for name in ("key", "levels", "missing", "measures"):
        require(isinstance(cfg.get(name), list), f"{name} 必须为数组")
    require(isinstance(cfg["dates"], dict), "dates 须为字段名至日期格式的映射")
    require(cfg["duplicates"] in ("review", "keep", "drop_exact"), "未知重复处理策略")
    require(isinstance(cfg["plot"], bool), "plot 需为布尔值")
    require(0 < cfg["alpha"] < 1 and 0 <= cfg["missing_limit"] <= 1, "alpha 或 missing_limit 越界")
    require(isinstance(cfg["seed"], int) and 0 <= cfg["seed"] < 2**32, "seed 应为无符号 32 位整数")
    require(isinstance(cfg["resamples"], int) and cfg["resamples"] >= 1000, "resamples 至少 1000")
    cfg["missing"] = sorted({"", *(label(x) for x in cfg["missing"])})
    cfg["levels"] = [label(x) for x in cfg["levels"]]
    require(len(set(cfg["levels"])) == len(cfg["levels"]) and not set(cfg["levels"]) & set(cfg["missing"]),
            "levels 有重复或含缺失标记")
    require(not cfg["levels"] or cfg["group"], "levels 需要 group")
    require(cfg["measures"], "measures 不可为空")
    fields = set()
    for m in cfg["measures"]:
        allowed = {"field", "unit", "scale", "bounds", "missing", "method", "important_difference", "basis"}
        require(isinstance(m, dict) and m.get("field"), "measures 每项需提供 field")
        require(set(m) <= allowed, f"指标配置含未知键 {sorted(set(m)-allowed)}")
        f = m["field"]
        require(f not in fields and f not in (cfg["group"], cfg["pair_id"]), f"指标重复或角色冲突 {f}")
        fields.add(f)
        require(isinstance(m.get("missing", []), list), "指标 missing 须为数组")
        require(m.get("method", "auto") in ("mean", "rank", "equal_var", "auto"), "未知检验方法")
        require((finite(m.get("scale", 1)) or 0) > 0, "scale 须为正数")
        require(isinstance(m.get("bounds", []), list), "bounds 须为二元数组")
        lo, hi = m.get("bounds", [None, None])
        require(all(v is None or finite(v) is not None for v in (lo, hi)), "bounds 仅允许数值或 null")
        require(lo is None or hi is None or float(lo) <= float(hi), "bounds 反向")
        if "important_difference" in m:
            require((finite(m["important_difference"]) or 0) > 0, "实际差异阈值须为正")
    return cfg


def prepare(rows, cfg):
    require(rows, "数据源没有记录")
    cols = list(rows[0])
    group, pair = cfg["group"], cfg["pair_id"]
    key = cfg["key"] or ([pair, group] if pair else [])
    missing_cols = set(key + [group, pair] + list(cfg["dates"])) - {None} - set(cols)
    require(not missing_cols, f"缺少结构字段 {sorted(missing_cols)}")
    missing = set(cfg["missing"])
    levels = list(cfg["levels"])
    if not levels:
        levels = list(dict.fromkeys(label(r[group]) for r in rows if label(r[group]) not in missing)) if group else ["All"]
    require(levels, "没有有效分组")
    if pair:
        require(len(levels) == 2, "配对模式需两个条件，三次及以上测量须专用模型")
    records, exact, keys = [], {}, defaultdict(list)
    date_errors = Counter()
    for i, row in enumerate(rows, 1):
        require(row.keys() == rows[0].keys(), f"第 {i} 条记录字段不一致")
        sig = tuple((type(row[k]).__name__, row[k]) for k in cols)
        first = exact.setdefault(sig, i)
        g = label(row[group]) if group else "All"
        rec = dict(row=i, level=g, pair=label(row[pair]) if pair else "",
                   duplicate_of=first if first != i else None, flags=[], exclude=[])
        if g not in levels:
            rec["exclude"].append("missing_group" if g in missing else "outside_levels")
        for k, fmt in cfg["dates"].items():
            val = label(row[k])
            if val in missing:
                continue
            try:
                datetime.strptime(val, fmt)
            except ValueError:
                date_errors[k] += 1
                rec["flags"].append(f"invalid_date:{k}")
        if first != i:
            rec["flags"].append("exact_duplicate")
            if cfg["duplicates"] == "drop_exact":
                rec["exclude"].append("drop_exact")
        if pair and rec["pair"] in missing:
            rec["exclude"].append("missing_pair_id")
        if key:
            ident = tuple(label(row[k]) for k in key)
            if any(v in missing for v in ident):
                rec["exclude"].append("missing_key")
            elif not rec["exclude"]:
                keys[ident].append(rec)
        records.append(rec)
    for members in keys.values():
        if len(members) > 1:
            for rec in members:
                rec["exclude"].append("unresolved_key")
    counts = Counter(e for rec in records for e in rec["exclude"])
    warnings, hold = [], []
    if counts["unresolved_key"]:
        hold.append("唯一键下仍有多条记录，已隔离冲突集合。需复核键定义、技术重复与聚类结构。")
    if counts["missing_key"]:
        warnings.append("缺少指定键的行已隔离，确认缺失是否有选择性。")
    if counts["missing_group"]:
        warnings.append("组别缺失的行无法分组，核对组别来源。")
    if date_errors:
        warnings.append("存在无法解析的日期，仅标记。若日期决定入组、配对或时间顺序，需先解决。")
    n_exact = len(rows) - len(exact)
    if n_exact and any(r["duplicate_of"] and r["level"] in levels for r in records):
        if cfg["duplicates"] == "review":
            hold.append("检测到整行相同的记录，尚不能判定是否独立。需核查后指明 keep 或 drop_exact。")
        elif not label(cfg["duplicate_basis"]):
            hold.append("重复记录的处理缺少依据，请填写 duplicate_basis。")
    if not label(cfg["dictionary"]):
        hold.append("缺少数据字典或字段语义的证据定位。")
    if cfg["design"] != "describe" and not label(cfg["design_basis"]):
        hold.append("独立性或配对依据不明，需从采样记录确认。")
    quality = dict(n_input=len(rows), columns=cols, levels=levels, key=key,
                   exact_extra_rows=n_exact, excluded_by_structure=sum(bool(r["exclude"]) for r in records),
                   reasons_overlap=dict(counts), invalid_dates=dict(date_errors),
                   global_missing={k: sum(label(r[k]) in missing for r in rows) for k in cols},
                   warnings=warnings, hold=hold)
    return records, quality


def describe(values, alpha):
    """Linear quantiles, Bessel-corrected SD, unscaled MAD, excess kurtosis."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    q1, med, q3 = np.quantile(a, [0.25, 0.5, 0.75], method="linear")
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n >= 2 else None
    spread = float(a.max() - a.min())
    stable = spread > 1e-14 * max(abs(float(a.max())), abs(float(a.min())))
    se = sd / math.sqrt(n) if sd is not None else None
    margin = float(stats.t.isf(alpha/2, n-1)) * se if se and stable else None
    return dict(n=n, mean=mean, sd=sd, se=se, median=float(med), q1=float(q1), q3=float(q3),
                iqr=float(q3-q1), mad=float(np.median(np.abs(a-med))),
                minimum=float(a.min()), maximum=float(a.max()), span=spread,
                skew=float(stats.skew(a, bias=False)) if n >= 3 and stable else None,
                excess_kurtosis=float(stats.kurtosis(a, bias=False)) if n >= 4 and stable else None,
                mean_t_ci=[mean-margin, mean+margin] if margin else None)


def fence(values):
    if len(values) < 4:
        return None
    l, h = np.quantile(values, [0.25, 0.75], method="linear")
    gap = 1.5 * (h-l)
    return [float(l-gap), float(h+gap)]


def outside(x, bounds):
    return bounds is not None and not (bounds[0] <= x <= bounds[1])


def endpoint(rows, records, quality, cfg, m):
    f, unit = m["field"], label(m.get("unit"))
    require(f in rows[0], f"指标不存在 {f}")
    codes = m.get("missing", [])
    nulls = set(cfg["missing"]) | {label(v) for v in codes}
    # Numeric JSON codes match equivalent textual forms. Literal text stays exact.
    numeric_codes = {Decimal(str(v)) for v in codes if type(v) in (float, int)}
    if any(type(r[f]) in (int, float) for r in rows):
        native_codes = {Decimal(v) for v in nulls if finite(v) is not None}
    else:
        native_codes = set()
    unknown = unit.lower() in {"", "未知", "不明", "unknown", "?", "na", "n/a", "待确认"}
    require(not unknown or float(m.get("scale", 1)) == 1, "单位不明，不能应用倍率")
    lo, hi = m.get("bounds", [None, None])
    levels = quality["levels"]
    pair = cfg["pair_id"]
    log = []
    per_level = {g: [] for g in levels}
    for raw, common in zip(rows, records):
        rec = {**common, "flags": list(common["flags"]), "exclude": list(common["exclude"]),
               "field": f, "raw": raw[f], "value": None, "unit": unit}
        log.append(rec)
        if not common["exclude"]:
            per_level[rec["level"]].append(rec)
        x = finite(raw[f])
        match_codes = native_codes if type(raw[f]) in (int, float) else numeric_codes
        if missing_value(raw[f], nulls, match_codes):
            rec["exclude"].append("missing")
        elif x is None or not math.isfinite(x * float(m.get("scale", 1))):
            rec["exclude"].append("invalid_numeric")
        else:
            x *= float(m.get("scale", 1))
            rec["value"] = x
            if (lo is not None and x < float(lo)) or (hi is not None and x > float(hi)):
                rec["exclude"].append("outside_bounds")

    hold, warnings = list(quality["hold"]), []
    if unknown:
        hold.append(f"{f} 单位未确认，仅展示原尺度的暂定描述。无量纲也应显式说明。")
    flow = {}
    valid = {}
    for g, rr in per_level.items():
        valid[g] = [r for r in rr if not r["exclude"]]
        flow[g] = dict(eligible=len(rr), missing=sum("missing" in r["exclude"] for r in rr),
                       invalid=sum("invalid_numeric" in r["exclude"] for r in rr),
                       outside_bounds=sum("outside_bounds" in r["exclude"] for r in rr),
                       valid_before_matching=len(valid[g]))
    if pair:
        by_id = {g: {r["pair"]: r for r in rr} for g, rr in valid.items()}
        require(all(len(v) == len(by_id[g]) for g, v in valid.items()), "每个配对标识在同一条件必须唯一")
        a, b = levels
        complete = [k for k in by_id[a] if k in by_id[b]]
        for g, rr in by_id.items():
            for k in rr.keys() - set(complete):
                rr[k]["exclude"].append("unpaired")
            valid[g] = [rr[k] for k in complete]
    limits = {}
    for g, rr in valid.items():
        limits[g] = fence([r["value"] for r in rr])
        for r in rr:
            if outside(r["value"], limits[g]):
                r["flags"].append("iqr")
        counts = flow[g]
        n = counts["eligible"]
        loss = (n-len(rr))/n if n else None
        counts.update(used=len(rr), unpaired=counts["valid_before_matching"]-len(rr), loss_rate=loss,
                      iqr_flags=sum("iqr" in r["flags"] for r in rr))
        if not rr:
            hold.append(f"{g} 无有效样本。")
        elif loss > cfg["missing_limit"]:
            hold.append(f"{g} 指标不可用或未配对占 {loss:.1%}，超过预设阈值，需审查选择偏倚。")
        if loss:
            warnings.append(f"{g} 仅分析可用观测，缺失机制未由数据证明。")
    groups = {g: [r["value"] for r in rr] for g, rr in valid.items()}
    paired_details = {}
    if pair:
        differences = [x-y for x, y in zip(groups[a], groups[b])]
        lim = fence(differences)
        for x, y, diff in zip(valid[a], valid[b], differences):
            if outside(diff, lim):
                x["flags"].append("difference_iqr")
                y["flags"].append("difference_iqr")
        paired_details = dict(order=[a, b], difference=describe(differences, cfg["alpha"]),
                              difference_fence=lim, flags=sum(outside(d, lim) for d in differences))
    marked = [r for rr in valid.values() for r in rr if {"iqr", "difference_iqr"} & set(r["flags"])]
    sensitivity = {}
    if marked:
        warnings.append("箱线界外值保留。另列暂去标记值后的中心位置，仅作敏感性检查。")
        bad = {r["pair"] if pair else r["row"] for r in marked}
        for g, rr in valid.items():
            kept = [r["value"] for r in rr if (r["pair"] if pair else r["row"]) not in bad]
            sensitivity[g] = dict(n=len(kept), mean=float(np.mean(kept)) if kept else None,
                                  median=float(np.median(kept)) if kept else None)
    clean = [r for rr in valid.values() for r in rr]
    n_used = sum(len(v) for v in groups.values())
    losses = sum(c["unpaired"] + c["missing"] + c["invalid"] + c["outside_bounds"] for c in flow.values())
    if (n_used != sum(not r["exclude"] for r in log)
            or n_used + losses + quality["excluded_by_structure"] != len(rows)):
        raise ArithmeticError("分析行数不守恒")
    detail = dict(field=f, unit=unit or None, flow=flow,
                  summary={g: describe(v, cfg["alpha"]) for g, v in groups.items()},
                  paired=paired_details, iqr_fences=limits, sensitivity=sensitivity,
                  n_used=n_used, n_excluded=len(log)-n_used, warnings=warnings, hold=hold)
    return groups, log, clean, detail
