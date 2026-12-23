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
               missing_limit=0.30, plot=True, crosscheck=None, adjustment="holm", pairwise=False,
               sensitivity=True, subject_id=None)
    extra = set(plan) - set(cfg) - {"case_id", "source", "measures"}
    require(not extra, f"未知配置字段 {sorted(extra)}")
    cfg.update(plan)
    require(label(cfg.get("case_id")), "需填写 case_id")
    require(isinstance(cfg.get("source"), dict) and cfg["source"].get("path"), "需指定 source.path")
    if cfg["crosscheck"] is not None:
        cross = cfg["crosscheck"]
        require(isinstance(cross, dict) and "source" in cross and set(cross) <= {"source", "mapping", "numeric"},
                "crosscheck 须含 source，可另指定 mapping 和 numeric")
    if "design" not in plan and cfg["pair_id"]:
        cfg["design"] = "paired"
    if "design" not in plan and any(m.get("predictors") for m in cfg.get("measures", [])):
        cfg["design"] = "association"
    require(cfg["design"] in ("describe", "independent", "paired", "repeated", "association"), "未知研究设计")
    require(cfg["design"] in ("describe","association") or cfg["group"], "组间比较需指定 group")
    require(cfg["design"] != "association" or not cfg["group"], "关联模型需单独计划，不能隐式合并各组")
    require(not cfg["pair_id"] or cfg["design"] in ("paired","repeated"), "不能将同一对象的配对观测当独立组")
    require(cfg["adjustment"] in ("holm","bh"), "adjustment 只接受 holm 或 bh")
    require(isinstance(cfg["pairwise"],bool) or cfg["pairwise"]=="dunn", "pairwise 需为布尔值或 dunn")
    require(isinstance(cfg["sensitivity"],bool), "sensitivity 需为布尔值")
    require(not cfg["group"] or cfg["group"] != cfg["pair_id"], "配对标识与组别不可相同")
    for name in ("key", "levels", "missing", "measures"):
        require(isinstance(cfg.get(name), list), f"{name} 必须为数组")
    require(isinstance(cfg["dates"], dict), "dates 须为字段名至日期格式的映射")
    require(cfg["duplicates"] in ("review", "keep", "drop_exact"), "未知重复处理策略")
    require(isinstance(cfg["plot"], bool), "plot 需为布尔值")
    require(0 < cfg["alpha"] < 1 and 0 <= cfg["missing_limit"] <= 1, "alpha 或 missing_limit 越界")
    require(isinstance(cfg["seed"], int) and 0 <= cfg["seed"] < 2**32, "seed 应为无符号 32 位整数")
    require(isinstance(cfg["resamples"], int) and cfg["resamples"] >= 1000, "resamples 至少 1000")
    numbers = [x for x in cfg["missing"] if type(x) in (float,int)]
    cfg["missing"] = sorted({"", *(label(x) for x in cfg["missing"])}) + numbers
    cfg["levels"] = [label(x) for x in cfg["levels"]]
    require(len(set(cfg["levels"])) == len(cfg["levels"]) and not set(cfg["levels"]) & set(cfg["missing"]),
            "levels 有重复或含缺失标记")
    require(not cfg["levels"] or cfg["group"], "levels 需要 group")
    require(cfg["measures"], "measures 不可为空")
    fields = set()
    for m in cfg["measures"]:
        allowed = {"field", "unit", "scale", "bounds", "missing", "method", "important_difference", "basis",
                   "kind","event","categories","predictors","aux_missing","status_field","exposure","exposure_unit",
                   "benefit","pairwise","sensitivity","chart"}
        require(isinstance(m, dict) and m.get("field"), "measures 每项需提供 field")
        require(set(m) <= allowed, f"指标配置含未知键 {sorted(set(m)-allowed)}")
        f = m["field"]
        if isinstance(cfg["dictionary"], dict):
            entry = cfg["dictionary"].get(f)
            if isinstance(entry, dict):
                for k in ("unit","kind","event","categories","missing","status_field","exposure","exposure_unit"):
                    if k in entry:
                        if k=="kind" and entry[k]=="continuous" and m.get("predictors"):
                            require(m.get(k,"auto") in ("auto","regression","correlation","continuous"),"连续结局与模型类型不符")
                            continue
                        require(k not in m or m[k]==entry[k], f"{f} 字典和指标配置的 {k} 冲突")
                        m[k] = entry[k]
        require(f not in fields and f not in (cfg["group"],cfg["pair_id"],cfg["subject_id"]), f"指标重复或角色冲突 {f}")
        fields.add(f)
        require(isinstance(m.get("missing", []), list), "指标 missing 须为数组")
        require(m.get("method", "auto") in ("mean","rank","equal_var","auto","wilcoxon","pearson",
                "spearman","ols","km","logrank","poisson"), "未知检验方法")
        require(isinstance(m.get("categories",[]),list), "categories 应为有序数组")
        require(isinstance(m.get("predictors",{}),dict), "predictors 应为列名到单位的映射")
        require(isinstance(m.get("aux_missing",{}),dict), "aux_missing 应为列名到缺失码数组的映射")
        if isinstance(cfg["dictionary"],dict):
            for col,unit in m.get("predictors",{}).items():
                entry=cfg["dictionary"].get(col,{})
                if isinstance(entry,dict):
                    require("unit" not in entry or unit==entry["unit"],f"{col} 的字典和预测变量单位冲突")
        for col in [*m.get("predictors",{}), m.get("exposure"), m.get("status_field")]:
            entry=cfg["dictionary"].get(col,{}) if isinstance(cfg["dictionary"],dict) and col else {}
            if isinstance(entry,dict) and "missing" in entry:
                codes = m.setdefault("aux_missing",{}).setdefault(col,entry["missing"])
                require(codes==entry["missing"],f"{col} 的缺失码与字典冲突")
            if col and col==m.get("exposure") and isinstance(entry,dict) and entry.get("unit"):
                require(m.setdefault("exposure_unit",entry["unit"])==entry["unit"],f"{col} 的暴露单位与字典冲突")
        require(isinstance(m.get("pairwise",False),bool) or m["pairwise"]=="dunn", "未知组对配置")
        require(m.get("chart","distribution") in ("distribution","mean_ci"),"未知图形")
        require(isinstance(m.get("sensitivity",True),bool),"sensitivity 需为布尔值")
        require(m.get("benefit") in ("higher","lower",None),"benefit 需为 higher 或 lower")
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
    missing_cols = set(key + [group, pair, cfg["subject_id"]] + list(cfg["dates"])) - {None} - set(cols)
    require(not missing_cols, f"缺少结构字段 {sorted(missing_cols)}")
    missing = set(cfg["missing"])
    levels = list(cfg["levels"])
    if not levels:
        levels = list(dict.fromkeys(label(r[group]) for r in rows if label(r[group]) not in missing)) if group else ["All"]
    require(levels, "没有有效分组")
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
    if cfg["design"] == "repeated" or cfg["design"]=="paired" and (len(levels)!=2 or not pair):
        hold.append("重复测量或缺少两个条件的配对键，仅作分层描述。需核实对象、时点和相关结构，未拟合混合模型。")
    if cfg["subject_id"] and cfg["design"] in ("independent","association"):
        ids = [label(r[cfg["subject_id"]]) for r,s in zip(rows,records) if not s["exclude"]]
        if len(set(ids))!=len(ids) or any(v in missing for v in ids):
            hold.append("对象标识重复或缺失，不能确认独立性。核对是否重复测量或聚类。")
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
    if not cfg["dictionary"] or not label(cfg["dictionary"]):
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


def route(rows, records, cfg, m):
    """Return an analysis plan. Never infer exposure, event direction or pairing from row order."""
    m = dict(m)
    f, method = m["field"], m.get("method","auto")
    require(f in rows[0], f"缺少指标 {f}")
    kind = m.get("kind","auto").lower().replace("-","_")
    if kind=="continuous" and m.get("predictors"):
        kind="auto"
    reason = "按计划或结构化字典指定的指标类型"
    if kind in ("paired","repeated"):
        require(cfg["design"] in ("paired","repeated"), "配对/重复测量须声明设计与对象标识")
        kind = "continuous"
    if kind=="auto":
        reason = "按列角色与指定方法识别"
        if m.get("status_field") or method in ("km","logrank"):
            kind = "time_to_event"
        elif m.get("exposure") or method=="poisson":
            kind = "count"
        elif m.get("predictors") or method in ("pearson","spearman","ols"):
            kind = "regression" if method=="ols" or len(m.get("predictors",{}))>1 else "correlation"
        elif m.get("event") is not None or m.get("categories"):
            kind = "binary" if m.get("event") is not None or len(m["categories"])==2 else "categorical"
        elif method in ("rank","mean","equal_var","wilcoxon"):
            kind = "continuous"
        else:
            skip = set(cfg["missing"]) | {label(x) for x in m.get("missing", [])}
            observed = {label(r[f]) for r,c in zip(rows,records) if not c["exclude"] and label(r[f]) not in skip}
            if observed and ((len(observed)>1 and {finite(v) for v in observed}=={0,1}) or all(finite(x) is None for x in observed)):
                kind = "binary" if len(observed)==2 else "categorical"
                reason = "仅按取值推测类别，需核对字典"
                m["unconfirmed"] = True
            else:
                kind = "continuous"
                reason = "有数值与单位，按连续量分析" if m.get("unit") else "未指定类型，按原尺度尝试数值描述"
    valid = {"continuous":("auto","mean","rank","equal_var","wilcoxon"), "count":("auto","poisson"),
             "time_to_event":("auto","km","logrank"), "binary":("auto",), "categorical":("auto",),
             "correlation":("auto","pearson","spearman"), "regression":("auto","ols")}
    require(kind in valid and method in valid[kind],f"方法 {method} 与类型 {kind} 不相容")
    require(not (m.get("categories") or m.get("event") is not None) or kind in ("binary","categorical"),"类别或事件定义与模型不符")
    require(not m.get("benefit") or kind=="binary","获益方向只适用于二分类目标")
    require(not m.get("predictors") or kind in ("regression","correlation"), "预测变量角色不适用")
    require(not m.get("status_field") or kind=="time_to_event","删失标识只能用于时间事件")
    require(not m.get("exposure") or kind=="count","暴露量只用于计数")
    if kind in ("binary","categorical"):
        require(not any(k in m for k in ("bounds","scale","important_difference")), "分类变量不能按连续尺度变换")
        m["unit"] = m.get("unit") or "类别"
    if kind=="count":
        m["unit"] = m.get("unit") or "次"
        require(float(m.get("scale",1))==1,"计数必须使用原始整数")
    m.update(kind=kind, routing_reason=reason)
    return m


def endpoint(rows, records, quality, cfg, m):
    f, unit = m["field"], label(m.get("unit"))
    require(f in rows[0], f"指标不存在 {f}")
    codes = m.get("missing", [])
    nulls = set(cfg["missing"]) | {label(v) for v in codes}
    # Numeric JSON codes match equivalent textual forms. Literal text stays exact.
    numeric_codes = {Decimal(str(v)) for v in codes+cfg["missing"] if type(v) in (float, int)}
    if any(type(r[f]) in (int, float) for r in rows):
        native_codes = {Decimal(str(v)) for v in nulls if finite(v) is not None}
    else:
        native_codes = set()
    unknown = unit.lower() in {"", "未知", "不明", "unknown", "?", "na", "n/a", "待确认"}
    require(not unknown or float(m.get("scale", 1)) == 1, "单位不明，不能应用倍率")
    lo, hi = m.get("bounds", [None, None])
    levels = quality["levels"]
    kind = m.get("kind","continuous")
    discrete = kind in ("binary","categorical")
    pair = cfg["pair_id"] if len(levels)==2 and cfg["design"]=="paired" else None
    categories = [label(x) for x in m.get("categories",[])]
    require(len(set(categories))==len(categories) and not set(categories)&nulls,"类别重复或与缺失码冲突")
    aux = list(m.get("predictors",{})) + [m[k] for k in ("status_field","exposure") if m.get(k)]
    require(len(set(aux))==len(aux) and not set(aux)&{f,cfg["pair_id"],cfg["group"],cfg["subject_id"]},"辅助字段角色冲突")
    require(not set(aux)-rows[0].keys(),f"缺少辅助列 {sorted(set(aux)-rows[0].keys())}")
    require(set(m.get("aux_missing",{}))<=set(aux),"aux_missing 包含未知辅助字段")
    aux_codes = {}
    for col in aux:
        codes = m.get("aux_missing",{}).get(col,[])
        tokens = set(cfg["missing"]) | {label(v) for v in codes}
        aux_codes[col] = tokens,{Decimal(str(v)) for v in tokens if finite(v) is not None}
    log = []
    per_level = {g: [] for g in levels}
    for raw, common in zip(rows, records):
        rec = {**common, "flags": list(common["flags"]), "exclude": list(common["exclude"]),
               "field": f, "raw": raw[f], "value": None, "unit": unit,
               "aux_raw": {k:raw[k] for k in aux}, "aux": {}}
        log.append(rec)
        if not common["exclude"]:
            per_level[rec["level"]].append(rec)
        x = finite(raw[f])
        match_codes = native_codes if type(raw[f]) in (int, float) else numeric_codes
        if missing_value(raw[f], nulls, match_codes):
            rec["exclude"].append("missing")
        elif discrete:
            rec["value"] = label(raw[f])
            if categories and rec["value"] not in categories:
                rec["exclude"].append("unknown_category")
        elif x is None or not math.isfinite(x * float(m.get("scale", 1))):
            rec["exclude"].append("invalid_numeric")
        else:
            x *= float(m.get("scale", 1))
            rec["value"] = x
            if ((lo is not None and x < float(lo)) or (hi is not None and x > float(hi)) or
                    kind=="count" and (x<0 or not x.is_integer()) or kind=="time_to_event" and x<0):
                rec["exclude"].append("outside_bounds")
        for col in aux:
            value = finite(raw[col])
            if missing_value(raw[col], *aux_codes[col]):
                rec["flags"].append("missing:"+col)
                code = "missing"
            elif (value is None or col==m.get("status_field") and value not in (0,1)
                  or col==m.get("exposure") and value<=0):
                rec["flags"].append("invalid:"+col)
                code = "invalid_numeric"
            else:
                rec["aux"][col] = value
                continue
            if not rec["exclude"]:
                rec["exclude"].append(code)

    hold, warnings = list(quality["hold"]), []
    if m.get("unconfirmed"):
        hold.append("类别仅按数据推测，请用字段字典确认 kind 和事件方向。")
    if isinstance(cfg["dictionary"],dict) and f not in cfg["dictionary"]:
        hold.append("结构化字典缺少当前字段。")
    if discrete and any("unknown_category" in r["exclude"] for r in log):
        hold.append("发现未声明的类别，核对类别编码后再推断。")
    if kind!="continuous" and cfg["design"] in ("paired","repeated"):
        hold.append("仅连续结局支持内置配对推断。分类配对须核对不一致对，不能使用独立列联表。")
    if kind in ("regression","correlation"):
        if isinstance(cfg["dictionary"],dict):
            for k in aux:
                info = cfg["dictionary"].get(k,{})
                if isinstance(info,dict) and info.get("kind") in ("categorical","id","date"):
                    hold.append(f"{k} 是分类、标识或日期字段。须先明确编码及参照水平。")
        if cfg["design"]!="association" or not aux or (kind=="correlation" and len(aux)!=1):
            hold.append("关联分析须用 association 设计，并提供预测变量。相关分析只支持一个 X。")
        if any(label(u).lower() in ("","?","未知","unknown","待确认","不明","na","n/a") for u in m.get("predictors",{}).values()):
            hold.append("预测变量单位待确认。")
    elif cfg["design"]=="association":
        hold.append("association 仅适用于回归或相关任务。")
    if kind=="binary" and not label(m.get("event")) and cfg["design"]!="describe":
        hold.append("二分类比较需明确事件值，不能根据编码推测方向。")
    if kind=="count" and cfg["design"]!="describe" and (m.get("method")!="poisson" or
            not m.get("exposure") or not label(m.get("exposure_unit"))):
        hold.append("计数推断需明确要求 poisson，并提供正暴露量和时间或人时单位。")
    if kind=="time_to_event" and (m.get("method") not in ("km","logrank") or not m.get("status_field")):
        hold.append("仅在明确指定 km 或 logrank、时间单位和事件列后估计生存曲线。")
    if cfg["design"]=="describe" and m.get("method") not in (None,"auto","km"):
        hold.append("describe 仅作描述，指定的推断方法需要明确研究设计。")
    if unknown:
        hold.append(f"{f} 单位未确认，仅展示原尺度的暂定描述。无量纲也应显式说明。")
    flow = {}
    valid = {}
    for g, rr in per_level.items():
        valid[g] = [r for r in rr if not r["exclude"]]
        flow[g] = dict(eligible=len(rr), missing=sum("missing" in r["exclude"] for r in rr),
                       invalid=sum(bool({"invalid_numeric","unknown_category"} & set(r["exclude"])) for r in rr),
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
        limits[g] = None if discrete or kind=="time_to_event" else fence([r["value"] for r in rr])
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
    if pair and not discrete:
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
    if discrete:
        categories = categories or list(dict.fromkeys(r["value"] for r in clean))
        if kind=="binary" and cfg["design"]!="describe" and (len(categories)!=2 or label(m.get("event")) not in categories):
            hold.append("二元类别或事件水平不明确，不能生成 2×2 表。")
    summary = {g: ({"n":len(v),"counts":dict(Counter(v))} if discrete else
                    {"n":len(v)} if kind=="time_to_event" else describe(v,cfg["alpha"])) for g,v in groups.items()}
    detail = dict(field=f, unit=unit or None, flow=flow, kind=kind, categories=categories,
                  routing_reason=m.get("routing_reason"), aux_fields=aux, summary=summary,
                  paired=paired_details, iqr_fences=limits, sensitivity=sensitivity,
                  n_used=n_used, n_excluded=len(log)-n_used, warnings=warnings, hold=hold)
    return groups, log, clean, detail
