"""Render from the actual machine-readable results, keeping table and prose in sync."""
from pathlib import Path


def fmt(x):
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(t) for t in x) + "]"
    if isinstance(x, float):
        return f"{x:.5g}"
    if x is None:
        return "—"
    return str(x).replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def pvalue(p):
    return "< 1e-300（尾概率数值下溢或低于显示精度）" if p is not None and p < 1e-300 else fmt(p)


def test_line(item, unit):
    e = item["effect"]
    group = " / ".join(fmt(g) for g in item.get("groups", []))
    measure = unit if e["unit"] == "data" else "秩" if e["unit"]=="rank" else "无量纲"
    return (f"| {group} | {fmt(item['method'])} | {fmt(item['statistic'])} | {fmt(item['df'])} | "
            f"{pvalue(item['p'])} | {pvalue(item.get('p_adjusted'))} | {fmt(e['name'])} | "
            f"{fmt(e['estimate'])} {fmt(measure)} | {fmt(e['ci'])} | {fmt(e['ci_method'])} |")


def interpret(d, cfg, m):
    inf = d.get("inference") or {}
    main = inf.get("primary")
    if not main:
        if inf.get("by_group") and m.get("method")=="km":
            return "各组仅估计生存曲线，不检验组间差异。"
        return "仅作描述，未获得可解释的总体检验。" if cfg["design"] != "describe" else "按指定范围仅概括观测样本。"
    e = main["effect"]
    p = main["p"]
    groups = list(d["summary"])
    statement = []
    if len(groups) == 2:
        a, b = groups
        statement.append(f"按 {a}、{b} 的顺序比较。")
    elif len(groups)>2:
        statement.append("总体检验不定位具体组别。")
    if inf.get("pairwise"):
        statement.append(f"组对比较的校正范围为本指标全部组对，采用 {cfg['adjustment'].upper()} 方法。")
    if e["name"] in {"eta_squared", "rank_eta_squared"}:
        scale = "合并秩" if e["name"] == "rank_eta_squared" else "原观测"
        statement.append(f"{scale}的组间平方和占样本总平方和的 {e['estimate']:.2%}，这一比例受组样本构成影响。")
    elif e["name"] == "cliffs_delta":
        statement.append(f"从两组各随机抽取一项，首组值更大的概率减次组值更大的概率，估计为 {fmt(e['estimate'])}。")
    elif e["name"] == "paired_sign_balance":
        statement.append(f"{main['nonzero']} 个非零差中，正差比例减负差比例为 {fmt(e['estimate'])}，零差有 {main['zero']} 对。")
    elif e["name"]=="matched_rank_biserial":
        statement.append("配对秩二列相关的正方向代表首组较大的差值占更多秩和。")
    elif e["name"]=="risk_difference":
        statement.append(f"事件 {inf['event']} 的首组比例减次组比例为 {100*e['estimate']:.3g} 个百分点。")
    elif e["name"]=="cramers_v":
        statement.append("Cramér’s V 表示类别关联强度，不表示单一的方向或因果关系。")
    elif d["kind"]=="correlation":
        statement.append("相关系数刻画样本中的线性或单调关系，不用于因果判断。")
    elif d["kind"]=="regression":
        statement.append("系数为其他已纳入变量保持不变时的条件关联。总体检验不代表每个系数均显著。")
    if e["name"]=="mean_difference" and e["estimate"] is not None and len(groups)==2:
        x, u = e["estimate"], d["unit"]
        statement.append(f"第一组减第二组的均值差估计为 {fmt(x)} {u}。")
        if e.get("ci"):
            l, h = e["ci"]
            statement.append(f"区间宽 {fmt(h-l)} {u}，" +
                             ("包含零，数据仍与零差异相容。" if l <= 0 <= h else "区间与零分离。"))
            if m.get("important_difference"):
                delta = float(m["important_difference"])
                if l >= delta or h <= -delta:
                    note = "整个区间均达到同方向的预设差异幅度。"
                elif l > -delta and h < delta:
                    note = "区间落在该幅度以内，等效结论仍需相应设计。"
                else:
                    note = "区间跨越了实际意义边界，是否达到这一幅度仍有不确定性。"
                statement.append(f"据预设阈值 ±{fmt(delta)} {u}，{note}")
    if main.get("mc_se_approx") and abs(p-cfg["alpha"]) <= 2*main["mc_se_approx"]:
        statement.append("模拟误差可能影响临界判定，需增加置换轮数后复核。")
    elif p is not None:
        adj = main.get("p_adjusted_endpoints")
        decision = adj if adj is not None else p
        basis = f"跨指标 {cfg['adjustment'].upper()} 校正后" if adj is not None else "本项双侧或总体检验"
        statement.append(f"{basis}在 α={cfg['alpha']} 下" +
                         ("有反对原假设的统计证据。" if decision <= cfg["alpha"] else "证据不足以拒绝原假设，不能据此断言无效或等效。"))
    if not m.get("important_difference") or e["unit"] != "data" or not e.get("ci"):
        statement.append("缺乏可用的同尺度实际意义判据，需结合领域标准判断。")
    if inf.get("status") != "ok":
        statement.append("推断证据不完整，使用前先核查警告。")
    return "".join(statement)


def render(result, cfg, out):
    q = result.get("quality", {})
    src = result.get("source", {})
    lines = [
        f"# 统计分析记录 · {fmt(result['case_id'])}", "",
        f"运行状态 **{result['status']}**。输入为 {fmt(src.get('path'))}，共 {fmt(q.get('n_input'))} 行。",
        f"字段依据为 {fmt(cfg.get('dictionary') or '待核实').rstrip('。')}。",
        f"设计为 {fmt(cfg.get('design'))}。" + (fmt(cfg.get('design_basis')).rstrip('。')+"。" if cfg.get('design_basis') else ""),
        f"整行重复的额外记录有 {fmt(q.get('exact_extra_rows'))} 行，策略为 {fmt(cfg.get('duplicates'))}。"
        f"结构性排除 {fmt(q.get('excluded_by_structure'))} 行，详见 records.csv。",
        "",
    ]
    if result.get("crosscheck"):
        lines.append("与另一数据源按指定列逐行核对，" + ("取值和重复次数一致。" if result["crosscheck"].get("match") else "未通过，请核查来源。"))
    lines.extend("- " + fmt(v) for v in (result["issues"] + q.get("warnings", []) + q.get("hold", [])))
    lines += ["", f"置信水平为 {100*(1-cfg['alpha']):g}%。均值表用逐项 t 区间，须满足抽样和分布条件。"
              "检验表单列各效应的区间方法。空项表示不适用或不可估，完整精度见 analysis.json。"]
    if cfg["adjustment"]=="bh":
        lines.append("BH 以错误发现率为控制目标，需核查独立或适当正依赖条件。")
    for d in result["measures"]:
        lines += ["", f"## {fmt(d['field'])}（{fmt(d.get('unit'))}）", ""]
        if "error" in d:
            lines.append(fmt(d["error"]))
            continue
        kind = d["kind"]
        numeric = kind not in ("binary","categorical","time_to_event")
        lines += [f"类型 {kind}。{d['routing_reason']}。纳入 {d['n_used']} 行，排除 {d['n_excluded']} 行。","",
                  "|组别|候选|缺失|无效|越界|未配对|使用|" + ("IQR 标记|均值|SD|中位数|Q1|Q3|范围|均值区间|" if numeric else ""),
                  "|---|" + "---:|"*(14 if numeric else 6)]
        for g, s in d["summary"].items():
            fl = d["flow"][g]
            vals = [g] + [fl[k] for k in ("eligible","missing","invalid","outside_bounds","unpaired","used","iqr_flags")]
            if numeric:
                vals += [s.get(k) for k in ("mean","sd","median","q1","q3")]
                vals += [[s.get("minimum"), s.get("maximum")], s.get("mean_t_ci")]
            else:
                vals.pop()
            lines.append("|" + "|".join(fmt(v) for v in vals) + "|")
        if d.get("figure"):
            lines += ["", f"![观测分布]({d['figure']})"]
        if d["paired"]:
            s = d["paired"]["difference"]
            lines += ["", f"配对差共 {s['n']} 对，均值 {fmt(s.get('mean'))}，差值界外标记 {d['paired']['flags']} 对。"]
        inf = d.get("inference") or {}
        if kind in ("binary","categorical"):
            import tables
            if not inf.get("primary"):
                lines += [""]+[f"- {fmt(g)} 的频数为 {fmt(s['counts'])}。" for g,s in d["summary"].items()]
            if inf:
                lines += tables.render(inf)
        elif kind in ("regression","correlation") and inf:
            import models
            lines += models.render(inf)
        elif kind in ("time_to_event","count") and inf:
            import events
            lines += events.render(inf)
        diag = inf.get("diagnostics", {})
        if kind=="continuous" and diag.get("shapiro"):
            lines += ["", "### 检验前诊断", "", "|对象|n|Shapiro W|p|偏度|最大绝对标准分|Anderson A²|5% 参考界|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for z in diag["shapiro"]:
                lines.append("|" + "|".join([fmt(z["group"]), fmt(z["n"]), fmt(z["shapiro_W"]),
                             pvalue(z["shapiro_p"]),fmt(z["skewness"]),fmt(z["max_abs_z"]),
                             fmt(z.get("anderson_A2")),fmt(z.get("anderson_critical_5pct"))]) + "|")
            lev = diag["levene_median"]
            lines += ["", lev.get("reason") or
                      f"以中位数为中心的 Levene 检验 F = {fmt(lev['statistic'])}，df = {fmt(lev['df'])}，p = {pvalue(lev['p'])}。"]
        if inf.get("primary") and kind=="continuous":
            lines += ["", fmt(inf["rationale"]), "",
                      "|组次序|检验|统计量|df|p|组对校正 p|效应|估计|逐项区间|区间方法|",
                      "|---|---|---:|---:|---:|---:|---|---:|---|---|"]
            lines += [test_line(t, d["unit"]) for t in [inf["primary"], *inf["pairwise"]]]
            for test in [inf["primary"],*inf["pairwise"]]:
                std=test.get("standardized_effect")
                if std:
                    lines += ["", f"{' / '.join(fmt(x) for x in test['groups'])} 的 {std['name']} 为 {fmt(std['estimate'])}，"
                              f"无量纲区间 {fmt(std['ci'])}（{std['ci_method']}）。"]
            if inf.get("sensitivity"):
                lines += ["","### 同样本敏感性对照","","仅核查估计目标与假设变化的影响，保留预定主分析。",""]
                for t in inf["sensitivity"]:
                    if "error" in t:
                        lines.append(f"- {t['route']} 无法估计，{fmt(t['error'])}")
                    else:
                        e=t["effect"]
                        lines.append(f"- {t['method']} 统计量 {fmt(t['statistic'])}，df {fmt(t['df'])}，"
                                     f"p {pvalue(t['p'])}，{e['name']} {fmt(e['estimate'])}，区间 {fmt(e['ci'])}。{fmt(t['caveat'])}")
        main=inf.get("primary") or {}
        if "p_adjusted_endpoints" in main:
            lines += ["", f"跨 {main['family_size']} 个预设主检验，{main['endpoint_adjustment'].upper()} 校正 p 为 {pvalue(main['p_adjusted_endpoints'])}。"]
        lines += ["", d["interpretation"], ""]
        if d["sensitivity"]:
            for g, s in d["sensitivity"].items():
                lines.append(f"- 暂去标记观测后 {fmt(g)} 剩 {s['n']} 条，均值 {fmt(s['mean'])}，中位数 {fmt(s['median'])}。")
        lines += ["- " + fmt(w) for w in d["warnings"] + d["hold"] + inf.get("warnings", [])]
    lines += ["", "## 解释边界", "",
              "区间描述在给定模型和重复抽样程序下的估计精度。个体取值范围另见描述表。"
              "逐项区间和多重校正的检验采用不同口径。选择性缺失、混杂与簇内依赖会改变解释。"
              "未经设计支持，结论限于观察到的关联。", "",
              "逐行定位见 audit.csv，计算规则见 rules.json，检验前诊断、来源、单位和警告见 analysis.json，运行记录见 run.log。"]
    (Path(out) / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
