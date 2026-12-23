"""Independent categorical outcomes. Keep events in column zero of a binary table."""
from collections import Counter
from itertools import combinations
import math

import numpy as np
from scipy import special, stats

from corrections import adjust_p


def _effect(name, value, ci, method, alpha):
    return dict(name=name, estimate=value, ci=ci, ci_method=method, confidence_level=1-alpha,
                ci_scope="marginal", unit="dimensionless")


def _wilson(a, n, alpha):
    z = float(stats.norm.isf(alpha/2))
    p = a/n
    half = z*math.sqrt(p*(1-p)/n + (z/(2*n))**2)
    center = p + z*z/(2*n)
    k = 1 + z*z/n
    return [0.0 if a == 0 else (center-half)/k, 1.0 if a == n else (center+half)/k]


def _binary(t, alpha, sparse, benefit):
    (a, b), (c, d) = t.tolist()
    n, m = a+b, c+d
    x, y = a/n, c/m
    xl, xu = _wilson(a, n, alpha)
    yl, yu = _wilson(c, m, alpha)
    rd = x-y
    lo = rd-math.hypot(x-xl, yu-y)
    hi = rd+math.hypot(xu-x, y-yl)
    rd_eff = _effect("risk_difference", rd, [lo, hi], "Newcombe–Wilson", alpha)
    rr = x/y if c else None
    odds = a*d/(b*c) if b*c else None
    if sparse or 0 in (a, b, c, d):
        # Bonferroni simultaneous risk bounds remain valid at the boundary.
        l1, h1 = stats.binomtest(a, n).proportion_ci(1-alpha/2, method="exact")
        l2, h2 = stats.binomtest(c, m).proportion_ci(1-alpha/2, method="exact")
        rr_ci = [float(l1/h2), float(h1/l2) if l2 else None]
        l, h = stats.contingency.odds_ratio(t).confidence_interval(confidence_level=1-alpha)
        or_ci = [float(l), float(h) if math.isfinite(h) else None]
        rr_method, or_method = "Bonferroni Clopper–Pearson", "conditional exact"
    else:
        z = float(stats.norm.isf(alpha/2))
        def log_ci(value, var):
            margin = z*math.sqrt(var)
            return [value*math.exp(-margin), value*math.exp(margin)]
        rr_ci = log_ci(rr, 1/a-1/n+1/c-1/m)
        or_ci = log_ci(odds, 1/a+1/b+1/c+1/d)
        rr_method, or_method = "Katz log", "Woolf log"
    effects = dict(RD=rd_eff, RR=_effect("risk_ratio", rr, rr_ci, rr_method, alpha),
                   OR=_effect("odds_ratio", odds, or_ci, or_method, alpha))
    for key in ("RR", "OR"):
        e = effects[key]
        e.update(positive_infinity=e["estimate"] is None, unbounded_upper=e["ci"][1] is None)
    if benefit and rd:
        positive = (rd > 0) == (benefit == "higher")
        size = abs(a*m-c*n)
        value = (n*m+size-1)//size
        ci = sorted([1/abs(lo), 1/abs(hi)]) if lo*hi > 0 else None
        effects["NNT" if positive else "NNH"] = dict(estimate=value, ci=ci, benefit=benefit,
                                                     crosses_zero=ci is None)
    return effects


def _v_interval(t, v, alpha, rng, B):
    n = t.sum(axis=1)
    scale = int(n.sum()) * (min(t.shape)-1)
    values = []
    batch = max(1, min(B, 150000 // t.size))
    for i in range(0, B, batch):
        sample = np.stack([rng.multinomial(k, row/k, size=min(batch, B-i))
                           for row, k in zip(t, n)], axis=1)
        totals = sample.sum(axis=1)
        e = n[None,:,None] * totals[:,None,:] / n.sum()
        cells = np.divide((sample-e)**2, e, out=np.zeros_like(e), where=e>0)
        keep = (totals > 0).sum(axis=1) >= 2
        values.extend(np.sqrt(cells.sum(axis=(1,2))[keep]/scale))
    if len(values) < .95*B:
        return None, len(values)
    # The raw percentile interval would exclude 0 even with exactly equal row proportions.
    radius = float(np.quantile(np.abs(np.asarray(values)-v), 1-alpha))
    return ([max(0.,v-radius), min(1.,v+radius)] if radius > 1e-14 else None), len(values)


def _test(t, names, binary, alpha, rng, B, benefit):
    n = t.sum(axis=1)
    totals = t.sum(axis=0)
    N = int(n.sum())
    e = np.outer(n.astype(float),totals)/N
    chi = float(np.sum((t-e)**2/e))
    sparse = bool((e < 5-1e-12).any())
    residual = (t-e)/np.sqrt(e)
    adj = residual/np.sqrt(np.outer(1-n/N, 1-totals/N))
    diag = dict(expected=e.tolist(), min_expected=float(e.min()), n_expected_lt5=int((e < 5-1e-12).sum()),
                n_zero=int((t==0).sum()), pearson_chi2=chi, pearson_residuals=residual.tolist(),
                adjusted_residuals=adj.tolist())
    row = dict(groups=names, n=n.tolist(), df=None, diagnostics=diag)
    if not sparse:
        df = (len(n)-1)*(len(totals)-1)
        row.update(method="Pearson chi-square", statistic_name="X²", statistic=chi, df=df,
                   p=float(stats.chi2.sf(chi, df)), correction=False)
    elif t.shape == (2,2):
        odds, p = stats.fisher_exact(t, alternative="two-sided")
        row.update(method="Fisher exact", statistic_name="sample OR", p=float(p),
                   statistic=float(odds) if math.isfinite(odds) else None,
                   statistic_infinite=bool(math.isinf(odds)))
    else:
        # Conditional probability is proportional to 1/prod(O_ij!). Count ties in the tail.
        observed = float(special.gammaln(t+1).sum())
        hits = 0
        batch = max(1, min(B, 150000 // t.size))
        for i in range(0,B,batch):
            sim = stats.random_table.rvs(n, totals, size=min(batch,B-i), random_state=rng)
            scores = special.gammaln(sim+1).sum(axis=(1,2))
            hits += int((scores >= observed - 1e-12*max(1.0, observed)).sum())
        p = (hits+1)/(B+1)
        row.update(method="Fisher–Freeman–Halton Monte Carlo", statistic_name="log P(table)",
                   statistic=float(stats.random_table.logpmf(t, n, totals)), p=p, resamples=B, extreme=hits,
                   mc_se_approx=math.sqrt(p*(1-p)/B))
    if binary and len(n) == 2:
        row["effects"] = _binary(t, alpha, sparse, benefit)
        row["effect"] = row["effects"]["RD"]
    else:
        v = min(1., math.sqrt(chi/(N*(min(t.shape)-1))))
        ci, valid = _v_interval(t, v, alpha, rng, B)
        row["effect"] = _effect("cramers_v", v, ci, "stratified absolute-error bootstrap", alpha)
        row["effect"].update(resamples=B, valid_resamples=valid)
    return row


def analyze(groups, *, kind, levels, event, alpha, seed, resamples, pairwise, adjustment, benefit=None):
    """Pass independently sampled groups of categorical strings after the cohort audit."""
    notes = []
    inf = dict(status="not_estimable", kind=kind, diagnostics={}, rationale="", primary=None, pairwise=[],
               warnings=notes, groups=list(groups), event=event, alpha=alpha, seed=seed, resamples=resamples)
    try:
        binary = kind == "binary"
        if kind not in ("binary", "categorical") or not 0 < alpha < 1 or resamples < 1:
            raise ValueError("需指定二元或分类结局、有效的 alpha 和重抽样次数。")
        if not isinstance(pairwise, bool) or adjustment not in ("holm","bh"):
            raise ValueError("列联表的组对选项只接受布尔值，校正用 holm 或 bh。")
        if benefit not in ("higher","lower",None):
            raise ValueError("获益方向不明。")
        names = list(groups)
        observed = list(dict.fromkeys(v for seq in groups.values() for v in seq))
        cats = list(levels or observed)
        if len(set(cats)) != len(cats) or set(observed)-set(cats):
            raise ValueError("结局类别重复或出现未经字典定义的类别。")
        if binary:
            if event is None or event not in cats or len(cats) != 2:
                raise ValueError("二元结局需明确两个类别及事件值，不能据编码顺序推断事件。")
            cats = [event, next(v for v in cats if v != event)]
        counts = [Counter(seq) for seq in groups.values()]
        t = np.array([[c[v] for v in cats] for c in counts], dtype=int)
        if not names or not cats or np.any(t.sum(axis=1)==0):
            raise ValueError("有空组或无有效结局，无法推断。")
        n = t.sum(axis=1)
        inf.update(levels=cats, table=t.tolist(), n=n.tolist(), proportions=(t/n[:,None]).tolist())
        if binary:
            inf["risk_ci"] = [_wilson(int(row[0]), int(k), alpha) for row,k in zip(t,n)]
        active = t.sum(axis=0)>0
        if len(names)<2 or int(active.sum())<2 or n.sum()<=2:
            raise ValueError("至少需要两个非空独立组、两个有观测的结局类别及多于两条记录。")
        if not active.all():
            notes.append("零边际频数类别只作描述，检验中去除，实际列顺序见 active_levels。")
        rng = np.random.default_rng(seed)
        def compare(rows):
            sub = t[rows]
            used = sub.sum(axis=0)>0
            obj = _test(sub[:,used], [names[i] for i in rows], binary, alpha, rng, resamples, benefit)
            obj["active_levels"] = [v for v, use in zip(cats,used) if use]
            return obj
        main = inf["primary"] = compare(list(range(len(names))))
        diag = inf["diagnostics"] = main["diagnostics"]
        inf["rationale"] = ("所有期望频数均至少为 5，使用未经连续性校正的 Pearson 卡方检验。"
                            if not diag["n_expected_lt5"] else
                            "存在小于 5 的期望频数，固定行列边际做双侧 Fisher 精确检验。"
                            if main["method"]=="Fisher exact" else
                            "存在小于 5 的期望频数，固定行列边际用 Monte Carlo 估计精确检验的双侧概率。")
        partial = bool(min(n) < 2)
        if partial:
            notes.append("至少一组仅一条独立记录，效应与区间很不稳定。")
        if pairwise and len(names)>2:
            pairs = inf["pairwise"]
            for i,j in combinations(range(len(names)),2):
                if np.count_nonzero(t[i]+t[j]) < 2:
                    partial = True
                    notes.append(f"{names[i]} 和 {names[j]} 合并后仅一类，无法比较，校正保留其名额。")
                else:
                    pairs.append(compare([i,j]))
            size = math.comb(len(names),2)
            inf["family"] = dict(scope="all group pairs within endpoint", size=size, adjustment=adjustment)
            adj = adjust_p([r["p"] for r in pairs]+[1.]*(size-len(pairs)), adjustment)
            for r,p in zip(pairs,adj):
                r.update(p_adjusted=p, adjustment=adjustment)
        tests = [main]+inf["pairwise"]
        if any(r["effect"]["ci"] is None for r in tests):
            partial = True
            notes.append("至少一项 V 的组内重抽样区间退化或有效轮数不足 95%，未报告该区间。")
        if any(r["diagnostics"]["n_zero"] and "effects" in r for r in tests):
            notes.append("零格按原计数保留，未加伪计数。分母为零的比值或无穷上限用 null 配合标记说明。")
        if any("mc_se_approx" in r for r in tests):
            notes.append("Monte Carlo p 带有模拟误差，接近判定边界时需增加轮数。")
        if any("effects" in r for r in tests):
            notes.append("风险解释需可比的风险集和观测期。病例对照抽样通常仅解释 OR。区间方法与独立性检验可能不同。")
        if any(r["p"]==0 for r in tests):
            notes.append("尾概率低于数值精度，不能理解为恰好为零。")
        inf["status"] = "partial" if partial else "ok"
    except (ValueError,TypeError,ArithmeticError) as err:
        inf.update(primary=None, pairwise=[], rationale=str(err))
        notes.append(str(err))
    return inf


def render(inf):
    from report import fmt, pvalue
    main = inf.get("primary")
    if not main:
        return [fmt(inf.get("rationale"))]
    groups, cols, d = inf["groups"], inf["levels"], inf["diagnostics"]
    confidence = f"{100*(1-inf['alpha']):g}%"
    lines = ["", inf["rationale"], f"最小期望频数为 {fmt(d['min_expected'])}，低于 5 的有 {d['n_expected_lt5']} 格。",
             "", "|组别|n|结局|计数|组内比例|期望频数|调整残差|", "|---|---:|---|---:|---:|---:|---:|"]
    for i,g in enumerate(groups):
        for j,c in enumerate(cols):
            k = main["active_levels"].index(c) if c in main["active_levels"] else None
            expected = d["expected"][i][k] if k is not None else 0
            residual = d["adjusted_residuals"][i][k] if k is not None else None
            lines.append(f"|{fmt(g)}|{inf['n'][i]}|{fmt(c)}|{inf['table'][i][j]}|"
                         f"{inf['proportions'][i][j]:.2%}|{fmt(expected)}|{fmt(residual)}|")
    lines += ["", "正残差表示计数高于独立性假设的期望，逐格残差只作描述。",
              f"效应区间为逐项 {confidence} 区间。"]
    if "risk_ci" in inf:
        lines += [f"事件为 {fmt(inf['event'])}。各组事件比例 Wilson 区间如下。"]
        for g,ci in zip(groups,inf["risk_ci"]):
            lines.append(f"- {fmt(g)} {fmt(ci)}")
    if "family" in inf:
        fam = inf["family"]
        lines += ["", f"本指标共 {fam['size']} 个组对，按 {fam['adjustment'].upper()} 校正。"]
    lines += ["", "|组序|检验|统计量|df|p|组对校正 p|效应|估计|区间|区间方法|",
              "|---|---|---|---:|---:|---:|---|---:|---|---|"]
    for row in [main]+inf["pairwise"]:
        stat = "+∞" if row.get("statistic_infinite") else fmt(row["statistic"])
        who = " / ".join(fmt(g) for g in row["groups"])
        e = row["effect"]
        label = "RD" if "effects" in row else "Cramér’s V"
        lines.append(f"|{who}|{row['method']}|{row['statistic_name']} = {stat}|{fmt(row['df'])}|{pvalue(row['p'])}|"
                     f"{pvalue(row.get('p_adjusted'))}|{label}|{fmt(e['estimate'])}|{fmt(e['ci'])}|{e['ci_method']}|")
        other = row.get("effects",{})
        for key in ("RR","OR"):
            if key not in other:
                continue
            x = other[key]
            estimate = "+∞" if x["positive_infinity"] else fmt(x["estimate"])
            ci = f"[{fmt(x['ci'][0])}, +∞)" if x["unbounded_upper"] else fmt(x["ci"])
            lines.append(f"|{who}| | | | | |{key}|{estimate}|{ci}|{x['ci_method']}|")
        for key in ("NNT","NNH"):
            if key in other:
                x = other[key]
                ci = "RD 区间含零，无法给出单一有限区间" if x["crosses_zero"] else fmt(x["ci"])
                lines.append(f"|{who}| | | | | |{key}|{x['estimate']}|{ci}|RD 取倒数|")
    if "risk_ci" in inf:
        lines += ["", "RD 为第一组减第二组的事件比例差，乘 100 得百分点。RR 为风险之比，OR 为优势之比，均以第二组为参照。"]
    if main["effect"]["name"]=="cramers_v":
        lines += ["", "Cramér’s V 描述无方向的样本关联强度，取值 0 至 1。重抽样区间在小样本及边界处可能不稳定，不能反推独立性检验的显著性。"]
    return lines


def draw(inf, *, field, path, seed):
    """Render from the saved counts, proportions and interval endpoints."""
    from plots import _labels, mpl, Figure, TEAL, GRID, INK
    from matplotlib.ticker import PercentFormatter
    notes = []
    names, cols = inf["groups"], inf["levels"]
    r,c = len(names),len(cols)
    binary = "risk_ci" in inf
    if r>40 or c>20 or r*c>400:
        raise ValueError("类别过多，需按研究问题分面展示。")
    # The same text can identify both a group and a response.
    ids = {g:f"G{i+1}" for i,g in enumerate(names)}
    for i,v in enumerate(cols):
        ids.setdefault(v,f"C{i+1}")
    font, labels = _labels({"Measure":field,"Unit":"%",**{k:v for v,k in ids.items()}},notes)
    mapped = dict(zip(ids,labels[2:]))
    title, gs, cs = labels[0], [mapped[g] for g in names], [mapped[v] for v in cols]
    with mpl.rc_context({"font.family":font,"font.size":10,"text.usetex":False,"text.parse_math":False,
                         "axes.unicode_minus":False,"svg.hashsalt":str(seed),"svg.fonttype":"path"}):
        fig = Figure(figsize=(max(8.6, 2.7+c*1.3),max(3.4,2+r*.68)), constrained_layout=True)
        ax = fig.subplots()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.set_axisbelow(True)
        ticks = [f"{g}    n = {n}" for g,n in zip(gs,inf["n"])]
        pr = np.asarray(inf["proportions"])
        if binary:
            ticks = [f"{x}\n{row[0]} / {n}  ({p:.1%})" for x,row,n,p in zip(ticks,inf["table"],inf["n"],pr[:,0])]
            lo,hi = np.asarray(inf["risk_ci"]).T
            ax.errorbar(pr[:,0],range(r),xerr=np.maximum(0,[pr[:,0]-lo,hi-pr[:,0]]),fmt="o",
                        color=TEAL,capsize=4,lw=1.8)
            ax.grid(axis="x", color=GRID)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_xlim(-.02,1.02)
            ax.set_ylim(r-.5,-.5)
            ax.set_xlabel("Event proportion")
            caption = f"Event = {cs[0]}     |     Dots show proportions. Lines show {100*(1-inf['alpha']):g}% Wilson intervals."
        else:
            ax.imshow(pr,aspect="auto",cmap="Blues",vmin=0,vmax=1)
            for i in range(r):
                for j in range(c):
                    ax.text(j,i,f"{inf['table'][i][j]}\n{pr[i,j]:.1%}",ha="center",va="center",
                            color="white" if pr[i,j]>.55 else INK)
            ax.set_xticks(range(c),cs,rotation=25,ha="right")
            caption = "Counts and row percentages. Darker cells indicate larger proportions."
        ax.set_yticks(range(r),ticks)
        ax.set_title(title,loc="left",fontsize=15,pad=30,color=INK)
        ax.annotate(caption,xy=(0,1),xycoords="axes fraction",xytext=(0,8),textcoords="offset points",
                    color="#425c6e",fontsize=9)
        fig.savefig(path,dpi=180,bbox_inches="tight")
        fig.savefig(path.with_suffix(".svg"),bbox_inches="tight",metadata={"Date":None})
    return notes


def verify(inf, groups):
    """Rebuild counts and key effects from clean.csv without reusing the analysis routine."""
    def require(test):
        if not test:
            raise ValueError("分类结局的计数、统计量、效应、区间或校正值不一致")
    def same(x,y):
        return (x is y) if x is None or y is None else math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12)
    if not inf.get("primary"):
        return
    cols = inf["levels"]
    names = inf["groups"]
    require(set(groups)==set(names))
    t = np.array([[list(groups[g]).count(k) for k in cols] for g in names])
    require(t.tolist()==inf["table"] and [len(groups[g]) for g in names]==inf["n"]==t.sum(axis=1).tolist())
    require(np.allclose(t/t.sum(axis=1,keepdims=True),inf["proportions"],rtol=1e-10,atol=1e-12))
    if "risk_ci" in inf:
        require(inf["event"]==cols[0])
        ci = [stats.binomtest(row[0],sum(row)).proportion_ci(confidence_level=1-inf["alpha"],method="wilson") for row in t]
        require(np.allclose(ci,inf["risk_ci"],rtol=1e-10,atol=1e-12))
    for row in [inf["primary"]]+inf["pairwise"]:
        sub = t[[names.index(g) for g in row["groups"]]]
        sub = sub[:,sub.sum(axis=0)>0]
        chi, p, df, expected = stats.chi2_contingency(sub,correction=False)
        require(np.allclose(expected,row["diagnostics"]["expected"]))
        require(same(chi,row["diagnostics"]["pearson_chi2"]))
        if row["method"]=="Fisher exact":
            p = stats.fisher_exact(sub)[1]
        elif row["method"]=="Pearson chi-square":
            require(same(row["statistic"],chi) and row["df"]==df)
        else:
            p = (row["extreme"]+1)/(row["resamples"]+1)
        require(same(row["p"],p))
        if "effects" in row:
            (a,b),(c,d)=sub.tolist()
            x,y=a/(a+b),c/(c+d)
            expected = {"RD":x-y,"RR":x/y if c else None,"OR":a*d/(b*c) if b*c else None}
            require(all(same(row["effects"][k]["estimate"],v) for k,v in expected.items()))
            require(row["effect"]==row["effects"]["RD"])
        else:
            require(same(row["effect"]["estimate"],stats.contingency.association(sub,method="cramer")))
    if "family" in inf:
        fam, rows = inf["family"],inf["pairwise"]
        corrected = adjust_p([r["p"] for r in rows]+[1.]*(fam["size"]-len(rows)),fam["adjustment"])
        require(all(same(p,r["p_adjusted"]) for p,r in zip(corrected,rows)))
