"""Association from jointly eligible rows, never from independently compressed columns."""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


def _shape(x):
    if np.ptp(x) == 0:
        raise ValueError("存在常量列，无法估计相关或完整回归系数。")
    z = (x - x.mean()) / x.std(ddof=1)
    ans = dict(n=len(x), skew=float(stats.skew(z, bias=False)), W=None, p=None)
    if len(x) <= 5000:
        w, p = stats.shapiro(z)
        ans.update(W=float(w), p=float(p))
    return ans


def _flags(x):
    if len(x) < 4:
        return np.zeros(len(x), dtype=bool)
    q1, q3 = np.quantile(x, [.25, .75])
    h = 1.5 * (q3 - q1)
    return (x < q1-h) | (x > q3+h)


def _interval(samples, count, ans):
    valid = np.array(samples)
    valid = valid[np.isfinite(valid)]
    ans["interval_draws"] = dict(requested=count, valid=int(len(valid)))
    if len(valid) < .95 * count:
        ans["warnings"].append("超过 5% 重抽样出现常量、秩亏或不可估，未给出该重抽样区间。")
        return None
    a = ans["alpha"]/2
    lo, hi = np.quantile(valid, [a, 1-a])
    if hi-lo < 1e-14:
        ans["warnings"].append("重抽样区间退化，不能据此判断估计精度。")
        return None
    return [float(lo), float(hi)]


def _spearman_ci(x, y, ans, rng, count):
    # Resample whole records, then re-rank each bootstrap sample with midranks.
    n = len(x)
    batch = min(128, max(1, 160000//n))
    out = []
    for i in range(0, count, batch):
        ix = rng.integers(n, size=(min(count-i, batch), n))
        a, b = (np.asarray(stats.rankdata(v[ix], axis=1), dtype=float) for v in (x, y))
        a -= (n+1)/2
        b -= (n+1)/2
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        numer = (a*b).sum(axis=1)
        out.extend(np.clip(numer[denom>0]/denom[denom>0], -1, 1))
    return _interval(out, count, ans)


def _rho(x, y, ans, rng, count):
    n = len(x)
    a, b = [stats.rankdata(v) - (n+1)/2 for v in (x, y)]
    dot = float(a @ b)
    rho = float(np.clip(dot / (np.linalg.norm(a)*np.linalg.norm(b)), -1, 1))
    if n <= 8:
        p = float(sum(abs(a @ b[list(i)]) >= abs(dot) for i in itertools.permutations(range(n))) / math.factorial(n))
        how = "全排列，按绝对相关双侧计尾"
    elif n <= 500:
        hits = sum(abs(a @ rng.permutation(b)) >= abs(dot) for _ in range(count))
        p = float((hits+1)/(count+1))
        how = "Monte Carlo 随机置换，按绝对相关双侧计尾"
        se = math.sqrt(p*(1-p)/count)
        ans.update(permutations=count, mc_se_approx=se)
        if abs(p-ans["alpha"]) <= 2*se:
            ans["warnings"].append("置换 p 接近判定阈值，增加轮数后复核。")
    else:
        p = float(stats.spearmanr(x, y).pvalue)
        how = "大样本 t 近似"
    return rho, p, how


def _correlation(ans, x, y, method, rng, count):
    n, a = len(y), ans["alpha"]
    diag = ans["diagnostics"]
    diag["x_shape"], diag["y_shape"] = shapes = [_shape(v) for v in (x, y)]
    flagged = _flags(x) | _flags(y)
    bad = any(abs(z["skew"]) > 1 or (z["p"] is not None and z["p"] < .05) for z in shapes)
    if method == "auto":
        method = "spearman" if bad or flagged.any() or n < 4 else "pearson"
        ans["rationale"] = ("分布偏离、界外观测或 n<4 提示采用秩相关。" if method == "spearman" else
                            "边际分布未触发偏态或异常标记，暂按线性相关分析。")
        ans["warnings"].append("自动选择属探索性。边际分布无法证明二元正态或线性，须结合散点图核查。")
    else:
        ans["rationale"] = "沿用预设相关目标，不按显著性改换口径。"
    if method == "pearson":
        result = stats.pearsonr(x, y)
        r, p = float(result.statistic), float(result.pvalue)
        how = "独立二元正态下的双侧零相关检验"
        ci_method = "Fisher z"
        ci = None
        if n > 3 and abs(r) < 1 - 1e-14:
            z = np.arctanh(r)
            half = stats.norm.isf(a/2)/math.sqrt(n-3)
            ci = np.tanh([z-half, z+half]).tolist()
        else:
            ans["warnings"].append("n≤3 或相关达到边界，Fisher z 区间无法可靠计算。")
        if bad or flagged.any():
            ans["warnings"].append("边际形态或界外观测可能影响 Pearson 推断，核对线性和影响点。")
    else:
        r, p, how = _rho(x, y, ans, rng, count)
        ci = _spearman_ci(x, y, ans, rng, count)
        ci_method = "整行重抽、重排平均秩的百分位区间"
        ans["warnings"].append("Spearman 衡量单调次序。置换检验依赖独立性原假设下的可交换性。")
    sensitivity = dict(flagged_positions=(np.flatnonzero(flagged)+1).tolist(), n=int((~flagged).sum()), estimate=None)
    if flagged.any():
        u, v = x[~flagged], y[~flagged]
        if len(u) >= 3 and np.ptp(u) and np.ptp(v):
            fn = stats.pearsonr if method == "pearson" else stats.spearmanr
            sensitivity["estimate"] = float(fn(u, v).statistic)
        ans["warnings"].append("主结果保留界外值。暂去任一变量的界外观测仅检验敏感性。")
    name = "Pearson r" if method == "pearson" else "Spearman rho"
    ans.update(route=method, sensitivity=sensitivity,
               primary=dict(method=name, statistic=r, df=n-2 if method=="pearson" or n>500 else None,
                            p=p, p_method=how, mc_se_approx=ans.get("mc_se_approx"),
                            effect=dict(name=name, estimate=r, unit="dimensionless", ci=ci,
                                        confidence_level=1-a, ci_method=ci_method)))


def _r2_ci(x, y, ans, rng, count):
    n, k = x.shape
    draws = []
    for _ in range(count):
        ix = rng.integers(n, size=n)
        xx, yy = x[ix], y[ix]
        yy = yy - yy.mean()
        if np.ptp(yy) == 0:
            continue
        b, _, rank, _ = np.linalg.lstsq(xx, yy, rcond=None)
        if rank == k:
            err = yy - xx @ b
            draws.append(np.clip(1 - (err@err)/(yy@yy), 0, 1))
    return _interval(draws, count, ans)


def _ols(ans, x, y, rng, count):
    n, p = x.shape
    df = n-p-1
    if df < 1:
        raise ValueError("样本不足，带截距回归至少需要预测变量数加 2 条完整独立记录。")
    if not np.ptp(y) or (np.ptp(x, axis=0) == 0).any():
        raise ValueError("回归含常量列，不能识别模型或解释方差。")
    # Scale the non-intercept columns for QR, then transform coefficients and covariance back.
    center, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    z = np.column_stack([np.ones(n), (x-center)/sd])
    cond = float(np.linalg.cond(z))
    if np.linalg.matrix_rank(z) != p+1 or not np.isfinite(cond) or cond > 1e10:
        raise ValueError("设计矩阵秩亏或标准化条件数过高，检查线性依赖与重复预测变量。")
    q, upper = np.linalg.qr(z, mode="reduced")
    transform = np.diag(np.r_[1., 1./sd])
    transform[0, 1:] = -center/sd
    ri = np.linalg.solve(upper, np.eye(p+1))
    yc = y - y.mean()
    b = ri @ (q.T @ yc)
    err = yc-z@b
    sse, sst = float(err@err), float(yc@yc)
    beta = transform @ b
    beta[0] += y.mean()
    r2 = float(np.clip(1-sse/sst, 0, 1))
    u = ans["units"]
    dep = u[ans["field"]]
    terms = ans["predictors"]
    ans.update(route="ols", rationale="按指定变量拟合带截距普通最小二乘，系数以原单位表示。",
               r_squared=r2, adjusted_r_squared=1-(1-r2)*(n-1)/df, residual_df=df,
               coefficients=[dict(term=key, estimate=float(v), unit=dep if j==0 else f"{dep}/{u[key]}",
                                  se=None, t=None, p=None, ci=None,
                                  vif=None if j==0 else float((n-1) * (ri[j]@ri[j])))
                             for j,(key,v) in enumerate(zip(["(Intercept)",*terms], beta))])
    diag = ans["diagnostics"]
    diag.update(sse=sse, condition_number=cond)
    if any(z["vif"] > 5 for z in ans["coefficients"][1:]):
        ans["warnings"].append("检测到 VIF>5，预测变量相关可能放大系数不确定性。")
    if sse/sst < 1e-26:
        ans["warnings"].append("拟合近乎精确，残差方差无法稳定估计，仅报告描述性系数和 R²。")
        ans["status"] = "partial"
        return
    se = np.linalg.norm(transform @ ri, axis=1) * math.sqrt(sse/df)
    quantile = stats.t.isf(ans["alpha"]/2, df)
    for row, s, value in zip(ans["coefficients"], se, beta):
        t = float(value/s)
        row.update(se=float(s), t=t, p=float(2*stats.t.sf(abs(t), df)),
                   ci=[float(value-quantile*s), float(value+quantile*s)])
    f = max(0., (sst-sse)/p) / (sse/df)
    ci = _r2_ci(z, y, ans, rng, count)
    ans["primary"] = dict(method="OLS overall F", statistic=f, df=[p,df], p=float(stats.f.sf(f,p,df)),
                          effect=dict(name="R_squared", estimate=r2, ci=ci, unit="dimensionless",
                                      confidence_level=1-ans["alpha"], ci_method="整行重抽的百分位区间"))
    diag["residual_shape"] = _shape(err)
    h = (q*q).sum(axis=1)
    valid = h < 1-1e-12
    cook = np.zeros(n)
    cook[valid] = (err[valid]**2 / ((p+1)*sse/df)) * h[valid]/(1-h[valid])**2
    diag.update(max_leverage=float(h.max()), cooks_threshold=4/n,
                influential_positions=(np.flatnonzero((cook>4/n) & valid)+1).tolist(),
                unit_leverage_positions=(np.flatnonzero(~valid)+1).tolist())
    squared = err**2
    centered = squared-squared.mean()
    if (centered@centered) > 1e-24*(squared@squared):
        lm = float(n * np.linalg.norm(q.T @ centered)**2 / (centered@centered))
        diag["koenker_bp"] = dict(statistic=lm, df=p, p=float(stats.chi2.sf(lm,p)))
        if diag["koenker_bp"]["p"] < .05:
            ans["warnings"].append("残差异方差诊断提示需另核稳健标准误，经典 t 区间和 F 检验可能失准。")
    else:
        diag["koenker_bp"] = None
        ans["warnings"].append("残差平方近乎常量，无法计算异方差诊断。")
    if not valid.all() or diag["influential_positions"]:
        ans["warnings"].append("存在高影响或杠杆为 1 的记录。结合诊断图核对，保留原观测。")
    if diag["residual_shape"]["p"] is not None and diag["residual_shape"]["p"] < .05:
        ans["warnings"].append("残差形态偏离正态，尤其在小样本时需复核经典线性模型推断。")


def analyze(data, *, kind, field, units, method="auto", alpha=.05, seed=42, resamples=4000):
    """One aligned matrix, one predeclared question. No implicit row deletion."""
    xs = [k for k in data if k != field]
    ans = dict(kind=kind, field=field, predictors=xs, units=units, n=0, requested_method=method,
               alpha=alpha, seed=seed, resamples=resamples, status="not_estimable", diagnostics={},
               warnings=[], rationale="", primary=None, pairwise=[])
    try:
        if kind not in ("correlation","regression") or field not in data or not xs:
            raise ValueError("需声明相关或回归、结局与至少一个预测变量。")
        if not 0 < alpha < 1 or not isinstance(resamples,int) or resamples < 1000:
            raise ValueError("请核对 α 及重抽次数（至少 1000）。")
        for k in [field, *xs]:
            if not str(units.get(k) or "").strip():
                raise ValueError(f"缺少 {k} 单位。")
        if kind=="correlation" and (len(xs)!=1 or method not in ("auto","pearson","spearman")):
            raise ValueError("相关仅接受一个自变量，方法为 auto、pearson 或 spearman。")
        if kind=="regression" and method not in ("auto","ols"):
            raise ValueError("线性回归仅接受 auto 或 ols。")
        y = np.asarray(data[field], float)
        x = np.column_stack([np.asarray(data[k], float) for k in xs])
        n = ans["n"] = len(y)
        if n < 3 or y.ndim != 1 or x.shape != (n,len(xs)) or not (np.isfinite(y).all() and np.isfinite(x).all()):
            raise ValueError("至少需要三条有限、同一行键对齐的完整观测。")
        if n < 10:
            ans["warnings"].append("完整观测少于 10 条，诊断及近似区间不稳定。")
        rng = np.random.default_rng(seed)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if kind == "correlation":
                _correlation(ans, x[:,0], y, method, rng, resamples)
            else:
                _ols(ans, x, y, rng, resamples)
        if ans["primary"]:
            main = ans["primary"]
            eff = main["effect"]
            ans["status"] = "ok" if eff["ci"] is not None else "partial"
            if eff["ci"] and not eff["ci"][0] <= eff["estimate"] <= eff["ci"][1]:
                ans["warnings"].append("点估计在百分位区间之外，边界效应或偏倚明显，慎解区间。")
            if main["p"] == 0:
                ans["warnings"].append("p 达到浮点边界或完全相关，不能解作绝对确定。")
        json.dumps(ans, allow_nan=False)
    except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(kind=kind, field=field, predictors=xs, units=units, n=ans["n"],
                    status="not_estimable", primary=None, pairwise=[], rationale=str(exc),
                    warnings=ans["warnings"]+[str(exc)], diagnostics={})
    return ans


def render(inf):
    from report import fmt, pvalue

    if "route" not in inf:
        return [fmt(inf.get("rationale"))]

    def shape(row):
        return f"Shapiro W={fmt(row['W'])}，p={pvalue(row['p'])}，偏度={fmt(row['skew'])}"

    diag = inf["diagnostics"]
    alpha = inf["alpha"]
    main = inf["primary"]
    field = inf["field"]
    cols = [f"{fmt(k)}（{fmt(inf['units'][k])}）" for k in [field, *inf["predictors"]]]
    lines = ["", f"完整观测 n={inf['n']}。Y 为 {cols[0]}，X 为 {'、'.join(cols[1:])}。"
             f"{fmt(inf['rationale'])}", ""]
    if inf["n"] > 5000:
        lines.append("超过 5000 条观测，未给出 Shapiro 检验。")
    if inf["kind"]=="correlation":
        lines.append(f"两列分布诊断依次为 X 的 {shape(diag['x_shape'])}，Y 的 {shape(diag['y_shape'])}。")
        check = inf["sensitivity"]
        if check["flagged_positions"]:
            lines.append(f"箱线标记在完整观测中的位置为 {fmt(check['flagged_positions'])}，"
                         f"暂去这些记录后 n={check['n']}，同口径相关系数为 {fmt(check['estimate'])}。")
        else:
            lines.append("两列均无箱线界外标记。" if inf["n"] >= 4 else "样本少于 4 条，未作箱线筛查。")
        lines.append("相关系数无量纲，方向表示同向或反向变化。解释时核对散点形态及潜在混杂因素。")
    else:
        lines += [f"R²={fmt(inf['r_squared'])}，调整 R²={fmt(inf['adjusted_r_squared'])}。"
                  "斜率表示控制其余列后，自变量增加一个单位对应的条件均值变化。",
                  "", "|项|估计|单位|标准误|t|未校正 p|逐项 t 区间|VIF|",
                  "|---|---:|---|---:|---:|---:|---|---:|"]
        for row in inf["coefficients"]:
            cells = [fmt(row[k]) for k in ("term","estimate","unit","se","t")]
            cells.extend([pvalue(row["p"]),fmt(row["ci"]),fmt(row["vif"])])
            lines.append("|"+"|".join(cells)+"|")
        if main:
            bp = diag.get("koenker_bp") or {}
            lines += ["", f"残差 {shape(diag['residual_shape'])}。"
                      f"Koenker 异方差诊断 LM={fmt(bp.get('statistic'))}，df={fmt(bp.get('df'))}，"
                      f"p={pvalue(bp.get('p'))}。最大杠杆值={fmt(diag['max_leverage'])}。",
                      f"Cook 距离超过 4/n 的完整观测位置为 {fmt(diag['influential_positions'])}，"
                      f"另有杠杆近 1 的位置 {fmt(diag['unit_leverage_positions'])}。",
                      "R² 描述样本内拟合程度。模型整体 F 检验与各斜率的检验对象不同。"]
    if main:
        e = main["effect"]
        lines += ["", f"{fmt(main['method'])} 统计量={fmt(main['statistic'])}，"
                  f"df={fmt(main['df'])}，原始 p={pvalue(main['p'])}。"
                  f"{fmt(e['name'])}={fmt(e['estimate'])}，"
                  f"逐项 {100*(1-alpha):g}% 区间 {fmt(e['ci'])}（{fmt(e['ci_method'])}）。"]
        if "p_method" in main:
            lines.append(f"p 值采用{fmt(main['p_method'])}。")
        if inf.get("permutations"):
            lines.append(f"置换 {inf['permutations']} 轮，p 的模拟标准误约 {fmt(inf['mc_se_approx'])}。")
        if inf.get("interval_draws"):
            d = inf["interval_draws"]
            lines.append(f"区间重抽样共 {d['requested']} 轮，有效 {d['valid']} 轮。")
    return lines


def draw(inf, data, *, path, seed):
    from plots import INK, GRID, TEAL, ACCENT, _labels
    import matplotlib as mpl
    from matplotlib.figure import Figure

    if not inf["primary"]:
        raise ValueError("无可估计的模型或相关。")
    path = Path(path)
    notes = []
    field = inf["field"]
    cols = inf["predictors"]
    x = np.column_stack([data[k] for k in cols]).astype(float)
    y = np.asarray(data[field],float)
    n = len(y)
    names = {"Y":field, "Y unit":inf["units"][field]}
    if len(cols)==1:
        names.update({"X":cols[0], "X unit":inf["units"][cols[0]]})
    font, labels = _labels(names,notes)
    ylab = f"{labels[0]} [{labels[1]}]"
    if len(cols)==1:
        xlab = f"{labels[2]} [{labels[3]}]"
    sty = {"font.family":font,"font.size":10,"text.color":INK,"text.usetex":False,
           "text.parse_math":False,"axes.unicode_minus":False,"axes.labelcolor":INK,
           "xtick.color":INK,"ytick.color":INK,"svg.hashsalt":str(seed),"svg.fonttype":"path"}
    with mpl.rc_context(sty):
        fig = Figure(figsize=(10,4.6), constrained_layout=True)
        left, right = fig.subplots(1,2,gridspec_kw={"wspace":.15})

        def points(ax, a, b, xlabel, ylabel, title):
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.grid(color=GRID)
            ax.scatter(a,b,s=19 if n<200 else 9, color=TEAL, alpha=.7 if n<200 else .35, linewidths=0)
            ax.set_xlabel(xlabel,labelpad=8)
            ax.set_ylabel(ylabel,labelpad=8)
            ax.set_title(title,loc="left",fontsize=11,pad=10)

        def fit(ax, a, b, band):
            slope, intercept = np.polyfit(a-a.mean(), b, 1)
            grid = np.linspace(a.min(),a.max(),100)
            fitted = slope*(grid-a.mean()) + intercept
            ax.plot(grid, fitted, color=ACCENT, lw=1.4)
            if band:
                err = b - (slope*(a-a.mean())+intercept)
                margin = stats.t.isf(inf["alpha"]/2,n-2) * math.sqrt(err@err/(n-2))
                half = margin*np.sqrt(1/n+(grid-a.mean())**2/np.sum((a-a.mean())**2))
                ax.fill_between(grid,fitted-half,fitted+half,color=ACCENT,alpha=.12)

        if inf["kind"]=="correlation":
            e = inf["primary"]["effect"]
            heading = f"{e['name']} = {e['estimate']:.4g}    |    n = {n}"
            points(left,x[:,0],y,xlab,ylab,"Raw observations and descriptive linear fit")
            fit(left,x[:,0],y,False)
            rx, ry = [stats.rankdata(v) for v in (x[:,0],y)]
            points(right,rx,ry,"X midrank","Y midrank","Midranks and descriptive linear fit")
            fit(right,rx,ry,False)
        else:
            b = np.array([row["estimate"] for row in inf["coefficients"]])
            fitted = b[0] + x@b[1:]
            heading = f"OLS    |    n = {n}    |    R-squared = {inf['r_squared']:.4g}"
            fitted_label = f"Fitted {ylab}"
            if len(cols)==1:
                level = 100*(1-inf["alpha"])
                points(left,x[:,0],y,xlab,ylab,f"OLS fit and {level:g}% pointwise mean CI")
                fit(left,x[:,0],y,True)
            else:
                points(left,fitted,y,fitted_label,ylab,"Observed vs fitted with identity line")
                ends = [min(fitted.min(),y.min()),max(fitted.max(),y.max())]
                left.plot(ends,ends,color=ACCENT,lw=1.25,ls="--")
            points(right,fitted,y-fitted,fitted_label,f"Residual [{labels[1]}]","Residuals vs fitted")
            right.axhline(0,ls="--",lw=1.25,color=ACCENT)
        fig.suptitle(heading,fontsize=15)
        fig.savefig(path,dpi=180,bbox_inches="tight")
        fig.savefig(path.with_suffix(".svg"),bbox_inches="tight",metadata={"Date":None})
    return notes


def verify(inf, data):
    """Independent point estimates, directions and denominators. Classical OLS CIs use SVD."""
    main = inf.get("primary")
    if not main and inf.get("status")=="not_estimable":
        return
    y = np.asarray(data[inf["field"]],float)
    x = np.column_stack([data[k] for k in inf["predictors"]]).astype(float)
    n,k = x.shape
    if n!=inf["n"] or len(y)!=n:
        raise ValueError("模型记录数不一致")

    def same(actual, expected, name):
        if not np.allclose(actual, expected, atol=1e-9, rtol=1e-7):
            raise ValueError(f"独立复算不一致 {name}")

    if inf["kind"]=="correlation":
        if not main:
            raise ValueError("缺少相关检验")
        a, b = x[:,0], y
        if inf["route"]=="spearman":
            a,b=stats.rankdata(a),stats.rankdata(b)
        r = float(np.corrcoef(a,b)[0,1])
        same(main["statistic"], r, "相关系数")
        same(main["effect"]["estimate"],r,"相关效应")
        if inf["route"]=="pearson":
            result = stats.pearsonr(a,b)
            same(main["p"], result.pvalue,"Pearson p")
            if main["effect"]["ci"]:
                same(main["effect"]["ci"],result.confidence_interval(1-inf["alpha"]),"Pearson CI")
        return
    # Solve a centered model independently, retaining the original covariate order.
    mx = x.mean(axis=0)
    cx = x-mx
    cy = y-y.mean()
    sd = cx.std(axis=0,ddof=1)
    slopes = np.linalg.lstsq(cx/sd,cy,rcond=None)[0]/sd
    beta = np.r_[y.mean()-mx@slopes,slopes]
    rows = inf["coefficients"]
    if [r["term"] for r in rows] != ["(Intercept)",*inf["predictors"]]:
        raise ValueError("回归项次序不一致")
    same([r["estimate"] for r in rows],beta,"OLS 系数")
    err = cy-cx@slopes
    sse = err@err
    r2 = 1-sse/(cy@cy)
    same(inf["r_squared"],r2,"R²")
    if main:
        df = n-k-1
        same(main["effect"]["estimate"],r2,"总体效应")
        same(main["df"],[k,df],"F 自由度")
        f = np.sum((cx@slopes)**2)/k/(sse/df)
        same(main["statistic"],f,"F")
        same(main["p"],stats.f.sf(f,k,df),"F p")
        inverse = np.linalg.pinv(cx/sd)/sd[:,None]
        se = np.linalg.norm(np.vstack([1/n-mx@inverse,inverse]),axis=1)*math.sqrt(sse/df)
        half = stats.t.isf(inf["alpha"]/2,df)*se
        same([r["ci"] for r in rows],np.column_stack([beta-half,beta+half]),"OLS 系数区间")
