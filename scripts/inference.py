"""Continuous outcomes. Input order determines all signed contrasts."""
import itertools
import json
import math
import warnings
from decimal import Decimal

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from corrections import adjust_p


def _diagnostics(samples, names, paired, notes):
    targets = [samples[0] - samples[1]] if paired else samples
    checks = []
    for label, x in zip(["paired_difference"] if paired else names, targets):
        n = len(x)
        constant = np.ptp(x) == 0
        if paired:
            scale = max(np.max(np.abs(y)) for y in samples)
            constant |= np.ptp(x) <= 8 * np.finfo(float).eps * scale
        item = dict(group=label, n=n, constant=bool(constant), shapiro_W=None,
                    shapiro_p=None, skewness=None, max_abs_z=None,
                    anderson_A2=None, anderson_critical_5pct=None)
        if constant:
            notes.append(f"{label} 变异为零或接近浮点精度，不能可靠估计均值检验的误差。")
        else:
            z = x - x[0]
            z = (z - z.mean()) / z.std(ddof=1)
            item["max_abs_z"] = float(np.abs(z).max())
            if n >= 3:
                item["skewness"] = float(stats.skew(z, bias=False))
            if 3 <= n <= 5000:
                w, p = stats.shapiro(z)
                item.update(shapiro_W=float(w), shapiro_p=float(p))
            else:
                notes.append(f"{label} 的 n={n} 不在 Shapiro–Wilk 的 3 到 5000 范围内。")
            if n >= 8:
                # Stephens normality correction. Use log tails, including extreme values.
                z_sorted = np.sort(z)
                tails = stats.norm.logcdf(z_sorted) + stats.norm.logsf(z_sorted[::-1])
                item.update(anderson_A2=float(-n - np.dot((2*np.arange(n)+1)/n, tails)),
                            anderson_critical_5pct=round(.752/(1 + .75/n + 2.25/n**2), 3))
                if item["anderson_A2"] > item["anderson_critical_5pct"]:
                    notes.append(f"{label} 的 Anderson–Darling 统计量高于 5% 参考界，需核对尾部和离群点。")
        checks.append(item)
    lev = dict(statistic=None, df=None, p=None)
    if paired:
        lev["reason"] = "配对设计只考察差值，组间方差齐性不适用。"
    else:
        dev = [np.abs(x - np.median(x)) for x in samples]
        if any(np.ptp(d) > 0 for d in dev):
            w, p = stats.levene(*samples, center="median")
            lev.update(statistic=float(w), df=[len(samples) - 1, sum(map(len, samples)) - len(samples)], p=float(p))
        else:
            lev["reason"] = "组内绝对离差没有变异，无法评估方差齐性。"
            notes.append(lev["reason"])
    return dict(shapiro=checks, levene_median=lev)


def _effect(name, estimate, ci, ci_method, alpha):
    return dict(name=name, estimate=float(estimate),
                unit={"mean_difference":"data", "mean_rank_difference":"rank"}.get(name, "dimensionless"),
                ci=None if ci is None else list(map(float, ci)),
                ci_method=ci_method, confidence_level=1 - alpha, ci_scope="marginal")


def _standardized(md, sd, se, df, alpha, paired, equal, variance_sd2):
    """Supplement the raw contrast, without treating Welch t as pooled-variance t."""
    d = md / sd
    ci = None
    if paired or equal:
        method = "noncentral t inversion"
        # Reflect to the positive half-line. Avoid evaluating the CDF on the
        # numerically unstable far tail with signs opposite to the statistic.
        t = abs(md / se)
        z = stats.norm.isf(alpha/2)
        width = (z + 2) * (1 + t/math.sqrt(df))
        try:
            ci = [brentq(lambda delta: stats.nct.cdf(t, df, delta) - q, max(t-width, -z-1), t+width)*se/sd
                  for q in (1-alpha/2, alpha/2)]
            if md < 0:
                ci = [-ci[1], -ci[0]]
        except (ValueError, RuntimeError, ArithmeticError):
            # Preserve the raw contrast when the optional inversion is ill-conditioned.
            method += " (numerical failure)"
    else:
        method = "normal-theory delta, unequal variances"
        var = (se/sd)**2 + d*d*variance_sd2/(4*sd**4)
        h = stats.norm.isf(alpha/2) * math.sqrt(var)
        ci = [d-h, d+h]
    out = _effect("cohens_dz" if paired else "cohens_d", d, ci, method, alpha)
    out.update(denominator=float(sd), scale="difference SD" if paired else "pooled within-group SD")
    return out


def _mean_pair(x, y, paired, equal, alpha):
    n, m = len(x), len(y)
    if paired:
        d = x - y
        md, se, df = d.mean(), d.std(ddof=1) / math.sqrt(n), n - 1
        method = "Paired t"
        sd, variance_sd2 = d.std(ddof=1), None
    else:
        x, y = x - x[0], y - x[0]
        md = x.mean() - y.mean()
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        sd = math.sqrt(((n-1)*vx + (m-1)*vy)/(n+m-2))
        variance_sd2 = 2*((n-1)*vx**2 + (m-1)*vy**2)/(n+m-2)**2
        if equal:
            df = n + m - 2
            se = math.sqrt(((n - 1) * vx + (m - 1) * vy) / df * (1/n + 1/m))
            method = "Student t"
        else:
            a, b = vx / n, vy / m
            se = math.sqrt(a + b)
            df = float((a+b)**2 / (a*a/(n-1) + b*b/(m-1)))
            method = "Welch t"
    t = float(md / se)
    half = stats.t.isf(alpha / 2, df) * se
    return dict(method=method, statistic_name="t", statistic=t, df=df,
                p=float(2 * stats.t.sf(abs(t), df)), standard_error=float(se),
                standardized_effect=_standardized(md, sd, se, df, alpha, paired, equal, variance_sd2),
                effect=_effect("mean_difference", md, [md - half, md + half], method, alpha))


def _sign(x, y, alpha):
    d = x - y
    pos, n = int(np.sum(d > 0)), int(np.count_nonzero(d))
    if n == 0:
        raise ValueError("全部配对差为零，没有非零差可供符号检验。")
    result = stats.binomtest(pos, n)
    lo, hi = result.proportion_ci(1 - alpha, method="exact")
    return dict(method="Paired exact sign", statistic_name="positive", statistic=pos,
                df=None, p=float(result.pvalue), nonzero=n, zero=len(x) - n,
                effect=_effect("paired_sign_balance", 2 * pos/n - 1, [2 * lo - 1, 2 * hi - 1],
                               "2 × Clopper–Pearson − 1", alpha))


def _signed_rank(x, y, alpha, rng, B, notes):
    # Preserve ties of values supplied at decimal measurement precision.
    diff = np.array([float(Decimal(str(a))-Decimal(str(b))) for a,b in zip(x,y)])
    d = diff[diff != 0]
    m = len(d)
    if m == 0:
        raise ValueError("所有差值为零，无法估计配对符号秩效应。")
    ranks = stats.rankdata(np.abs(d))
    total = float(ranks.sum())
    wp = float(ranks[d > 0].sum())
    w = min(wp, total-wp)
    if m <= 50:
        # Exact conditional sign flips. Doubling midranks makes all indices integral.
        distribution = np.array([1.0])
        for step in (2*ranks).astype(int):
            distribution = .5 * (np.pad(distribution, (0, step)) + np.pad(distribution, (step, 0)))
        p = min(1., 2*float(distribution[:int(2*w)+1].sum()))
        p_method = "exact conditional sign flips"
    else:
        z = (wp-total/2) / math.sqrt(float(ranks @ ranks)/4)
        p = float(2*stats.norm.sf(abs(z)))
        p_method = "normal, midrank variance, no continuity correction"
    # Resampling nonzero pairs targets the conditional distribution used above.
    boot = []
    batch = max(1, min(256, 200000//m))
    for i in range(0, B, batch):
        draw = rng.choice(d, (min(batch, B-i), m))
        r = stats.rankdata(np.abs(draw), axis=-1)
        boot.extend((np.sign(draw)*r).sum(axis=1)/total)
    ci = np.quantile(boot, [alpha/2, 1-alpha/2])
    ci_method = "percentile bootstrap of nonzero pairs"
    if ci[0] == ci[1]:
        # P(D1+D2>0) >= P(D>0)^2, and conversely for negative sums.
        lo, hi = stats.binomtest(int((d > 0).sum()), m).proportion_ci(1-alpha)
        ci = [2*lo**2 - 1, 1 - 2*(1-hi)**2]
        ci_method = "conservative Clopper–Pearson sign bounds"
        notes.append("符号秩重抽样区间退化，改用正差概率给出的保守界。")
    notes.append("Wilcoxon 需独立的配对差及零假设下的对称性。零差排除，绝对值并列取平均秩。"
                 "效应按非零差的秩计算，区间不反演检验。")
    return dict(method="Wilcoxon signed-rank", statistic_name="min(W+,W-)", statistic=w, df=None,
                p=p, p_method=p_method, W_plus=wp, W_minus=total-wp, nonzero=m, zero=len(x)-m,
                ties=m-len(np.unique(np.abs(d))),
                effect=_effect("matched_rank_biserial", 2*wp/total-1, ci, ci_method, alpha))


def _rank_permutation(xs, rng, B):
    # Under exchangeability pooled midranks are fixed. For k=2 the between
    # sum of squares orders permutations exactly as |U - n1*n2/2|.
    sizes = np.array(list(map(len, xs)))
    r = stats.rankdata(np.concatenate(xs))
    parts = np.split(r - (len(r) + 1)/2, sizes.cumsum()[:-1])

    def between(*groups, axis):
        return sum(g.sum(axis=axis)**2 / n for g, n in zip(groups, sizes))

    test = stats.permutation_test(parts, between, alternative="greater",
                                  n_resamples=B, batch=max(1, min(128, 200000 // len(r))),
                                  vectorized=True, random_state=rng)
    possible, total = 1, 0
    for n in sizes.tolist():
        total += n
        possible *= math.comb(total, n)
        if possible > B:
            break
    meta = dict(p=float(test.pvalue), permutations=len(test.null_distribution),
                p_method="exact permutation" if possible <= B else "Monte Carlo permutation")
    if possible > B:
        meta["mc_se_approx"] = math.sqrt(meta["p"] * (1 - meta["p"]) / B)
    return meta


def _rank_pair(x, y, alpha, rng, B):
    n, m = len(x), len(y)
    ties = n + m - len(np.unique(np.concatenate((x, y))))
    # Count wins and losses separately, without allocating an n by m matrix.
    sy = np.sort(y)
    wins = np.searchsorted(sy, x, side="left")
    losses = m - np.searchsorted(sy, x, side="right")
    delta = float(np.mean(wins - losses) / m)
    u = float((np.sum(wins - losses) + n * m) / 2)
    if not ties and min(n, m) <= 8 and n + m <= 200:
        p = stats.mannwhitneyu(x, y, method="exact").pvalue
        meta = dict(p=float(p), p_method="exact U")
    elif min(n, m) < 10 or ties == n + m - 1:
        meta = (_rank_permutation([x, y], rng, B) if ties != n + m - 1
                else dict(p=1.0, p_method="all tied, degenerate permutation"))
    else:
        p = stats.mannwhitneyu(x, y, method="asymptotic", use_continuity=True).pvalue
        meta = dict(p=float(p), p_method="normal, tie and continuity corrected")
    # Replacing one observation changes delta by at most 2/n or 2/m.
    radius = math.sqrt(2 * (1/n + 1/m) * math.log(2/alpha))
    ci = max(-1, delta - radius), min(1, delta + radius)
    return dict(method="Mann–Whitney U", statistic_name="U", statistic=u, df=None,
                pooled_repeats=ties, **meta,
                effect=_effect("cliffs_delta", delta, ci, "McDiarmid conservative bound", alpha))


def _eta(values, cuts, rank):
    if rank:
        values = stats.rankdata(values, axis=-1)
    z = values - values.mean(axis=-1, keepdims=True)
    total = np.sum(z*z, axis=-1)
    between = sum(g.sum(axis=-1)**2 / g.shape[-1] for g in np.split(z, cuts, axis=-1))
    return np.clip(np.divide(between, total, out=np.full_like(total, np.nan), where=total > 0), 0, 1)


def _omnibus(xs, route, alpha, rng, B, notes):
    k, n = len(xs), np.array(list(map(len, xs)))
    N = int(n.sum())
    rank = route == "rank"
    if rank:
        h, p = stats.kruskal(*xs)
        meta = (_rank_permutation(xs, rng, B) if min(n) < 5
                else dict(p=float(p), p_method="chi-square, tie corrected"))
        result = dict(method="Kruskal–Wallis", statistic_name="H", statistic=float(h),
                      df=None if "permutations" in meta else k - 1, **meta)
    else:
        xs = [x - xs[0][0] for x in xs]
        if route == "equal_var":
            f, p = stats.f_oneway(*xs)
            df2 = N - k
            method = "One-way ANOVA"
        else:
            means = np.array([x.mean() for x in xs])
            w = n / [x.var(ddof=1) for x in xs]
            term = np.sum((1 - w/w.sum())**2 / (n - 1)) / (k*k - 1)
            df2 = float(1 / (3 * term))
            numerator = np.sum(w * (means - np.average(means, weights=w))**2) / (k - 1)
            f = numerator / (1 + 2 * (k - 2) * term)
            p = stats.f.sf(f, k - 1, df2)
            method = "Welch ANOVA"
        result = dict(method=method, statistic_name="F", statistic=float(f),
                      df=[k - 1, df2], p=float(p))
    cuts = n.cumsum()[:-1]
    est = float(_eta(np.concatenate(xs), cuts, rank))
    boot = []
    batch = max(1, min(256, 200000 // N))
    for i in range(0, B, batch):
        draw = [rng.choice(x, (min(batch, B - i), len(x))) for x in xs]
        boot.append(_eta(np.concatenate(draw, axis=1), cuts, rank))
    good = np.concatenate(boot)
    good = good[np.isfinite(good)]
    interval = np.quantile(good, [alpha/2, 1 - alpha/2]) if len(good) >= .95 * B else None
    if interval is None or np.ptp(interval) <= 1e-14:
        notes.append("分层重抽样出现过多零总方差或区间退化，无法可靠估计整体效应区间。")
        interval = None
    elif not interval[0] <= est <= interval[1]:
        notes.append("点估计落在百分位区间外，可能存在偏倚或边界效应，区间仅作探索。")
    name = "rank_eta_squared" if rank else "eta_squared"
    result["effect"] = _effect(name, est, interval, "stratified percentile bootstrap", alpha)
    result["effect"].update(resamples=B, valid_resamples=len(good))
    notes.append("整体 η² 为样本组间平方和占比，区间未反演总体检验。")
    return result


def _dunn(xs, names, alpha, rng, B, notes):
    sizes = list(map(len, xs))
    cuts = np.cumsum(sizes)[:-1]
    ranks = stats.rankdata(np.concatenate(xs))
    means = [v.mean() for v in np.split(ranks, cuts)]
    rank_var = ranks.var(ddof=1)
    # Every contrast uses the same full pooled ranks, not pair-specific ranks.
    boot = []
    batch = max(1, min(256, 200000//len(ranks)))
    for i in range(0, B, batch):
        draw = [rng.choice(x, (min(batch, B-i), len(x))) for x in xs]
        rr = stats.rankdata(np.concatenate(draw, axis=1), axis=1)
        boot.append(np.stack([part.mean(axis=1) for part in np.split(rr, cuts, axis=1)], axis=1))
    boot = np.concatenate(boot)
    pairs = []
    for i, j in itertools.combinations(range(len(xs)), 2):
        diff = means[i] - means[j]
        z = diff / math.sqrt(rank_var * (1/sizes[i]+1/sizes[j]))
        ci = np.quantile(boot[:,i]-boot[:,j], [alpha/2, 1-alpha/2])
        if ci[0] == ci[1]:
            ci = None
            notes.append(f"Dunn 组对 {names[i]} 与 {names[j]} 的平均秩差重抽样区间退化，无法可靠估计。")
        pairs.append(dict(method="Dunn", statistic_name="z", statistic=float(z), df=None,
                          p=float(2*stats.norm.sf(abs(z))), groups=[names[i], names[j]],
                          n=[sizes[i], sizes[j]], effect=_effect("mean_rank_difference", diff, ci,
                          "stratified percentile bootstrap of pooled ranks", alpha)))
    notes.append("Dunn 比较使用全样本平均秩并校正并列。小组的正态近似可能不可靠。")
    return pairs


def _sensitivity(xs, route, paired, diag, alpha, seed, B):
    alternatives = ["mean", "rank"] if paired else ["mean", "equal_var", "rank"]
    caveats = dict(mean="均值目标，对偏态小样本敏感。",
                   equal_var="共同方差假设下的均值检验，异方差时解读受限。",
                   rank="非零配对差方向。" if paired else "分布次序目标，要求零假设下组别可交换。")
    rows = []
    for k, alt in enumerate(alternatives):
        if alt == route:
            continue
        notes = []
        row = dict(route=alt, caveat=caveats[alt], warnings=notes)
        try:
            # Fresh generators preserve the primary stream. The two mean-based
            # models estimate the same eta², so use identical bootstrap draws.
            rng = np.random.default_rng(seed if alt != "rank" else [seed, k+1])
            _route(alt, diag, paired, notes)
            if len(xs) > 2:
                other = _omnibus(xs, alt, alpha, rng, B, notes)
            elif alt == "rank":
                other = _sign(*xs, alpha) if paired else _rank_pair(*xs, alpha, rng, B)
            else:
                other = _mean_pair(*xs, paired, alt == "equal_var", alpha)
            json.dumps(other, allow_nan=False)
            row.update(other)
        except (ArithmeticError, ValueError, TypeError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    return rows


def _route(method, diag, paired, notes):
    checks = diag["shapiro"]
    tiny = any(c["n"] < 3 for c in checks)
    constant = any(c["constant"] for c in checks)
    shape = any((c["max_abs_z"] or 0) > 4 or
                (abs(c["skewness"] or 0) > 1 and
                 (c["n"] < 30 or (c["shapiro_p"] is not None and c["shapiro_p"] < .05)))
                for c in checks)
    if method == "auto":
        notes.append("自动选法依赖本样本，推断为探索性。若目标是均值差，须直接指定 mean。")
        if tiny or constant or shape:
            triggers = [label for flag, label in ((tiny,"n<3"), (constant,"零或近零变异"),
                                                   (shape,"偏态或极端标准分")) if flag]
            target = "精确符号检验，仅估计非零差方向" if paired else "秩检验，考察分布次序"
            return "rank", "诊断提示" + "、".join(triggers) + f"，探索性改用{target}。"
        return "mean", "未触发极小样本、常量或偏态长尾规则。" + (
            "按配对差值检验均值。" if paired else "用 Welch 比较均值，无需假定方差相等。")
    if method == "wilcoxon":
        if shape:
            notes.append("差值偏态或有极端值，对称性存疑。先核查差值图并对照符号检验。")
        return method, "指定配对符号秩检验，需按测量精度核查差值并列与对称性。"
    if method != "rank":
        if constant:
            raise ValueError("均值路线遇到零或近零变异，需核对精度或研究设计。")
        if tiny or shape:
            notes.append("极小样本或形态异常使均值检验的近似存疑，需结合分布图和设计依据。")
    if method == "equal_var":
        p = diag["levene_median"]["p"]
        if p is None or p < .05:
            notes.append("方差齐性存疑或无法判断，应复核等方差前提，并做 Welch 敏感性分析。")
        return method, "指定等方差均值比较，需有独立于检验结果的共同方差依据。"
    return method, "按事先指定的目标计算，不因诊断结果改换目标。"


def analyze(groups, *, method="auto", paired=False, alpha=0.05, seed=42, resamples=4000,
            pairwise=False, adjustment="holm", sensitivity=True):
    """Return a JSON-safe analysis. Paired rows must already be aligned."""
    notes = []
    result = dict(status="not_estimable", diagnostics={}, rationale="", primary=None,
                  pairwise=[], sensitivity=[], warnings=notes)
    try:
        if method not in ("auto", "mean", "equal_var", "rank", "wilcoxon"):
            raise ValueError("method 只接受 auto、mean、equal_var、rank、wilcoxon。")
        if method == "wilcoxon" and not paired:
            raise ValueError("Wilcoxon 符号秩检验需两条件配对设计。")
        if not isinstance(pairwise, bool) and pairwise != "dunn":
            raise ValueError("pairwise 应为布尔值或 dunn。")
        if pairwise == "dunn" and (len(groups) < 3 or method != "rank" or paired):
            raise ValueError("Dunn 需独立多组且指定 method=rank。")
        if adjustment not in ("holm", "bh") or not isinstance(sensitivity, bool):
            raise ValueError("adjustment 应为 holm 或 bh，sensitivity 应为布尔值。")
        if not 0 < alpha < 1 or not isinstance(resamples, int) or resamples < 1:
            raise ValueError("alpha 须在 (0,1) 内，resamples 须为正整数。")
        if len(groups) < 2 or paired and (len(groups) != 2 or method == "equal_var"):
            raise ValueError("至少需要两组，配对仅接受两组且不适用 equal_var。")
        names = list(groups)
        xs = [np.asarray(groups[k], dtype=float) for k in names]
        if any(x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() for x in xs):
            raise ValueError("每组需至少两条已清洗的有限数值，不能静默丢弃缺失行。")
        if paired and len(xs[0]) != len(xs[1]):
            raise ValueError("两组配对数不等，请按配对键对齐。")
        rng = np.random.default_rng(seed)
        result.update(requested_method=method, paired=paired, alpha=alpha, seed=seed, resamples=resamples)
        if min(map(len, xs)) < 10:
            notes.append("至少一组 n<10，分布诊断能力有限，近似推断和重抽样区间可能不稳定。")
        with warnings.catch_warnings(record=True) as caught, np.errstate(over="raise", invalid="raise", divide="raise"):
            warnings.simplefilter("always")
            diag = result["diagnostics"] = _diagnostics(xs, names, paired, notes)
            route, rationale = _route(method, diag, paired, notes)
            result.update(route=route, rationale=rationale)
            if route == "rank":
                notes.append("符号检验仅反映非零配对差的方向。" if paired else
                             "秩检验要求原假设下可交换，分布形态不同时不能解释为中位数差。δ 的保守区间可能覆盖零，即使检验显著。")
                if not paired and np.ptp(np.concatenate(xs)) == 0:
                    raise ValueError("所有观测值相同，无法比较分布。")

            def compare(i, j):
                if route == "wilcoxon":
                    row = _signed_rank(xs[i], xs[j], alpha, rng, resamples, notes)
                elif route != "rank":
                    row = _mean_pair(xs[i], xs[j], paired, route == "equal_var", alpha)
                elif paired:
                    row = _sign(xs[i], xs[j], alpha)
                else:
                    row = _rank_pair(xs[i], xs[j], alpha, rng, resamples)
                row.update(groups=[names[i], names[j]], n=[len(xs[i]), len(xs[j])])
                return row

            if len(xs) == 2:
                primary, pairs = compare(0, 1), []
            else:
                primary = _omnibus(xs, route, alpha, rng, resamples, notes)
                primary.update(groups=names, n=list(map(len, xs)))
                pairs = []
                if pairwise == "dunn":
                    pairs = _dunn(xs, names, alpha, rng, resamples, notes)
                elif pairwise:
                    pairs = [compare(i, j) for i, j in itertools.combinations(range(len(xs)), 2)]
                if pairs:
                    adj = "Holm" if adjustment == "holm" else "BH"
                    result["pairwise_family"] = dict(size=len(pairs), adjustment=adj,
                                                       scope="all group pairs within this outcome")
                    for row, p in zip(pairs, adjust_p([r["p"] for r in pairs], adjustment)):
                        row.update(p_adjusted=p, adjustment=adj)
                    notes.append(f"本指标的 {len(pairs)} 个组对按 {adj} 校正，区间仍为单项区间。")
                    if adjustment == "bh":
                        notes.append("BH 控制预期错误发现率，需检查独立或正依赖条件。")
            if sensitivity:
                result["sensitivity"] = _sensitivity(xs, route, paired, diag, alpha, seed, resamples)
                notes.append("稳健性对照沿用同一分析样本，仅作敏感性检查。不同目标的 p 值不可择优。")
            if route == "mean" and not paired and (len(xs) == 2 or pairs):
                notes.append("标准化均值差用组内合并 SD。异方差时该尺度随样本构成改变，正态近似区间在小样本下需谨慎。")
            if any(r["p"] == 0 for r in [primary] + pairs):
                notes.append("检验概率发生数值下溢，报告时用上界，不能解读为概率恰为零。")
            notes.extend(dict.fromkeys(str(w.message) for w in caught))
            if resamples < 1000 and (len(xs) > 2 or route == "wilcoxon" or "mc_se_approx" in primary):
                notes.append("重抽样次数少于 1000，尾部概率和区间端点精度有限。")
            json.dumps([diag, primary, pairs], allow_nan=False)
            partial = any(row["effect"]["ci"] is None for row in [primary, *pairs])
            if any("standardized_effect" in r and r["standardized_effect"]["ci"] is None for r in [primary, *pairs]):
                notes.append("标准化效应区间反演失败，请核查量纲与变异。")
                partial = True
            if min(map(len, xs)) < 3 or any(c["constant"] for c in diag["shapiro"]):
                notes.append("样本量不足以诊断分布或观测近乎常量，现有推断仅供探索。")
                partial = True
            if primary.get("nonzero", 3) < 3:
                notes.append("去掉零差后不足三对，方向与秩推断证据有限。")
                partial = True
            result.update(status="partial" if partial else "ok", primary=primary, pairwise=pairs)
    except (ArithmeticError, ValueError, TypeError) as error:
        notes.append(str(error))
        result["rationale"] = str(error)
    return result
