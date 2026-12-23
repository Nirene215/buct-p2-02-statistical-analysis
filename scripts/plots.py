"""Headless, reproducible plots of the same observations used in the estimates."""
import unicodedata
from pathlib import Path

import numpy as np
import matplotlib as mpl
from matplotlib import font_manager, ft2font
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

INK, TEAL, ACCENT, GRID = "#17354b", "#007971", "#b74616", "#dce5e9"


def _summary_chart(d, path, seed, alpha=None):
    notes=[]
    field=d["field"]
    groups=list(d["summary"])
    cats=d["categories"] if alpha is None else []
    if len(groups)>40 or len(cats)>30:
        raise ValueError("分组或类别过多，请核对语义并分面作图。")
    fields={"Measure":field,"Unit":d["unit"] or "?"}
    fields.update({f"G{i}":g for i,g in enumerate(groups,1)})
    fields.update({f"C{i}":c for i,c in enumerate(cats,1)})
    font,(name,unit,*labels)=_labels(fields,notes)
    with mpl.rc_context({"font.family":font,"text.parse_math":False,"svg.hashsalt":str(seed),"axes.unicode_minus":False}):
        fig=Figure(figsize=(10,max(4,.6*len(groups)+1.6)),constrained_layout=True)
        ax=fig.subplots()
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID)
        rows=list(d["summary"].values())
        if alpha is not None:
            for i,row in enumerate(rows):
                if not row["n"]:
                    continue
                ax.barh(i,row["mean"],height=.5,color=TEAL,alpha=.65)
                if row["mean_t_ci"]:
                    low,high=row["mean_t_ci"]
                    ax.hlines(i,low,high,color=INK,lw=2)
                    ax.vlines([low,high],i-.075,i+.075,color=INK)
                else:
                    notes.append(f"{groups[i]} 无可估均值区间，仅绘均值。")
            ax.axvline(0,color=INK,lw=.8)
            ax.set_xlabel(f"{name} [{unit}]")
            ax.set_title(f"Group means  |  Whiskers: {(1-alpha)*100:g}% marginal t intervals")
        else:
            left=np.zeros(len(groups))
            for c,title in zip(cats,labels[len(groups):]):
                v=np.array([row["counts"].get(c,0) for row in rows])
                ax.barh(range(len(groups)),v,left=left,label=title,height=.55)
                left+=v
            ax.legend(loc="center left",bbox_to_anchor=(1,0.5))
            ax.set(xlabel="Number of observations",title=name)
        ax.set_yticks(range(len(groups)),[f"{g} (n={s['n']})" for g,s in zip(labels,rows)])
        ax.invert_yaxis()
        fig.savefig(path,dpi=180)
        fig.savefig(path.with_suffix(".svg"),metadata={"Date":None})
    return notes


def means(d, *, path, seed, alpha):
    return _summary_chart(d,path,seed,alpha)


def frequencies(d, *, path, seed):
    return _summary_chart(d,path,seed)


def _labels(fields, notes):
    """Prefer a local font that actually contains the requested glyphs."""
    needed = {ord(c) for s in fields.values() for c in s if not c.isspace()}
    best = -1
    for family in ("DejaVu Sans", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei",
                   "Source Han Sans SC", "WenQuanYi Zen Hei", "PingFang SC", "SimSun"):
        try:
            font = font_manager.findfont(family, fallback_to_default=False)
            glyphs = ft2font.FT2Font(font).get_charmap()
        except (ValueError, OSError, RuntimeError):
            continue
        score = sum(code in glyphs for code in needed)
        if score > best:
            best, name, chars = score, family, glyphs
        if score == len(needed):
            break
    if best < 0:
        raise RuntimeError("无可用绘图字体")
    labels = []
    for key, raw in fields.items():
        width = sum(2 if unicodedata.east_asian_width(c) in "FW" else 1 for c in raw)
        limit = 28 if key == "Measure" else 17
        if not raw.strip() or width > limit or any(ord(c) not in chars or not c.isprintable() for c in raw):
            notes.append(f"图中标签 {key} 对应 {raw!r}（原标签过长、为空或字体缺字）。")
            raw = key
        labels.append(raw)
    if len(set(labels[2:])) != len(labels[2:]):
        for i, (key, raw) in enumerate(list(fields.items())[2:], 2):
            if labels[i] != key:
                notes.append(f"图中标签 {key} 对应 {raw!r}（避免重名）。")
            labels[i] = key
    return name, labels


def _ecdf(ax, data, delta):
    x, counts = np.unique(data, return_counts=True)
    lo, hi = min(x[0], 0) if delta else x[0], max(x[-1], 0) if delta else x[-1]
    pad = (hi - lo or abs(lo) or 1) * .05
    if delta:
        ax.axvline(0, color=ACCENT, ls="--", lw=1.1, zorder=3)
    ax.step(np.r_[lo-pad, x, hi+pad], np.r_[0, counts.cumsum()/len(data), 1],
            where="post", color=TEAL, lw=2)
    ax.set(xlim=(lo-pad, hi+pad), ylim=(-.03, 1.03), ylabel="Cumulative proportion")
    ax.grid(axis="both", color=GRID)


def _distributions(ax, series, labels, seed):
    rng = np.random.default_rng(seed)
    for i, v in enumerate(series):
        n = len(v)
        if not n:
            continue
        # Set the full range even if the displayed dots omit an extreme.
        ax.update_datalim([(v.min(), i), (v.max(), i)])
        if n >= 4:
            q1, med, q3 = np.quantile(v, [.25, .5, .75], method="linear")
            d = 1.5 * (q3 - q1)
            lower, upper = v[v >= q1-d].min(), v[v <= q3+d].max()
            y = i - .13
            ax.hlines(y, lower, upper, color=INK, lw=1.1)
            ax.vlines([lower, upper], y-.07, y+.07, color=INK, lw=1.1)
            ax.add_patch(Rectangle((q1, y-.115), q3-q1, .23, facecolor="#ceebe7",
                                   edgecolor=INK, zorder=2))
            ax.vlines(med, y-.12, y+.12, color=ACCENT, lw=2, zorder=3)
        dots = rng.choice(v, 2000, replace=False) if n > 2000 else v
        jitter = rng.uniform(.08, .31, len(dots)) if n >= 4 else np.arange(n)*.1 - (n-1)*.05
        ax.scatter(dots, i+jitter, s=17 if n < 100 else 8, color=TEAL,
                   alpha=.75 if n < 100 else .3, linewidths=0)
    ax.autoscale_view()
    ax.set_yticks(range(len(series)), [f"{k}\nn = {len(v)}" for k, v in zip(labels, series)])
    ax.set_ylim(len(series)-.5, -.5)
    ax.grid(axis="x", color=GRID)


def draw(groups, *, field, unit, paired, path, seed):
    """Write PNG and SVG. Return all label substitutions and sampling notes."""
    path = Path(path)
    notes = []
    series = [np.asarray(x, dtype=float) for x in groups.values()]
    if not any(v.size for v in series):
        raise ValueError("没有有效观测可绘图")
    if any(v.ndim != 1 or not np.all(np.isfinite(v)) for v in series):
        raise ValueError("仅接受一维、有限的清洗后数值")
    if paired and (len(series) != 2 or series[0].size != series[1].size):
        raise ValueError("请提供两个按配对标识对齐的等长数组")
    if len(series) > 80:
        raise ValueError("超过 80 组，请核查分组是否为标识列，或分面制图")
    fields = {"Measure": str(field), "Unit": str(unit or "unit unknown")}
    fields.update({f"G{i}": str(k) for i, k in enumerate(groups, 1)})
    font, (measure, scale, *labels) = _labels(fields, notes)
    n = len(series[0])
    many = len(series) > 1 and not paired
    style = {"font.family": font, "font.size": 10, "text.color": INK,
             "text.usetex": False, "text.parse_math": False, "axes.unicode_minus": False,
             "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "svg.hashsalt": str(seed), "svg.fonttype": "path"}
    with mpl.rc_context(style):
        fig = Figure(figsize=(9.2, max(4.5, 1.65 + .86*len(series)) if many else 4.8),
                     constrained_layout=True, facecolor="white")
        if paired and n <= 80:
            fig.set_size_inches(10.4, max(4.8, 1.6 + n*.075))
            ax, changes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1], "wspace": .14})
        else:
            ax = fig.subplots()
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        label = f"{measure} [{scale}]"
        if many:
            _distributions(ax, series, labels, seed)
            title = "Observations by group"
            subtitle = "Dots show observations. Boxes show quartiles and median for n >= 4. Whiskers use 1.5 IQR."
            if any(len(v) > 2000 for v in series):
                subtitle = "Up to 2,000 random dots per group. Boxes (n >= 4), whiskers (1.5 IQR) and counts use all data."
                notes.append(f"每组超过 2000 点时无放回抽绘 2000 点（seed={seed}），箱线和统计量使用全部有效值。")
            ax.set_xlabel(label, labelpad=9)
        elif paired and n <= 80:
            ax.plot([0, 1], np.asarray(series[::-1]), color=TEAL, alpha=.65 if n <= 20 else .28,
                    lw=1.1, marker="o", ms=4)
            ax.set_xticks([0, 1], labels[::-1])
            ax.set(xlim=(-.22, 1.22), ylabel=label if len(label) <= 28 else f"{measure}\n[{scale}]")
            ax.yaxis.set_offset_position("right")
            ax.grid(axis="y", color=GRID)
            title = "Paired observations"
            subtitle = f"{n} complete pairs. Identical lines may overlap."
            dx = np.sort(series[0] - series[1])
            y = np.arange(1, n+1)
            changes.spines[:].set_visible(False)
            changes.set_axisbelow(True)
            changes.grid(axis="x", color=GRID)
            changes.tick_params(length=0, pad=7)
            changes.set_yticks([])
            changes.axvline(0, color=INK, ls="--", lw=1)
            changes.hlines(y, 0, dx, color=GRID, lw=1.2)
            changes.scatter(dx, y, s=24 if n <= 30 else 11, c=[ACCENT if x < 0 else TEAL for x in dx], zorder=3)
            changes.set_xlabel(f"{labels[0]} minus {labels[1]}\n[{scale}]", labelpad=8)
            changes.set_title("Within-pair differences", loc="left", pad=28, fontsize=15)
            changes.annotate("One dot per pair, sorted by difference.", xy=(0, 1), xycoords="axes fraction",
                             xytext=(0, 8), textcoords="offset points", fontsize=9, color="#425c6e")
        else:
            v = series[0] - series[1] if paired else series[0]
            _ecdf(ax, v, paired)
            title = "Empirical distribution of paired differences" if paired else "Empirical distribution"
            subtitle = (f"{labels[0]} minus {labels[1]}     |     {n} complete pairs     |     Dashed line at zero"
                        if paired else f"{labels[0]}     |     n = {n}")
            ax.set_xlabel(("Difference in " if paired else "") + label, labelpad=9)
        ax.set_title(title, loc="left", pad=28, fontsize=15)
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                    textcoords="offset points", fontsize=9, color="#425c6e")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    return notes
