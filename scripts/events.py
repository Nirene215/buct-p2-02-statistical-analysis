"""Opt-in rate comparison and right-censored analysis. No model fitting by default."""
from collections import Counter
import math

import numpy as np
from scipy import stats


def _km(times, status, alpha):
    """Risk sets are evaluated just before t. Events precede tied censorings."""
    counts = Counter(times)
    deaths = Counter(t for t, s in zip(times,status) if s == 1)
    curve = []
    risk, surv, greenwood = len(times), 1., 0.
    z = float(stats.norm.isf(alpha/2))
    for t in sorted(counts):
        d = deaths[t]
        if d:
            surv *= (risk-d)/risk
            if d < risk:
                greenwood += d/(risk*(risk-d))
        ci = None
        if 0 < surv < 1:
            radius = z * math.sqrt(greenwood)/abs(math.log(surv))
            ci = [surv**math.exp(radius),surv**math.exp(-radius)]
        curve.append(dict(time=t, risk=risk, events=d, censored=counts[t]-d, survival=surv, ci=ci))
        risk -= counts[t]
    return dict(n=len(times), events=sum(deaths.values()), curve=curve,
                median=next((p["time"] for p in curve if p["survival"]<=.5
                             or math.isclose(p["survival"],.5,rel_tol=1e-13)), None))


def _logrank(curves):
    a, b = curves
    risk = [a["n"],b["n"]]
    lookup = [{p["time"]:p for p in g["curve"]} for g in curves]
    score, var = 0., 0.
    for t in sorted(set(lookup[0]) | set(lookup[1])):
        at = [g.get(t,{}) for g in lookup]
        n = sum(risk)
        d = sum(p.get("events",0) for p in at)
        if n>1 and d:
            score += at[0].get("events",0) - d*risk[0]/n
            var += risk[0]*risk[1]*d*(n-d)/(n*n*(n-1))
        for i, p in enumerate(at):
            risk[i] -= p.get("events",0)+p.get("censored",0)
    return score,var


def analyze(groups, aux, m, alpha):
    out = dict(status="ok", primary=None, warnings=[], diagnostics={}, pairwise=[], unit=m["unit"],
               kind=m["kind"], alpha=alpha, by_group={})
    by = out["by_group"]
    if m["kind"]=="count":
        out["rationale"] = "指定独立 Poisson 事件和固定暴露量，按总事件数条件化做精确二项检验。"
        out["unit"] += "/" + m["exposure_unit"]
        for group, v in groups.items():
            exposure = aux[group][m["exposure"]]
            k, e = int(sum(v)), math.fsum(exposure)
            rate = k/e
            ci = [float(stats.chi2.ppf(alpha/2,2*k)/(2*e)) if k else 0.,
                  float(stats.chi2.isf(alpha/2,2*k+2)/(2*e))]
            phi = (sum((x-rate*w)**2/(rate*w) for x,w in zip(v,exposure))/(len(v)-1)
                   if rate>0 and len(v)>1 else None)
            by[group] = dict(n=len(v),events=k,exposure=e,rate=rate,ci=ci,dispersion=phi)
            if phi is not None and phi>2:
                out["warnings"].append(f"{group} 组 Pearson 离散比大于 2，存在过度离散迹象，需另查聚类和异质性。")
                out["status"]="partial"
        if len(by)!=2 or sum(x["events"] for x in by.values())==0:
            out["warnings"].append("率比比较需两个独立组且总事件数大于零。")
            out["status"]="partial"
            return out
        a,b = by.values()
        k,n = a["events"], a["events"]+b["events"]
        test = stats.binomtest(k,n,p=a["exposure"]/(a["exposure"]+b["exposure"]))
        lo,hi = test.proportion_ci(1-alpha,method="exact")
        ratio = lambda x: (x/(1-x))*(b["exposure"]/a["exposure"]) if x<1 else None
        if b["events"]==0:
            out["warnings"].append("次组事件数为零，率比没有有限估计，区间上限无穷，以 null 保留。")
            out["status"]="partial"
        out["primary"]=dict(method="Conditional exact Poisson", statistic=k, df=None,p=float(test.pvalue),
             effect=dict(name="incidence_rate_ratio",estimate=ratio(k/n),ci=[ratio(lo),ratio(hi)],
                         ci_method="Clopper–Pearson transform",unit="dimensionless"))
        return out

    out["rationale"]="只处理同一起点、无左截断且独立右删失的时间资料，事件先于同一时间的删失计入。"
    for group,times in groups.items():
        by[group] = _km(times,aux[group][m["status_field"]],alpha)
    out["warnings"].append("KM 使用逐时点 Greenwood 对数-对数区间，生存估计为 0 或 1 时不报此区间。中位时间空缺表示尚未达到。")
    if m["method"]=="logrank":
        if len(by)!=2:
            out.update(status="partial")
            out["warnings"].append("内置 log-rank 只接受两组。")
            return out
        score,var = _logrank(list(by.values()))
        out["diagnostics"].update(observed_minus_expected=score,variance=var)
        if var<=0:
            out.update(status="partial")
            out["warnings"].append("没有同时在险且有信息的事件，log-rank 方差为零。")
            return out
        if sum(r["events"] for r in by.values())<10:
            out["warnings"].append("总事件数少于 10，卡方近似不稳定，仅作探索。")
            out["status"]="partial"
        x=score**2/var
        out["primary"]=dict(method="Log-rank",statistic=x,df=1,p=float(stats.chi2.sf(x,1)),
            effect=dict(name="group_survival_curves",estimate=None,ci=None,unit="probability",
                        ci_method="Pointwise Greenwood log-log in by_group"))
        out["warnings"].append("log-rank 比较整条曲线，各时间点 S(t) 和区间见 by_group，不能解释为风险比。")
    return out


def render(inf):
    lines = ["",inf["rationale"],""]
    count=inf["kind"]=="count"
    for g,s in inf["by_group"].items():
        item = f"- {g} 组 n={s['n']}，事件数 {s['events']}。"
        if count:
            item += (f"暴露总量 {s['exposure']:.5g}，率 {s['rate']:.5g} {inf['unit']}，"
                     f"精确区间 [{s['ci'][0]:.5g}, {s['ci'][1]:.5g}]，离散比 {s['dispersion']}。")
        else:
            item += f"中位时间 {s['median'] if s['median'] is not None else '未达到'}。"
        lines.append(item)
    p=inf["primary"]
    if p:
        lines.append(f"\n{p['method']} 统计量 {p['statistic']:.6g}，df {p['df'] or '不适用'}，p = {p['p']:.6g}。")
        if count:
            e=p["effect"]
            lines.append(f"首组相对次组的率比为 {e['estimate'] if e['estimate'] is not None else '无穷'}，条件精确区间 {e['ci']}。")
    return lines


def draw(inf, *, field, path, seed):
    from plots import _labels
    from matplotlib.figure import Figure
    import matplotlib as mpl
    notes=[]
    fields={"Measure":field,"Unit":inf["unit"],**{f"G{i}":g for i,g in enumerate(inf["by_group"],1)}}
    font,(title,unit,*labels)=_labels(fields,notes)
    with mpl.rc_context({"font.family":font,"text.parse_math":False,"svg.hashsalt":str(seed),"axes.unicode_minus":False}):
        fig=Figure(figsize=(8,4.6),constrained_layout=True)
        ax=fig.subplots()
        ax.spines[["top","right"]].set_visible(False)
        groups=list(inf["by_group"].values())
        names=[f"{g} (n={s['n']})" for g,s in zip(labels,groups)]
        if inf["kind"]=="count":
            for i,s in enumerate(groups):
                ax.hlines(i,*s["ci"],lw=2,color="#117570")
                ax.scatter([s["rate"]],[i],color="#17354b",zorder=3)
            ax.set_yticks(range(len(groups)),names)
            ax.set_ylim(len(groups)-.5,-.5)
            ax.set_xlabel(f"Event rate [{unit}]")
            ax.set_title(f"{title}  |  {(1-inf['alpha'])*100:g}% exact Poisson intervals")
        else:
            for name,s in zip(names,groups):
                x=[0]+[p["time"] for p in s["curve"]]
                y=[1]+[p["survival"] for p in s["curve"]]
                line=ax.step(x,y,where="post",label=name)[0]
                for r in s["curve"]:
                    if r["censored"]:
                        ax.plot(r["time"],r["survival"],marker="+",color=line.get_color())
            ax.set(xlabel=f"{title} [{unit}]",ylabel="Survival probability",ylim=(-.03,1.03))
            ax.legend()
            ax.set_title("Kaplan-Meier estimates   |   + marks censoring")
        fig.savefig(path,dpi=180)
        fig.savefig(path.with_suffix(".svg"),metadata={"Date":None})
    return notes
