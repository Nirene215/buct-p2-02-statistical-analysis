# 统计分析与结果解读 · 第二期参赛作品

> 对科研表格或 SQLite 实测数据做可复算的描述统计、独立组或配对比较与结果解读。用于核查数据字典、重复与缺失、检验假设、效应量和置信区间，并按案例合同交付含源记录定位、图表和代码的结果。适合“差多少、精度如何、能否作此解释”等问题。

| 项目 | 内容 |
|---|---|
| 赛期 | 第二期 · 北化分站赛（作品提交 2026-12-14 → 12-20；评定 12-21 → 12-25） |
| 赛题 | 统计分析与结果解读（track：数据；challenge `challenge-c0e1e220`） |
| 技能入口 | [`SKILL.md`](SKILL.md)（技能名 `research-stats`） |
| 平台题面 | https://play.bohrium.com/challenge/challenge-c0e1e220/guide |
| GitHub 加分 | ✅ 有（题面：GitHub 公开作品链接为额外附加分，最高 +5 分；评审无需登录即可打开并找到作品） |

本仓库是「统计分析与结果解读」赛题的参赛作品，**作品入口就是根目录的 [`SKILL.md`](SKILL.md)**，
脚本、参考文档与示例都在仓库内；配套说明见 [`SUBMISSION.md`](SUBMISSION.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `example/` | 3 个文件：`guide.md`, `length.csv`, `plan.json` |
| `GITHUB_URL.txt` | 72 B |
| `references/` | 4 个文件：`delivery.md`, `inference.md`, `run.md`, `source.md` |
| `requirements.txt` | 69 B |
| `scripts/` | 8 个文件：`check.py`, `cohort.py`, `inference.py`, `plots.py`, `report.py`, `run.py` …等 8 个文件 |
| `SKILL.md` | 5634 B |
| `SUBMISSION.md` | 2355 B |
| `README.md` | 本说明 |

## 快速开始


```sh
python -B scripts/run.py example/plan.json --out demo
python -B scripts/check.py --run demo
python -B scripts/selftest.py
```


## 作品说明（SUBMISSION.md）

## 好任务

当研究者问“两组相差多少”，先要知道什么算一个样本。一次重复导出能改变均值和标准误，一条未匹配的记录会改变配对分母。即使检验公式正确，这些问题仍会影响结论。本作品聚焦连续测量的描述、组间或配对差异及其精度，保留从源记录到报告数字的核查路径。

## 好作品

Agent 从 [SKILL.md](SKILL.md) 进入。先读本次任务、字典与输出合同，再按源表或只读 SQLite 查询配置计划。可同时核对快照和数据库，按列映射比较取值及重复次数。逐指标记录结构筛选、无效值、缺测、异常与未配对原因。单位、唯一键或数据版本存在未解冲突时，保留可做的描述并暂停相应推断。

按估计目标选择均值、秩或配对方向的比较。记录分布和方差诊断，把估计值、区间、组序与校正后的证据放在一起。清洗表、统计表、图、报告、脚本、源快照、参数与哈希保留在运行目录。Agent 再按每个实际案例的合同组装 result.json。复杂相关结构或其他结局需要专门模型，不能直接套用内置独立组方法。

从本目录执行以下命令可跑通[合成示例](example/guide.md)。依赖、字段、失败处理及复算见[运行说明](references/run.md)。

```bash
python -B scripts/run.py example/plan.json --out demo
python -B scripts/check.py --run demo
python -B scripts/selftest.py
```

## 好效果

同一份合成试件表上，比较两个可复算的处理口径。两者均按 A 减 B 计算长度均值差。

|处理口径|有效行|均值差|
|---|---:|---:|
|仅跳过 NA，保留重复导出|13|2.238095 mm|
|依字典去除重复导出，再排除缺测|12|2.166667 mm|

区别可定位到第 7 条逻辑记录。主分析保留第 14 条较大的测量值，95% Welch 区间约为 [−2.404, 6.737] mm。若暂去该点，均值差降为 0.5 mm。报告因此同时展示独立试件数、估计精度和对单点的敏感性。

以上是本地合成数据的流程核查。可用自检命令重现，另有数值、配对、双源与异常分支断言。未运行平台固定案例或基础 Agent 对照，无官方成绩或增益结论。正式比较由平台按真实输入执行。
