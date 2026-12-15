# 最小调用示例（完全合成）

## 1. 输入和任务

[试件表](length.csv) 的 specimen 为唯一试件号，method 为加工方法，length_mm 是长度，单位 mm，date 为记录日。每件只测一次。重复导出的整行只计一次。NA 为未测，负长度非法，较大的正值需核实但没有删除依据。两批试件独立，示例预先要求在近似正态假设下计算 A 减 B 的均值差及双侧 95% 区间，另查异常值对估计的影响。小样本和偏态会削弱推断可靠性。

可直接请 Agent 使用本 Skill 按上述设定处理这份表。也可从 Skill 根目录手动运行[计划](plan.json)。

```bash
python -B scripts/run.py example/plan.json --out demo
python -B scripts/check.py --run demo
```

## 2. 示意输出，仅用于核查接口

```json
{
  "case_id": "demo-length",
  "status": "ok",
  "quality": {"n_input": 14, "exact_extra_rows": 1},
  "measures": [{
    "field": "length_mm",
    "unit": "mm",
    "n_used": 12,
    "inference": {
      "primary": {
        "method": "Welch t",
        "statistic": 1.127243,
        "df": 6.811321,
        "p": 0.297778,
        "effect": {"name": "mean_difference", "estimate": 2.166667, "ci": [-2.404010, 6.737344]}
      }
    }
  }]
}
```

以上为 `analysis.json` 的删节和舍入展示。用 `demo/audit.csv` 查逻辑记录 7（重复第 6 条）、12（缺测）和 14（界外标记保留）。两组各 6 件。手算均值分别为 76/6 和 63/6 mm，差为 13/6 mm。区间包含零，现有样本无法排除相反方向的差异。暂去 21 mm 后，A 组均值变为 11 mm，均值差降为 0.5 mm。应核对原记录，不能将删后结果选作主结论。

核查时以未舍入结果为准，展示数允许末位半单位舍入误差。示例与平台正式案例无关，不含正式答案。
