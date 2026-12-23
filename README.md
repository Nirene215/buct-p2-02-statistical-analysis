# 统计分析与结果解读 · v5

[Skill 入口](SKILL.md) · [作品说明](SUBMISSION.md) · [连续结局示例](example/guide.md)

本版保留 v4 的连续分析命令、结果格式和[相关与一元回归](references/association.md)。新增[独立两组的二元分析](references/binary.md)，可从每个单位的分组和结局复算事件比例、风险差、风险比、优势比、区间与检验。两个可选工具只在任务明确要求时运行，各用独立计划与输出文件。

在此目录中运行原始示例，使用尚未写入的输出目录。

```bash
python -B scripts/run.py example/plan.json --out demo
python -B scripts/check.py --run demo
```

[配置与依赖](references/run.md)沿用 v1。实际案例须另按原输出合同填写 `result.json`。本地验证只使用合成数据。随包保留原项目链接，不代表远端已同步本版。
