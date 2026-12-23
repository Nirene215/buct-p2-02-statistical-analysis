# 统计分析与结果解读 · v4

[Skill 入口](SKILL.md) · [作品说明](SUBMISSION.md) · [原始示例](example/guide.md) · [可选分析](references/association.md)

本版保留连续结局工具的原有命令和结果格式。需要双变量相关与一元线性回归时，先按可选说明准备任务专用计划，使用单独的输出文件。普通分析无须读取或执行该工具。

在此目录中运行原始示例，使用尚未写入的输出目录。

```bash
python -B scripts/run.py example/plan.json --out demo
python -B scripts/check.py --run demo
```

[配置与依赖](references/run.md)沿用 v1。实际案例须另按原输出合同填写 `result.json`。本地验证只使用合成数据。随包保留原项目链接，不代表远端已同步本版。
