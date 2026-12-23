# 计划、运行与复算

## 环境和入口

本地从包含 `SKILL.md` 的目录执行。Python 3.10+，离线优先使用现有科学计算环境。新环境用 `python -m pip install -r requirements.txt` 安装 PyPI 发行包。NumPy 做数组运算，SciPy 做推断，Matplotlib 生成图，jsonschema 仅用于正式 JSON Schema。SQLite 来自 Python 标准库。版本范围见依赖文件。实测 Python 3.14.6、NumPy 2.4.6、SciPy 1.18.0、Matplotlib 3.11.0、jsonschema 4.25.1。复算优先使用原运行记录的相同版本。无需联网服务、个人配置或密钥。

```bash
python -B scripts/run.py --inspect example/length.csv
python -B scripts/run.py example/plan.json --out demo
python -B scripts/check.py --run demo
python -B demo/scripts/run.py demo/replay.json --out second
python -B scripts/check.py --run second --against demo
```

`--inspect` 仅用标准库，支持同时列多个文件。正式执行用新的输出目录，保留历次记录。命令退出码 0 表示完成，2 表示部分完成或命令行参数错误，1 表示失败。先检查是否生成 analysis.json 及其中的 stage、status、issues。输出目录非空时脚本拒绝覆盖。退出码 0 仅表示计划执行成功，结论与原任务的对应关系仍需审核。

## 计划字段

UTF-8 JSON，每份计划定义一个数据源的一个分析设计。可用多份计划分开处理不同子问题。不要在不同计划间遗漏共同的多重比较族。完整可运行例见 [plan.json](../example/plan.json)。

|键|填写方式|
|---|---|
| `case_id`、`source` | 原标识和主来源对象，必填。文件路径相对计划文件或使用绝对路径。若有第二来源，填 `crosscheck`。见[取数说明](source.md)。 |
| `dictionary` | 字段语义和证据位置，含原单位、缺失码、版本和范围依据。支持自然语言说明或按字段名索引的对象。缺省会暂停推断。 |
| `design`、`design_basis`、`subject_id` | `describe`（默认）允许无组或分组描述。`independent` 为独立组，`paired` 为两个条件的长表，`repeated` 只作分层描述，`association` 为不分组的相关或回归。若省略 design，配对键触发 paired，提供 predictors 则按 association。推断须给出独立依据。独立组或关联分析可填 subject_id 列名，标识重复或缺失时暂停推断。 |
| `group`、`levels` | 组字段和有序标签数组。默认按首次出现排序。指定时只纳入列出的水平，其他行记为 outside_levels。第一水平减第二水平。字符串去两端空格，区分大小写，数值标签按实际文本核对。 |
| `pair_id`、`key` | 配对需填标识列名。key 为定义单条观测的唯一键列名数组。默认配对用标识和组别，其他设计不假定键。缺键行隔离，冲突键集合整体隔离并暂停推断。宽表先转长表，留原行与条件对应表。 |
| `duplicates`、`duplicate_basis` | `review` 默认标记整行重复并暂停推断，`keep` 用于有独立性证据的相同观测，`drop_exact` 只对所有字段类型和值均相同的记录保留首次。后两者遇重复须写依据。含唯一导出行号时另查业务重复。 |
| `missing`、`dates` | 全局缺失码数组，默认空串，空白及 null 始终视为缺失。各字段专属码放指标中。日期校验如 `{"date":"%Y-%m-%d"}`，失败标记，不自动改写或删除。若决定时间窗先单独处理。 |
| `measures` | 非空数组，每项指定 `field`、`kind`、目标单位 `unit`、可选方法 `method`（默认 auto）、专属缺失码 `missing` 和依据 `basis`。数值可填正倍率 `scale`（默认 1）、目标单位闭区间 `bounds`（null 端表示不设界）。同单位正数阈值 `important_difference` 只对均值差自动解释。 |
| `pairwise`、`adjustment` | 组对默认关闭。按题意用 true 开启，连续多组 rank 还可用 `"dunn"`。调整方法为 `"holm"`（默认）或 `"bh"`。单个指标可覆盖 pairwise。 |
| `sensitivity`、`chart` | 连续结局默认另算同样本的检验对照，设 sensitivity 为 false 则关闭，可按指标覆盖。指标 chart 默认 distribution，连续均值也可指定 mean_ci，误差线为未校正的均值 t 区间。 |
| `missing_limit` | 默认 0.30，属于可改的审查阈值，并非通用科学界限。各组结构筛选后，缺测、无效、硬界外及不完整配对合计占比超过阈值就暂停该指标推断。结构损失另查 records.csv。 |
| `alpha`、`seed`、`resamples`、`plot` | 默认 0.05、42、4000、true。置信水平为 1−α，重抽样或置换至少 1000 轮。按题目改动并在报告说明。 |

结构化字典例如 `{"response":{"kind":"binary","event":"yes","categories":["yes","no"],"basis":"字典表 2 第 3 行"}}`。脚本从字段定义读取类型、单位、类别、事件、缺失和暴露列，冲突时停止。输入是自然语言时由 Agent 转录，不凭样本分布猜测事件含义。指定方法和列角色可触发相应分支。仅观察到 0/1 或纯文本、缺少类别定义时先给频数，待核实后再推断。非负整数未必是计数，不从整数外观推断观察时长。

数值列支持有限十进制和科学计数文本。先匹配缺失码，再乘换算倍率，最后检查硬界。文本默认按去两端空白后的字面匹配。数值指标的全局或指标专属 missing 中 JSON 数字按数值匹配，如 `[-999]` 能匹配 `-999.00`。对 SQLite 和 JSON 原生数字及辅助数值列，能解析为数字的缺失码按数值比较。键和组标签按文本匹配。混合单位、区间删失、检测限、逗号小数、日期参与入组等须用可复核的前置转换。未知单位时不要填写倍率或依赖单位的范围。未给出数值单位时只做暂定描述。

具体配置分别见[连续比较](inference.md)、[二元与分类](tables.md)、[相关与回归](models.md)、[计数与生存](events.md)。`field_audit` 给出实际存储类型和字典依据。核对 SQLite 的声明类型、实际类型和预期单位，文本数字须严格解析。审计和清洗表的 aux_raw、aux 以 JSON 保存解释变量、状态或暴露量的原值及计算值。辅助字段缺失码可用 `aux_missing` 按列声明。样本流按首个排除原因计数，多个辅助问题另记在 flags。

## 记录与解释

- `analysis.json` 为本次计划计算记录，含源文件哈希、版本、SQL、实际字段类型、质量、各指标流量和警告。逐项看 `measures[i].summary`、`inference`、`sensitivity`、`interpretation`。状态 partial 可保有有效子结果，failures 应定位到 stage、error、failure_kind 或日志。来源失败时 missing 为材料缺失、ambiguous 为待澄清、failed 为读取或执行失败。
- `sources/` 存原始字节，`plan.json` 保存原参数，`rules.json` 加入默认值，`replay.json` 换用相对快照路径。脚本副本、`run.log` 和 `sha256.json` 供追溯。保留源数据须符合案例授权。不能复制原始文件时另写仅记录哈希和获准定位信息的读取流程。
- `records.csv` 是结构筛选台账，`audit.csv` 每个指标每条原始逻辑记录一行。row 从 1 起，duplicate_of 指原记录，flags 为标记，exclude 为所有理由，空数组表示纳入。`clean.csv` 是分析用长表，一条观测可贡献多个指标，按 field 取子表，不能用总行数作样本量。CSV 为文本，导入时保留 ID 和原值的文本类型。
- `summary.csv` 含样本量、均值、样本 SD（n−1 分母）、SE、线性分位数、四分位距、未缩放的绝对中位差、最小、最大、极差、偏度和超额峰度（后两者作小样本偏差修正）。SD 与原值同单位，偏度、峰度无量纲。均值 t 区间用样本 SE，独立正态条件下为精确区间，偏态小样本慎用。组内不足两条、常量等情形不报不可用项。一个空组不能静默改为新的比较问题。
- 每组至少 4 个有效值时，标记低于 Q1−1.5 IQR 或高于 Q3+1.5 IQR 的记录，配对另查差值。IQR 为零时同样执行，结合并列解释。主分析保留标记者，敏感性表另给暂去标记者后的 n、均值和中位数，配对整对移除。先查录入错误，不以敏感性分析挑选显著结果。
- `distribution_*.png` 和同名 SVG 按指标顺序输出。单组用经验分布，独立组以原始点和箱线示分布，n<4 仅画点，超过 2000 个点按种子抽绘，统计和箱线保留全量。配对至多 80 对用连线和逐对差值点图，右侧条件减左侧条件等于第一水平减第二水平，更多用差值经验分布。标签回退时在警告中找映射并放回图注。超过 20 组默认暂缓推断，超过 80 组需自行分面。图形不可用须记录原因，补绘后实际检查。
- `report.md` 从 analysis.json 读回生成。多个指标的主检验按整份计划进行 Holm 或 BH 校正，未估计项保留名额。各指标组对仅在该指标内校正，区间均为逐项。回归的总体 F 与单个系数属于不同问题，系数表给出原始 p。若案例另定义比较族或要求同时区间，按指定范围重算并替换对应结论。

## 失败处理与维护

在 Skill 根目录执行 `python -B scripts/selftest.py` 可离线复核合成示例、快照复跑、配对错序、缺失码、推断与校正、数据库和合同字段检查。测试在临时目录运行，不作用于正式输入。

输入缺失时列明文件。SQL 返回空集时检查条件、字段和表版本，连接失败时保留确切错误及可用的导出结果。未知键、重复语义、单位或不支持的设计需要澄清，无法交互时只交有依据的子结果。缺包先查解释器和环境清单，在获准环境使用现有等价工具或按依赖文件安装。不可把未执行的代码写为验证通过。

`check.py --run` 复核文件哈希、行守恒、配对顺序、n、均值、SD、概率、原始均值差及区间，均值和 SD 用标准库独立重算，相对容差 1e−10、绝对容差 1e−12。`--against` 同时核对两次运行的主源哈希、质量、分析结果及双源比较，预期同环境完全相同。改依赖或规则时更新版本、口径说明与示例，在独立目录跑回归。不要覆盖前版输出。
