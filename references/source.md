# 取数、字段语义与双源核对

先看任务材料中的数据字典、原始表和版本说明。为每列确认原名、样本粒度、业务角色、原单位、目标单位、倍率、合法范围、缺失码及证据位置。数据库的声明类型和实际存储类型都无法证明单位或观测独立性。不同版本即便行数相同，也须核对内容。

## 在计划中填写 source

| 输入 | 配置和读取规则 |
| --- | --- |
| 通用 | `path` 为本地文件路径，可用相对计划文件的路径。`format` 可明确为 `csv`、`tsv`、`json`、`jsonl` 或 `sqlite`。默认依据 SQLite 文件头或扩展名，未知扩展名按 CSV 尝试。 |
| CSV、TSV | `encoding` 默认 `utf-8-sig`，`delimiter` 默认是逗号或制表符。默认 `header: true`，列名取第一条非空记录。无表头时必须设 `header: false` 并按原顺序填写 `columns`。有表头时也可用等长的 `columns` 显式改名，仍保存原表头。空白物理行如没有任何字符，跳过并记录行号。带分隔符的空字段保留。 |
| JSON、JSONL | 同样可指定 `encoding`。输入为扁平记录对象数组，或每行一个记录对象。字段集须一致，空值显式写 `null`。重复键、嵌套值、非有限数均报告失败。 |
| SQLite | `table` 可指定单表或视图，仅有一项时可省略。需要筛选、连接、投影、稳定排序时，用 `query` 取代 `table`，传单条只读查询。可用 `params` 数组绑定 `?`，或用对象绑定命名参数。结果列需唯一命名，避开 BLOB。 |

示例片段，列名和筛选值均为虚构演示。

```json
{
  "source": {
    "path": "readings.data",
    "header": false,
    "columns": ["station", "period", "mass"]
  },
  "crosscheck": {
    "source": {
      "path": "archive.sqlite",
      "query": "SELECT site, period, mass_g FROM observation WHERE batch = ? ORDER BY sample_id",
      "params": ["demo"]
    },
    "mapping": {"station": "site", "period": "period", "mass": "mass_g"},
    "numeric": ["mass"]
  }
}
```

## 先核对取数，再判断差异

在 Skill 目录执行 `python -B scripts/run.py --inspect readings.data archive.sqlite` 即可按上述示例探查。将演示文件替换为实际路径，每个文件单独输出一份 JSON。预览可用于确定表头和字段，不能代替完整取数。

1. `scripts/source.py` 仅用 Python 标准库。`inspect_source(path)` 返回文件哈希和预览。CSV 预览含可能的表头，最多四条记录，首次按默认编码、分隔符解析。SQLite 的 `schema` 包含可见表与视图、声明字段、主键次序、行数及最多三条预览。逐表查看 `error`，失败的视图不能作为成功证据。
2. `load_source(spec, base, out)` 返回原始记录数组和证据对象。路径以 `base` 为基准。除非 `out=None`，字节快照保存在输出目录下的 `sources/<sha256>.<格式>`。用 `path`、`sha256`、`snapshot`、`row_count`、`columns`、`types` 和预览追溯。CSV 的 `types` 为解析时的文本类型，数据库的 `types` 按查询返回值逐列统计实际类型。读取成功且返回零行，与查询报错分开报告。
3. 审计行号从 1 起，表示除表头和空行后的逻辑记录序号，或查询返回次序。保留换行字段，勿将该序号直接当作物理行号或主键。SQL 要求稳定顺序时明确 `ORDER BY` 唯一键，少列投影时保留能识别独立观察的字段。连接前后核对记录总数、键的非空率与唯一性，检查一对多连接是否令样本量膨胀。若未要求合并，两个来源单独核对，避免叠加样本量。
4. `compare_rows(left, right, mapping=..., numeric=...)` 仅对指定列比较，忽略行序、保留重复次数。默认两侧列名集合须相同。显式映射按左列名到右列名一一对应。未映射列不参与，范围须在报告中说明。除 `numeric` 指定的左列外，均按原值转成字符串比较，前导零有意义。`NULL` 与空串有别。数值按返回值的十进制字符串解析，容差为 0。无法解析者退回文本比较，`numeric_text_fallback` 记录两侧合计次数。不得由文本匹配推断值有效。
5. `left_only`、`right_only` 为各侧多出的记录数，`left_examples`、`right_examples` 提供对应内容的代表行号。若不符，先核版本、列序、单位、排序、筛选、缺失编码和数值精度。若有明确舍入公差，另存容差依据和复核代码，保留原始差异。切勿自动挑选使结论显著的版本。

## 失败与恢复

输入限于可装入内存且允许在结果目录保留副本的静态文件。SQLite 使用只读连接及查询授权限制，查询和元数据共用约 30 秒进度中断预算。发现非空 WAL 或回滚日志时，需一致性快照。不要移除日志或修改源库。

`SourceError.evidence` 区分 `missing`（无输入）、`ambiguous`（无法唯一定位表或确认快照等）与 `failed`（解析、权限、查询等错误），保留已有哈希、SQL 和错误信息。先检查路径、编码、字段、SQL 参数和日志状态。若按任务允许改用导出文件，要列出未完成的数据库核验，保留原失败原因。
