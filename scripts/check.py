"""Local consistency checks. No grading, generation of answers or network access."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("JSON 对象内有同名字段")
    return d


def invalid(token):
    raise ValueError(f"JSON 含非有限数值 {token}")


def read(path):
    x = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=invalid)
    json.dumps(x, allow_nan=False)
    return x


def ensure(test, msg):
    if not test:
        raise ValueError(msg)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def audit(root):
    checksums = read(root / "sha256.json")
    ensure({"analysis.json", "rules.json", "run.log", "scripts/run.py"} <= checksums.keys(), "清单不完整")
    for name, digest in checksums.items():
        path = (root / name).resolve()
        ensure(path.is_relative_to(root.resolve()) and path.is_file(), f"缺少文件或路径越界 {name}")
        ensure(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"哈希不一致 {name}")
    result = read(root / "analysis.json")
    rules = read(root / "rules.json")
    ensure(result["case_id"] == rules["case_id"], "输入标识不一致")
    ensure(result["stage"] == "finished" and result["status"] != "failed", "运行未完成，请检查 run.log")
    n = result["source"]["row_count"]
    ensure(n == result["quality"]["n_input"], "来源行数不一致")
    ensure(result["source"]["snapshot"] in checksums, "无原始快照")
    with (root / "audit.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    with (root / "clean.csv").open(encoding="utf-8", newline="") as stream:
        clean = list(csv.DictReader(stream))
    for d in result["measures"]:
        f = d["field"]
        if "error" in d:
            print("未计算", f, d["error"])
            continue
        audit_rows = [r for r in records if r["field"] == f]
        ensure(len(audit_rows) == n and {int(r["row"]) for r in audit_rows} == set(range(1,n+1)), f+" 行号不全")
        used = {r["row"]: r["value"] for r in audit_rows if not json.loads(r["exclude"])}
        data = [r for r in clean if r["field"] == f]
        ensure(len(data) == len(used) == d["n_used"] == n-d["n_excluded"] and
               used == {r["row"]: r["value"] for r in data}, f+" 清洗表不一致")
        values = {}
        for g, s in d["summary"].items():
            v = values[g] = [float(r["value"]) for r in data if r["level"] == g]
            ensure(len(v) == s["n"] == d["flow"][g]["used"], f+" 样本量不一致")
            if v:
                mean = math.fsum(v)/len(v)
                ensure(close(mean, s["mean"]), f+" 均值不一致")
                if len(v) > 1:
                    ensure(close(math.sqrt(math.fsum((x-mean)**2 for x in v)/(len(v)-1)), s["sd"]), f+" 标准差不一致")
        if rules["pair_id"]:
            a, b = [[r["pair"] for r in data if r["level"] == g] for g in values]
            ensure(a == b and len(a) == len(set(a)), f+" 配对错位")
        test = d.get("inference") or {}
        if "figure" in d:
            ensure(d["figure"] in checksums and Path(d["figure"]).with_suffix(".svg").name in checksums, f+" 缺图")
        if not test.get("primary"):
            continue
        ensure(not d["hold"], f+" 暂停标记和推断结果冲突")
        for row in [test["primary"], *test["pairwise"]]:
            p = row["p"]
            ensure(0 <= p <= 1 and all(p <= row.get(k, p) <= 1 for k in ("p_adjusted","p_holm_endpoints")), f+" p 值错误")
            e = row["effect"]
            if e["ci"] is not None:
                ensure(e["ci"][0] <= e["ci"][1], f+" 区间反向")
            if e["name"] == "mean_difference":
                a, b = row["groups"]
                ensure(close(e["estimate"], d["summary"][a]["mean"] - d["summary"][b]["mean"]), f+" 差值方向错误")
                lo, hi = e["ci"]
                ensure(close(e["estimate"], (lo+hi)/2), f+" 区间中心错误")
                if not close(p, rules["alpha"]):
                    ensure((lo > 0 or hi < 0) == (p < rules["alpha"]), f+" 未校正检验与区间矛盾")
    print("证据核对通过", result["case_id"], "运行状态", result["status"])
    return result


def names(spec):
    if isinstance(spec, dict):
        return set(spec.keys())
    ensure(isinstance(spec, list), "无法识别字段列表，按原合同逐项核查")
    keys = set()
    for field in spec:
        if isinstance(field, dict):
            field = field.get("name") or field.get("key") or field.get("field")
        ensure(isinstance(field, str) and field.strip(), "字段名不明，需核查原合同")
        keys.add(field)
    return keys


def contract(case, output):
    obj = read(case)
    actual = read(output)
    ensure(isinstance(actual, dict) and "case_id" in actual and actual["case_id"] == obj["case_id"]
           and type(actual["case_id"]) is type(obj["case_id"]), "case_id 缺失或与输入不一致")
    spec = obj["output_contract"]
    ensure(isinstance(spec, (dict,list)), "合同为文本或未知结构，请对照原文检查")
    if isinstance(spec, dict) and "result.json" in spec:
        spec = spec["result.json"]
    schema = isinstance(spec, dict) and ("$schema" in spec or spec.get("type") == "object" and "properties" in spec)
    if schema:
        import jsonschema
        # Offline: no retrieval of any remote or file schema resources.
        def refs(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in ("$ref", "$dynamicRef", "$recursiveRef"):
                        ensure(isinstance(v, str) and v.startswith("#"), "含外部引用，请在本地核对")
                    refs(v)
            if isinstance(node, list):
                for v in node:
                    refs(v)
        refs(spec)
        jsonschema.validate(actual, spec)
        fields = names(spec.get("properties", {})) | names(spec.get("required", []))
    elif isinstance(spec, dict):
        keys = ["required_fields","required_keys","fields","properties","required"]
        sets = [names(spec[k]) for k in keys if isinstance(spec.get(k), (list, dict))]
        fields = set.union(*sets) if sets else names(spec)
    else:
        fields = names(spec)
    ensure(fields, "未能提取合同字段，请检查原文")
    ensure(fields <= actual.keys(), f"缺少顶层字段 {sorted(fields - actual.keys())}")
    print("case_id 和字段覆盖检查通过", sorted(fields), "JSON Schema 验证", schema)
    blank = [k for k in fields if actual[k] in (None, "", [], {})]
    if blank:
        print("需核实空值及其理由", sorted(blank))
    print("请继续按原任务核对嵌套语义、来源定位、异常说明、数值及交付文件。")
    return actual


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ("run", "against", "case", "result"):
        ap.add_argument("--"+opt, type=Path)
    args = ap.parse_args()
    if bool(args.case) != bool(args.result) or args.against and not args.run or not (args.run or args.case):
        ap.error("请提供 --run DIR [--against DIR] 和/或 --case FILE --result FILE")
    if args.run:
        r = audit(args.run)
        if args.against:
            b = audit(args.against)
            for key in ("case_id", "status", "quality", "measures", "crosscheck"):
                ensure(r.get(key) == b.get(key), f"复跑不一致 {key}")
            ensure(r["source"]["sha256"] == b["source"]["sha256"], "主源哈希不同")
            print("两次运行的来源哈希、质量记录和分析结果一致。")
    if args.case:
        actual = contract(args.case, args.result)
        if args.run:
            ensure(actual["case_id"] == r["case_id"], "分析记录的 case_id 与结果不一致")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(type(exc).__name__, str(exc), file=sys.stderr)
        sys.exit(1)
