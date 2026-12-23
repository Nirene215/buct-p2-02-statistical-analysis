"""Lossless file intake, static read-only SQLite, and cross-source checks."""
import csv
import hashlib
import io
import json
import math
import sqlite3
import time
from collections import Counter
from contextlib import closing
from decimal import Decimal, InvalidOperation
from itertools import islice
from pathlib import Path


class SourceError(ValueError):
    def __init__(self, evidence, message, status="failed"):
        super().__init__(message)
        self.evidence = {**evidence, "status": status, "error": message}


def _columns(names):
    if not isinstance(names, (list, tuple)) or not names or not all(
        isinstance(name, str) and name.strip() for name in names
    ) or len(set(names)) != len(names):
        raise ValueError("需要非空、无重名的列名。请明确 columns 或为 SQL 结果列起别名")
    return list(names)


def _validate_spec(spec, fmt):
    allowed = {"path", "format"}
    if fmt == "sqlite":
        allowed.update(("table", "query", "params"))
        if "params" in spec and ("query" not in spec or not isinstance(spec["params"], (list, dict))):
            raise ValueError("params 只能是 query 的数组或命名参数对象")
    else:
        allowed.add("encoding")
        if fmt in ("csv", "tsv"):
            allowed.update(("delimiter", "header", "columns"))
    if set(spec) - allowed:
        raise ValueError(f"{fmt} 数据源不支持以下配置 {sorted(set(spec)-allowed)}")


def _delimited(stream, spec, ev, inspect):
    delimiter = spec.get("delimiter", "\t" if ev["format"] == "tsv" else ",")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter 应为单个分隔字符")
    reader = csv.reader(stream, delimiter=delimiter, strict=True)
    ev["delimiter"] = delimiter
    if inspect:
        ev["preview"] = list(islice(reader, 4))
        return
    header = ev["header"] = spec.get("header", True)
    if not isinstance(header, bool):
        raise ValueError("header 必须为布尔值")
    fields = _columns(spec["columns"]) if "columns" in spec else None
    if not header and not fields:
        raise ValueError("无表头数据须根据字段字典指定 columns")
    blanks = ev["blank_lines"] = []
    rows = []
    try:
        for record in reader:
            if not record:
                blanks.append(reader.line_num)
                continue
            is_header = header and "raw_header" not in ev
            if is_header:
                ev["raw_header"] = record
                if fields is None:
                    fields = _columns(record)
            if len(record) != len(fields):
                raise ValueError(f"截至行 {reader.line_num} 的记录有 {len(record)} 列，预期 {len(fields)} 列")
            if not is_header:
                rows.append(dict(zip(fields, record)))
    except csv.Error as exc:
        raise ValueError(f"CSV 解析至行 {reader.line_num} 失败，{exc}") from exc
    ev["columns"] = _columns(fields) if fields is not None else []
    return rows


def _objects(stream, ev):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("JSON 对象含重复键")
        return obj

    if ev["format"] == "json":
        rows = json.load(stream, object_pairs_hook=unique)
    else:
        rows = [json.loads(line, object_pairs_hook=unique) for line in stream if line.strip()]
    if rows==[]:
        ev["columns"]=[]
        return []
    if not isinstance(rows, list) or not isinstance(rows[0], dict):
        raise ValueError("需要记录对象数组或每行一个记录对象")
    ev["columns"] = _columns(list(rows[0]))
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.keys() != rows[0].keys():
            raise ValueError(f"第 {i} 条记录字段不一致，请先定义缺字段规则")
    return rows


def _quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def _storage(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("非有限数值无法写入严格 JSON，请保留原始文本并明确缺失规则")
    kinds = {type(None): "null", bool: "boolean", int: "integer", float: "real", str: "text"}
    if type(value) not in kinds:
        raise ValueError("不支持 BLOB 或嵌套数据，请先明确投影字段")
    return kinds[type(value)]


def _allow_read(action, arg1, arg2, db, trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, getattr(sqlite3, "SQLITE_RECURSIVE", 33)):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2.lower() not in ("load_extension", "writefile", "readfile"):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _database(path, spec, ev, inspect):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        ev["sqlite_version"] = sqlite3.sqlite_version
        schema = ev["schema"] = []
        # Bound recursive or accidentally Cartesian queries, including views.
        deadline = time.monotonic() + 30
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        for name, kind in db.execute(
            "SELECT name,type FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT GLOB 'sqlite_*' ORDER BY name"
        ):
            item = {"name": name, "type": kind}
            schema.append(item)
            table = _quote(name)
            try:
                keys = ("cid", "name", "declared_type", "notnull", "default", "pk", "hidden")
                item["columns"] = [dict(zip(keys, r)) for r in db.execute(f"PRAGMA table_xinfo({table})")]
                item["row_count"] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                if inspect:
                    item["preview"] = [[v if isinstance(v, (str, int, type(None))) or
                                         (isinstance(v, float) and math.isfinite(v)) else repr(type(v))
                                         for v in row] for row in db.execute(f"SELECT * FROM {table} LIMIT 3")]
            except sqlite3.Error as exc:
                item["error"] = str(exc)
        if inspect:
            return
        names = [item["name"] for item in schema]
        if "table" in spec and "query" in spec:
            raise SourceError(ev, "table 与 query 只能指定一个", "ambiguous")
        if "query" not in spec:
            name = spec.get("table", names[0] if len(names) == 1 else None)
            if name not in names:
                raise SourceError(ev, "无法唯一定位数据表，请核对 table 或显式提供 query", "ambiguous")
            ev["query"] = f"SELECT * FROM {_quote(name)}"
        db.set_authorizer(_allow_read)
        with closing(db.execute(ev["query"], ev.get("params", []))) as cur:
            if not cur.description:
                raise ValueError("SQL 没有返回结果列")
            fields = ev["columns"] = _columns([d[0] for d in cur.description])
            return [dict(zip(fields, row)) for row in cur]


def _read(spec, base, out, inspect):
    if not isinstance(spec, dict):
        raise SourceError({}, "数据源配置必须是对象")
    ev = {"path": str(spec.get("path") or "")}
    try:
        if not ev["path"]:
            raise SourceError(ev, "未提供 path", "missing")
        path = (Path(base) / ev["path"]).resolve()
        ev["path"] = str(path)
        for key in ("table", "query", "params"):
            if key in spec:
                ev[key] = spec[key]
        if not path.is_file():
            raise SourceError(ev, f"找不到输入文件 {path}", "missing")
        data = path.read_bytes()
        ev["sha256"] = hashlib.sha256(data).hexdigest()
        ev["bytes"] = len(data)
        sqlite = data.startswith(b"SQLite format 3\x00")
        ext = path.suffix.lower().lstrip(".")
        default = "sqlite" if sqlite or ext in ("sqlite", "db", "sqlite3") else (
            ext if ext in ("tsv", "json", "jsonl") else "csv"
        )
        fmt = ev["format"] = spec.get("format", default)
        if fmt not in ("csv", "tsv", "json", "jsonl", "sqlite"):
            raise ValueError(f"不支持的格式 {fmt}")
        _validate_spec(spec, fmt)
        if fmt == "sqlite":
            if not sqlite:
                raise ValueError("SQLite 文件头缺失或损坏")
            for suffix in ("-wal", "-journal"):
                sidecar = Path(str(path) + suffix)
                if sidecar.exists() and sidecar.stat().st_size:
                    raise SourceError(ev, f"检测到 {suffix}，请提供合并日志后的静态快照", "ambiguous")
        if out is not None:
            target = Path(out) / "sources" / f"{ev['sha256']}.{fmt}"
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open("xb") as file:
                    file.write(data)
            except FileExistsError:
                if target.is_symlink() or target.read_bytes() != data:
                    raise ValueError("已有同名快照且无法确认一致性，请使用新输出目录")
            ev["snapshot"] = target.relative_to(out).as_posix()
            path = target.resolve()
        if fmt == "sqlite":
            rows = _database(path, spec, ev, inspect)
        else:
            encoding = ev["encoding"] = spec.get("encoding", "utf-8-sig")
            stream = io.StringIO(data.decode(encoding), newline="")
            if fmt in ("csv", "tsv"):
                rows = _delimited(stream, spec, ev, inspect)
            else:
                rows = _objects(stream, ev)
        if rows is not None:
            ev["row_count"] = len(rows)
            ev["types"] = {key: dict(Counter(_storage(r[key]) for r in rows)) for key in ev["columns"]}
            ev["preview"] = rows[:3]
        ev["status"] = "ok"
        return rows, ev
    except SourceError:
        raise
    except (OSError, ValueError, TypeError, LookupError, OverflowError, csv.Error, sqlite3.Error) as exc:
        raise SourceError(ev, f"{type(exc).__name__}: {exc}") from exc


def inspect_source(path):
    """Return a raw preview or table catalog. Do not infer a header or analysis grain."""
    return _read({"path": path}, Path.cwd(), None, True)[1]


def load_source(spec, base, out):
    """Return (uncoerced rows, JSON evidence). SourceError.evidence records failures."""
    return _read(spec, base, out, False)


def compare_rows(left, right, *, mapping=None, numeric=()):
    """Compare row multisets. Only explicitly declared numeric columns coerce."""
    if not left or not right:
        return {"match": False, "error": "至少一侧没有记录，无法核验字段与内容"}
    if mapping is None:
        if left[0].keys() != right[0].keys():
            return {"match": False, "error": "两侧字段不同，需要显式 mapping"}
        mapping = {key: key for key in left[0]}
    if (not isinstance(mapping, dict) or not isinstance(numeric, (list, tuple)) or
            not mapping or len(set(mapping.values())) != len(mapping) or
            not set(mapping) <= left[0].keys() or not set(mapping.values()) <= right[0].keys()
            or not set(numeric) <= set(mapping)):
        raise ValueError("核对 mapping 及 numeric 字段，列映射须为一对一")
    unparsed = Counter()

    def token(value, field):
        if value is None:
            return None
        if field in numeric:
            try:
                number = Decimal(str(value))
                if number.is_finite():
                    return number
            except InvalidOperation:
                pass
            unparsed[field] += 1
        return str(value)

    def index(rows, columns):
        return [tuple(token(r[col], key) for key, col in zip(mapping, columns)) for r in rows]

    def examples(keys, excess):
        # Equal records are interchangeable. Cite representative row positions only.
        selected, seen = [], set()
        for i, key in enumerate(keys, 1):
            if key in excess and key not in seen:
                selected.append(i)
                seen.add(key)
                if len(selected) >= 3:
                    break
        return selected

    left_keys, right_keys = index(left, mapping), index(right, mapping.values())
    a, b = Counter(left_keys), Counter(right_keys)
    extra_a, extra_b = a - b, b - a
    return {"match": a == b, "mapping": mapping, "numeric": list(numeric),
            "left_only": sum(extra_a.values()), "right_only": sum(extra_b.values()),
            "left_examples": examples(left_keys, extra_a), "right_examples": examples(right_keys, extra_b),
            "numeric_text_fallback": dict(unparsed)}
