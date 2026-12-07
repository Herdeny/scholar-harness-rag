"""将官方 HybridQA 开发数据转为表格隔离的问答子集、SQLite 表和关联段落。

官方开发版含公开答案与证据节点；本地 eval/dev 都从此版抽取，不编造测试答案。
只下载选中表格及段落的 GitHub 文件，避免下载多 GB 的完整归档。"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote

from data.scripts.common import (chunk, download, normalize, numeric_value, parser, question,
                                 read_json, split_disjoint, split_stats, sqlite_counts,
                                 stable_id, write_json, write_jsonl)

HYBRID = "https://raw.githubusercontent.com/wenhuchen/HybridQA/master"
WIKI = "https://raw.githubusercontent.com/wenhuchen/WikiTables-WithLinks/master"


def cell_parts(cell):
    """兼容普通字符串与“文本、链接列表”单元格结构，统一返回二元组。"""
    if isinstance(cell, (tuple, list)):
        return str(cell[0]), list(cell[1]) if len(cell) > 1 else []
    return str(cell), []


def column_names(headers: list) -> list[str]:
    """把表头转为稳定 SQL 列名，同时避开主键及派生 _raw/_num 列名冲突。"""
    used = {"row_idx"}
    names = []
    for idx, header in enumerate(headers):
        name = re.sub(r"[^a-z0-9]+", "_", cell_parts(header)[0].lower()).strip("_") or f"col_{idx}"
        if name[0].isdigit():
            name = "col_" + name
        base = name
        suffix = 2
        while name in used or name + "_num" in used or name + "_raw" in used:
            name = f"{base}_{suffix}"
            suffix += 1
        names.append(name)
        # 预留派生列名，防止后续原表头恰好与数值列或原文列撞名。
        used.update((name, name + "_num", name + "_raw"))
    return names


def create_schema(db: sqlite3.Connection) -> None:
    """创建表目录与逐单元格索引，保留表名、原文、数值和链接证据。"""
    db.executescript("""
    CREATE TABLE tables_meta(table_id TEXT PRIMARY KEY, sql_table_name TEXT UNIQUE,
      title TEXT, section_title TEXT, intro TEXT, headers_json TEXT, row_count INTEGER);
    CREATE TABLE table_cells(table_id TEXT, sql_table_name TEXT, row_idx INTEGER,
      col_name TEXT, cell_text TEXT, cell_num REAL, linked_doc_ids_json TEXT);
    CREATE INDEX table_cells_lookup ON table_cells(table_id, col_name);
    """)


def insert_table(db: sqlite3.Connection, table_id: str, table: dict) -> str:
    """创建每张维基表的实体表；同时保留推断类型值、原文和可解析数值三列。

    非空单元格中至少 80% 可解析为数值才采用数值主列，原始文本始终保留供核查。"""
    headers, rows = table["header"], table["data"]
    names = column_names(headers)
    sql_name = "tbl_" + stable_id(table_id)
    types = []
    for col in range(len(headers)):
        texts = [cell_parts(row[col])[0] for row in rows if col < len(row)]
        nonempty = [t for t in texts if t.strip() not in ("", "-", "—", "N/A")]
        numbers = [numeric_value(t) for t in nonempty]
        valid = [v for v in numbers if v is not None]
        numeric = bool(nonempty) and len(valid) / len(nonempty) >= 0.8
        types.append(("INTEGER" if all(isinstance(v, int) for v in valid) else "REAL") if numeric else "TEXT")
    columns = ["row_idx INTEGER PRIMARY KEY"]
    for name, kind in zip(names, types):
        columns.extend((f'"{name}" {kind}', f'"{name}_raw" TEXT', f'"{name}_num" REAL'))
    db.execute(f'CREATE TABLE "{sql_name}" ({", ".join(columns)})')
    for row_idx, row in enumerate(rows):
        values = [row_idx]
        for col, (name, kind) in enumerate(zip(names, types)):
            text, links = cell_parts(row[col]) if col < len(row) else ("", [])
            num = numeric_value(text)
            values.extend((num if kind != "TEXT" else text, text, num))
            db.execute("INSERT INTO table_cells VALUES (?,?,?,?,?,?,?)",
                       (table_id, sql_name, row_idx, name, text, num, json.dumps(links)))
        db.execute(f'INSERT INTO "{sql_name}" VALUES ({",".join("?" for _ in values)})', values)
    db.execute("INSERT INTO tables_meta VALUES (?,?,?,?,?,?,?)", (
        table_id, sql_name, table.get("title", ""), table.get("section_title", ""),
        table.get("intro", ""), json.dumps([cell_parts(h)[0] for h in headers]), len(rows)))
    return sql_name


def table_markdown(table: dict) -> str:
    """将原表拍平成 Markdown，供 B1 把表格与段落一起做向量检索。"""
    def clean(cell):
        """规范单元格空白并转义竖线，避免破坏 Markdown 表格列界。"""
        return normalize(cell_parts(cell)[0]).replace("|", "\\|")
    headers = [clean(h) for h in table["header"]]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in table["data"]:
        lines.append("| " + " | ".join(clean(c) for c in row[:len(headers)]) + " |")
    return "\n".join(lines)


def reasoning_bucket(record):
    """按答案来源节点类型与问题长短分层，兼顾跨源推理和题目长度。"""
    nodes = record.get("answer-node", [])
    source = "+".join(sorted({n[-1] for n in nodes})) or "unknown"
    length = "short" if len(record["question"].split()) < 20 else "long"
    return source + ":" + length


def build(raw_dir: Path, output_dir: Path, seed=42, eval_size=300, dev_size=50) -> dict:
    """固定种子按表隔离抽题，下载原表/段落，构建 SQLite、证据映射与两种文档语料。"""
    raw, out = raw_dir / "hybridqa", output_dir / "hybridqa"
    out.mkdir(parents=True, exist_ok=True)
    source_path = download(f"{HYBRID}/released_data/dev.traced.json", raw / "dev.traced.json")
    records = read_json(source_path)
    for record in records:
        record["qid"] = "hybridqa_" + record["question_id"]
    evaluation, dev = split_disjoint(records, eval_size, dev_size, seed,
                                     lambda r: r["table_id"], reasoning_bucket)
    chosen_ids = {r["table_id"] for r in evaluation + dev}
    # 从同一官方池再取十张真实干扰表，用种子摘要稳定选择，不构造假表。
    distractors = sorted({r["table_id"] for r in records} - chosen_ids,
                         key=lambda t: stable_id(f"{seed}:{t}"))[:10]
    table_ids = sorted(chosen_ids | set(distractors))

    def fetch(table_id):
        """下载指定表的结构与关联维基段落包；已有文件直接命中本地缓存。"""
        encoded = quote(table_id, safe="")
        table = read_json(download(f"{WIKI}/tables_tok/{encoded}.json", raw / "tables_tok" / f"{table_id}.json"))
        passages = read_json(download(f"{WIKI}/request_tok/{encoded}.json", raw / "request_tok" / f"{table_id}.json"))
        return table_id, table, passages

    print(f"HybridQA: fetching {len(table_ids)} tables and passage bundles", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        bundles = list(pool.map(fetch, table_ids))
    db_path = out / "hybridqa.sqlite"
    db_path.unlink(missing_ok=True)
    chunks, flat, evidence = [], [], {}
    doc_indices = Counter()
    with sqlite3.connect(db_path) as db:
        create_schema(db)
        for table_id, table, passages in bundles:
            insert_table(db, table_id, table)
            # request_tok 已包含该表关联的维基实体段落，按原文入库并关联表 ID。
            for doc_id, text in sorted(passages.items()):
                if not text or not normalize(text):
                    continue
                c = chunk(doc_id, doc_id.removeprefix("/wiki/").replace("_", " "),
                          "Wikipedia passage", normalize(text), doc_indices[doc_id], "passage", table_id,
                          source="WikiTables-WithLinks/request_tok")
                doc_indices[doc_id] += 1
                chunks.append(c)
                evidence[table_id, doc_id] = c["chunk_id"]
            flat.append(chunk(table_id, table.get("title", table_id), table.get("section_title", "Table"),
                              table_markdown(table), 0, "table", table_id))
    flat = chunks + flat

    def convert(rows, split):
        """把官方答案节点映射到真实段落块，保留原始标注与表 ID 供审计。"""
        result = []
        for record in rows:
            nodes = record.get("answer-node", [])
            docs = sorted({n[2] for n in nodes if len(n) >= 4 and n[-1] == "passage"
                           and (record["table_id"], n[2]) in evidence})
            result.append(question(record["qid"], "hybridqa", split, record["question"],
                                   [record["answer-text"]], docs=docs,
                                   chunks=[evidence[record["table_id"], d] for d in docs], tables=[record["table_id"]],
                                   table_id=record["table_id"], source_split="official_dev",
                                   source_qid=record["question_id"], answer_nodes=nodes,
                                   stratum=reasoning_bucket(record)))
        return result
    evaluation, dev = convert(evaluation, f"eval_{eval_size}"), convert(dev, "dev_tune")
    write_jsonl(out / f"eval_{eval_size}.jsonl", evaluation)
    write_jsonl(out / "dev_tune.jsonl", dev)
    write_jsonl(out / "chunks.jsonl", chunks)
    write_jsonl(out / "flattened_chunks.jsonl", flat)
    stats = split_stats(evaluation, dev, "table_id") | {
        "chunks": len(chunks), "flattened_chunks": len(flat), "tables": len(bundles),
        "distractor_tables": len(distractors), "sqlite_rows": sqlite_counts(db_path), "api_spend_rmb": 0.0,
    }
    write_json(out / "stats.json", stats)
    return stats


def main():
    """解析通用目录与种子参数，运行构建并输出统计。"""
    args = parser(__doc__).parse_args()
    print(json.dumps(build(args.raw_dir, args.output_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
