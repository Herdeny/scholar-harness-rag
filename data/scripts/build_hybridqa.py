"""Build the official HybridQA dev subset and normalized WikiTables corpus.

The official development release has public answers and traced evidence. Its
table-disjoint subsets serve as the local eval/dev splits; no test answers are
invented. Raw GitHub files avoid downloading the full multi-GB table archive.
"""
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
    if isinstance(cell, (tuple, list)):
        return str(cell[0]), list(cell[1]) if len(cell) > 1 else []
    return str(cell), []


def column_names(headers: list) -> list[str]:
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
        used.update((name, name + "_num", name + "_raw"))
    return names


def create_schema(db: sqlite3.Connection) -> None:
    db.executescript("""
    CREATE TABLE tables_meta(table_id TEXT PRIMARY KEY, sql_table_name TEXT UNIQUE,
      title TEXT, section_title TEXT, intro TEXT, headers_json TEXT, row_count INTEGER);
    CREATE TABLE table_cells(table_id TEXT, sql_table_name TEXT, row_idx INTEGER,
      col_name TEXT, cell_text TEXT, cell_num REAL, linked_doc_ids_json TEXT);
    CREATE INDEX table_cells_lookup ON table_cells(table_id, col_name);
    """)


def insert_table(db: sqlite3.Connection, table_id: str, table: dict) -> str:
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
    def clean(cell):
        return normalize(cell_parts(cell)[0]).replace("|", "\\|")
    headers = [clean(h) for h in table["header"]]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in table["data"]:
        lines.append("| " + " | ".join(clean(c) for c in row[:len(headers)]) + " |")
    return "\n".join(lines)


def reasoning_bucket(record):
    nodes = record.get("answer-node", [])
    source = "+".join(sorted({n[-1] for n in nodes})) or "unknown"
    length = "short" if len(record["question"].split()) < 20 else "long"
    return source + ":" + length


def build(raw_dir: Path, output_dir: Path, seed=42, eval_size=300, dev_size=50) -> dict:
    raw, out = raw_dir / "hybridqa", output_dir / "hybridqa"
    out.mkdir(parents=True, exist_ok=True)
    source_path = download(f"{HYBRID}/released_data/dev.traced.json", raw / "dev.traced.json")
    records = read_json(source_path)
    for record in records:
        record["qid"] = "hybridqa_" + record["question_id"]
    evaluation, dev = split_disjoint(records, eval_size, dev_size, seed,
                                     lambda r: r["table_id"], reasoning_bucket)
    chosen_ids = {r["table_id"] for r in evaluation + dev}
    # Ten real distractor tables from the same source pool, never synthetic data.
    distractors = sorted({r["table_id"] for r in records} - chosen_ids,
                         key=lambda t: stable_id(f"{seed}:{t}"))[:10]
    table_ids = sorted(chosen_ids | set(distractors))

    def fetch(table_id):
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
            # request_tok already contains all Wikipedia entity passages for this table.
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
    args = parser(__doc__).parse_args()
    print(json.dumps(build(args.raw_dir, args.output_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
