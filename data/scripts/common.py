"""数据构建公用函数：统一记录契约、缓存下载与固定种子的组间隔离抽样。

用 python -m data.scripts.build_all_m1_data 运行构建流程；只下载公开源数据，不调用模型 API。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import time
from typing import Callable

import requests

SECTION_TYPES = {"abstract", "introduction", "method", "experiment", "table",
                 "caption", "related_work", "conclusion", "passage", "other"}
CHUNK_KEYS = {"chunk_id", "paper_id", "title", "section_path", "section_type",
              "chunk_index", "text", "table_id", "metadata"}
QUESTION_KEYS = {"qid", "dataset", "split", "question", "gold_answers", "answer_type",
                 "is_unanswerable", "gold_doc_ids", "gold_chunk_ids", "gold_table_ids",
                 "gold_sql", "metadata"}


def normalize(text: str) -> str:
    """将连续空白压成单个空格，供字段清洗与证据匹配复用。"""
    return re.sub(r"\s+", " ", str(text)).strip()


def stable_id(text: str) -> str:
    """取文本 SHA256 的前 16 位，生成跨运行稳定的短标识符。"""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_json(path: Path, value) -> None:
    """先写同目录临时文件再替换目标，避免中断留下半个 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path: Path):
    """以 UTF-8 读取并解析一个 JSON 文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records) -> None:
    """逐条校验契约后写临时 JSONL，全部成功才替换目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for record in records:
            validate_record(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    """逐行解析非空 JSONL 记录，供构建验证与统计复用。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_record(record: dict) -> None:
    """区分文档块与评测问题，校验字段集合、基本类型及不可回答的统一标记。"""
    keys = QUESTION_KEYS if "qid" in record else CHUNK_KEYS
    if set(record) != keys:
        raise ValueError(f"Contract mismatch: missing={keys - set(record)}, extra={set(record) - keys}")
    if not isinstance(record["metadata"], dict):
        raise ValueError("metadata must be an object")
    if keys == CHUNK_KEYS:
        if record["section_type"] not in SECTION_TYPES or not record["text"].strip():
            raise ValueError("Invalid section type or empty chunk")
        if not isinstance(record["chunk_index"], int) or record["chunk_index"] < 0:
            raise ValueError("Invalid chunk index")
        if not all(isinstance(record[k], str) for k in ("chunk_id", "paper_id", "title", "section_path", "text")):
            raise ValueError("Invalid chunk field type")
        if record["table_id"] is not None and not isinstance(record["table_id"], str):
            raise ValueError("table_id must be a string or null")
    else:
        if not all(isinstance(record[k], str) for k in ("qid", "dataset", "split", "question", "answer_type")):
            raise ValueError("Invalid question field type")
        if record["gold_sql"] is not None and not isinstance(record["gold_sql"], str):
            raise ValueError("gold_sql must be a string or null")
        for key in ("gold_answers", "gold_doc_ids", "gold_chunk_ids", "gold_table_ids"):
            if not isinstance(record[key], list) or not all(isinstance(x, str) for x in record[key]):
                raise ValueError(f"{key} must be a list of strings")
        if not record["gold_answers"] or not isinstance(record["is_unanswerable"], bool):
            raise ValueError("Invalid answer contract")
        if record["is_unanswerable"] and record["gold_answers"] != ["UNANSWERABLE"]:
            raise ValueError("Unanswerable question must have the canonical sentinel")


def chunk(paper_id: str, title: str, section_path: str, text: str, index: int,
          section_type: str | None = None, table_id: str | None = None, **metadata) -> dict:
    """按论文和块顺序生成稳定 chunk_id，并补齐章节类型、表关联及来源元数据。"""
    return dict(chunk_id=f"{paper_id}#c{index:04d}", paper_id=paper_id, title=title,
                section_path=section_path, section_type=section_type or classify_section(section_path),
                chunk_index=index, text=text.strip(), table_id=table_id, metadata=metadata)


def question(qid: str, dataset: str, split: str, text: str, answers: list[str],
             answer_type="extractive", unanswerable=False, docs=None, chunks=None,
             tables=None, sql=None, **metadata) -> dict:
    """构造统一问题记录；不可回答题的金标准固定为 UNANSWERABLE。"""
    return dict(qid=qid, dataset=dataset, split=split, question=text,
                gold_answers=["UNANSWERABLE"] if unanswerable else answers,
                answer_type=answer_type, is_unanswerable=unanswerable,
                gold_doc_ids=docs or [], gold_chunk_ids=chunks or [], gold_table_ids=tables or [],
                gold_sql=sql, metadata=metadata)


def classify_section(path: str) -> str:
    """根据章节路径中的常见关键词归类；没有匹配时归为 other。"""
    path = path.lower()
    for pattern, kind in [("abstract", "abstract"), ("introduc", "introduction"),
                          ("related|background", "related_work"), ("conclu|limitation", "conclusion"),
                          ("experiment|evaluat|result|ablation", "experiment"),
                          ("method|approach|framework|train|architecture|algorithm|inference|generation|self-rag|hipporag|raptor|corrective retrieval", "method")]:
        if re.search(pattern, path):
            return kind
    return "other"


def download(urls: str | list[str], path: Path, *, timeout=45, retries=2, delay=0.0) -> Path:
    """优先复用已有下载，失败时按顺序重试公开镜像；完整写入后记录来源与校验和。"""
    if path.exists() and path.stat().st_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in [urls] if isinstance(urls, str) else urls:
        for attempt in range(retries):
            try:
                if delay:
                    time.sleep(delay)
                response = requests.get(url, timeout=timeout,
                                        headers={"User-Agent": "scholar-harness-rag/0.1 (public research corpus)"})
                response.raise_for_status()
                if not response.content:
                    raise ValueError("empty download")
                temp = path.with_suffix(path.suffix + ".part")
                temp.write_bytes(response.content)
                temp.replace(path)
                write_json(path.with_suffix(path.suffix + ".source.json"), {
                    "url": url, "sha256": hashlib.sha256(response.content).hexdigest(),
                    "bytes": len(response.content),
                })
                return path
            except (requests.RequestException, ValueError) as error:
                errors.append(f"{url}: {error}")
                if attempt + 1 < retries:
                    time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("Download failed: " + "; ".join(errors))


def stratified_sample(records: list[dict], count: int, seed: int,
                      stratum: Callable[[dict], str]) -> list[dict]:
    """按分层比例与当前配额差逐个分配名额；数量允许时每个稀有层至少保留一题。

    先排序再用独立固定种子打乱，使结果不受输入顺序与全局随机状态影响。"""
    if count > len(records):
        raise ValueError(f"Need {count} records, only {len(records)} available")
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for record in sorted(records, key=lambda r: str(r.get("qid", r.get("question_id", "")))):
        buckets[str(stratum(record))].append(record)
    names = sorted(buckets)
    for name in names:
        rng.shuffle(buckets[name])
    allocations = {name: 0 for name in names}
    # 样本足够时先给每层一席，再按比例缺口补齐，兼顾稀有类型。
    if count >= len(names):
        allocations = {name: 1 for name in names}
    while sum(allocations.values()) < count:
        choices = [n for n in names if allocations[n] < len(buckets[n])]
        # 优先补当前离目标比例最远的层；同分用层名打破平局，结果稳定。
        name = max(choices, key=lambda n: (count * len(buckets[n]) / len(records) - allocations[n], n))
        allocations[name] += 1
    sample = [r for name in names for r in buckets[name][:allocations[name]]]
    rng.shuffle(sample)
    return sample


def split_disjoint(records: list[dict], eval_size: int, dev_size: int, seed: int,
                   group: Callable[[dict], str], stratum: Callable[[dict], str]):
    """先抽开发题，再从评测池排除其整篇论文或整张表，避免同源组泄漏。

    两次分层抽样分别使用 seed 和 seed+1，并同时断言题目 ID 与组 ID 无交集。"""
    if len({r["qid"] for r in records}) != len(records):
        raise ValueError("Duplicate source question identifiers")
    dev = stratified_sample(records, dev_size, seed, stratum)
    dev_groups = {group(r) for r in dev}
    # 排除开发集涉及的整个来源组，而不仅仅是已抽中的问题 ID。
    evaluation = stratified_sample([r for r in records if group(r) not in dev_groups],
                                   eval_size, seed + 1, stratum)
    assert not ({r["qid"] for r in dev} & {r["qid"] for r in evaluation})
    assert not (dev_groups & {group(r) for r in evaluation})
    return evaluation, dev


def split_stats(evaluation, dev, group_key: str) -> dict:
    """统计题数、答案类型及题目/来源组交集，确认开发集和评测集严格隔离。"""
    result = {
        "eval_questions": len(evaluation), "dev_questions": len(dev),
        "qid_overlap": len({r["qid"] for r in evaluation} & {r["qid"] for r in dev}),
        "group_overlap": len({r["metadata"][group_key] for r in evaluation}
                             & {r["metadata"][group_key] for r in dev}),
        "eval_answer_types": dict(Counter(r["answer_type"] for r in evaluation)),
        "dev_answer_types": dict(Counter(r["answer_type"] for r in dev)),
    }
    assert result["qid_overlap"] == result["group_overlap"] == 0, result
    return result


def sqlite_counts(path: Path) -> dict:
    """逐表统计 SQLite 行数，写入数据验收摘要。"""
    with sqlite3.connect(path) as connection:
        return {name: connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")}


def parser(description: str) -> argparse.ArgumentParser:
    """提供所有数据构建脚本共用的原始目录、输出目录与随机种子参数。"""
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    cli.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    cli.add_argument("--seed", type=int, default=42)
    return cli


def numeric_value(value: str) -> float | int | None:
    """清除脚注等附属符号，仅解析完整数值或百分数；有歧义的单元格返回 None。"""
    text = normalize(value).replace(",", "").replace("−", "-")
    text = re.sub(r"\[[^]]*\]", "", text).strip()
    text = re.sub(r"[†‡*]+$", "", text).strip()
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", text):
        return None
    # 百分数保留百分点数值：50% 解析为 50，单位由来源与指标字段另行说明。
    number = float(text.rstrip("%"))
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number
