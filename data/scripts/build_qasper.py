"""将 QASPER v0.3 转为论文隔离的问答子集、分章节 Markdown 和检索块。

原数据提供段落与图表说明，不含表格单元格；此处保留该边界，不补造缺失表格。
没有可匹配证据的问题仍参与问答评分，用 retrieval_eligible=false 排除检索评分。"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tarfile

from data.scripts.common import (chunk, download, normalize, parser, question, split_disjoint,
                                 split_stats, write_json, write_jsonl)

QASPER_URLS = [
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "https://qasper-dataset.s3-us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
]


def answer_category(answer: dict) -> str:
    """按不可回答、布尔、抽取和自由生成的顺序确定单份标注的答案类型。"""
    if answer["unanswerable"]:
        return "unanswerable"
    if answer.get("yes_no") is not None:
        return "boolean"
    return "extractive" if answer.get("extractive_spans") else "abstractive"


def qa_records(papers: dict) -> list[dict]:
    """按多数答案类型合并标注，保留该类的全部答案与证据，并记录类型分歧。"""
    records = []
    for paper_id, paper in sorted(papers.items()):
        for qa in paper["qas"]:
            annotations = [a["answer"] for a in qa["answers"]]
            counts = Counter(answer_category(a) for a in annotations)
            category = sorted(counts, key=lambda c: (-counts[c], c))[0]
            # 标注有分歧时按多数类型选取；保留该类型全部答案和证据。
            # 原始类别计数也写入元数据，便于核查分歧。
            selected = [a for a in annotations if answer_category(a) == category]
            answers, evidence = [], []
            for answer in selected:
                if category == "unanswerable":
                    answers.append("UNANSWERABLE")
                elif category == "boolean":
                    answers.append("yes" if answer["yes_no"] else "no")
                elif category == "extractive":
                    # 同一份标注的多个抽取跨度共同组成一个答案，不拆成互为替代的答案。
                    answers.append(", ".join(answer["extractive_spans"]))
                else:
                    answers.append(answer["free_form_answer"])
                evidence.extend(answer.get("evidence", []))
                evidence.extend(answer.get("highlighted_evidence", []))
            records.append({"qid": "qasper_" + qa["question_id"], "paper_id": paper_id,
                            "question": qa["question"], "category": category,
                            "answers": sorted(set(answers)), "evidence": sorted(set(evidence)),
                            "annotation_categories": dict(counts)})
    return records


def paper_chunks(paper_id: str, paper: dict) -> tuple[str, list[dict]]:
    """完整保留选中论文的摘要、章节段落与图表说明，输出 Markdown 和有序块。"""
    title = paper["title"]
    markdown, chunks = ["# " + title], []

    def add(path, text, kind=None, **metadata):
        """只写非空内容，并以当前块数生成连续的论文内顺序。"""
        if normalize(text):
            chunks.append(chunk(paper_id, title, path, text, len(chunks), kind, **metadata))
            markdown.append(text.strip())

    markdown.append("## Abstract")
    add("Abstract", paper.get("abstract", ""), "abstract")
    for section in paper["full_text"]:
        parts = [p.strip() for p in (section["section_name"] or "Untitled section").split(":::")]
        path = " > ".join(parts)
        markdown.append("#" * (len(parts) + 1) + " " + parts[-1])
        for idx, paragraph in enumerate(section["paragraphs"]):
            add(path, paragraph, paragraph_index=idx)
    markdown.append("## Figures and tables")
    for figure in paper.get("figures_and_tables", []):
        add("Figures and tables", figure["caption"], "caption", source_file=figure.get("file"))
    return "\n\n".join(markdown) + "\n", chunks


def match_evidence(evidence: list[str], chunks: list[dict]) -> tuple[list[str], list[str]]:
    """拆分多段证据，优先按章节约束后匹配规范化原文，返回匹配块及未匹配片段。"""
    matched, unmatched = set(), []
    for paragraph in evidence:
        # 一份证据可能跨多个段落，先按空行拆开再逐段匹配，避免把合并证据误当一个块。
        for part in paragraph.removeprefix("FLOAT SELECTED:").split("\n\n"):
            first, _, body = part.strip().partition("\n")
            heading = normalize(first.replace(" ::: ", " > "))
            # 证据可能包含章节标题；能识别时先限缩候选，减少相同文本跨节误配。
            section = [c for c in chunks if heading in (c["section_path"], c["section_path"].split(" > ")[-1])]
            candidates = section or chunks
            needle = normalize(body if section else part)
            # 只选中章节标题的证据覆盖该节全部块。
            if section and not needle:
                matched.update(c["chunk_id"] for c in section)
                continue
            if not needle:
                continue
            hits = []
            for c in candidates:
                text = normalize(c["text"])
                if needle == text or needle in text or (len(text) >= 40 and text in needle):
                    hits.append(c["chunk_id"])
            if hits:
                matched.update(hits)
            else:
                unmatched.append(part)
    return sorted(matched), unmatched


def build(raw_dir: Path, output_dir: Path, seed=42, eval_size=180, dev_size=30) -> dict:
    """读取官方带答案开发版，按论文隔离抽样，导出完整论文与对齐的金标准证据。"""
    raw, out = raw_dir / "qasper", output_dir / "qasper"
    archive = download(QASPER_URLS, raw / "qasper-train-dev-v0.3.tgz")
    with tarfile.open(archive) as source:
        # 官方开发版公开答案；选中论文保留全文，而非只保留证据段落。
        papers = json.load(source.extractfile("qasper-dev-v0.3.json"))
    records = qa_records(papers)
    evaluation, dev = split_disjoint(records, eval_size, dev_size, seed,
                                     lambda r: r["paper_id"], lambda r: r["category"])
    selected = sorted({r["paper_id"] for r in evaluation + dev})
    chunks, by_paper = [], {}
    md_dir = out / "papers_md"
    md_dir.mkdir(parents=True, exist_ok=True)
    for paper_id in selected:
        markdown, paper_records = paper_chunks(paper_id, papers[paper_id])
        (md_dir / f"{paper_id}.md").write_text(markdown, encoding="utf-8")
        chunks.extend(paper_records)
        by_paper[paper_id] = paper_records

    def convert(rows, split):
        """把选中问题转为统一契约，区分不可回答与缺少可检索证据的情况。"""
        result = []
        for record in rows:
            ids, unmatched = match_evidence(record["evidence"], by_paper[record["paper_id"]])
            unanswerable = record["category"] == "unanswerable"
            result.append(question(record["qid"], "qasper", split, record["question"], record["answers"],
                                   record["category"], unanswerable,
                                   docs=[] if unanswerable else [record["paper_id"]],
                                   chunks=[] if unanswerable else ids,
                                   paper_id=record["paper_id"], source_split="official_dev",
                                   evidence=record["evidence"], unmatched_evidence=unmatched,
                                   retrieval_eligible=bool(ids) and not unanswerable,
                                   annotation_categories=record["annotation_categories"]))
        return result
    evaluation, dev = convert(evaluation, f"eval_{eval_size}"), convert(dev, f"dev_{dev_size}")
    write_jsonl(out / f"eval_{eval_size}.jsonl", evaluation)
    write_jsonl(out / f"dev_{dev_size}.jsonl", dev)
    write_jsonl(out / "chunks.jsonl", chunks)
    write_jsonl(out / "flattened_chunks.jsonl", chunks)
    answerable = [r for r in evaluation + dev if not r["is_unanswerable"]]
    stats = split_stats(evaluation, dev, "paper_id") | {
        "papers": len(selected), "chunks": len(chunks), "flattened_chunks": len(chunks),
        "answerable_questions_with_gold_chunks": sum(bool(r["gold_chunk_ids"]) for r in answerable),
        "answerable_questions": len(answerable),
        "answerable_questions_without_source_evidence": sum(not r["metadata"]["evidence"] for r in answerable),
        "unmatched_evidence_spans": sum(len(r["metadata"]["unmatched_evidence"]) for r in evaluation + dev),
        "api_spend_rmb": 0.0,
    }
    write_json(out / "stats.json", stats)
    return stats


def main():
    """解析目录与种子参数，运行 QASPER 构建并打印统计。"""
    args = parser(__doc__).parse_args()
    print(json.dumps(build(args.raw_dir, args.output_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
