"""从现有 Scholar-Bench 确定性构造 M3 三类边界集，不下载数据、不调用模型。

多轮集按轮输出 EvalQuestion，历史中的省略实体另存 resolved_question；冲突集
把受控改写与原文锚点分开保存，绝不修改底库；拒答集逐题保存查无记录的 SQL。
运行：python -m data.scripts.build_m3_boundary_sets --data-dir <语料目录> --seed 42。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3


SHARED_DATA = Path("/home/wzh/scholar-harness-rag/data/processed/scholar_bench")


def literal(value: str) -> str:
    """仅用于可信底库字段的 SQL 字面量，保留标题、模型名中的单引号。"""
    return "'" + value.replace("'", "''") + "'"


def sql_answers(db: sqlite3.Connection, sql: str) -> list[str]:
    """沿用底座既有约定：每行一个字符串、竖线分列，NULL 保留显式标记。"""
    return [" | ".join("NULL" if v is None else str(v) for v in row) for row in db.execute(sql)]


def question(qid, split, text, answers, *, sql=None, chunks=(), metadata=None,
             answer_type="extractive", unanswerable=False):
    """每轮都是完整交换记录；文档、块与表引用从真实块推导，避免手填错位。"""
    return dict(qid=qid, dataset="scholar_bench_conflict" if split == "conflict_30"
                else "scholar_bench", split=split, question=text, gold_answers=answers,
                answer_type=answer_type, is_unanswerable=unanswerable,
                gold_doc_ids=sorted({c["paper_id"] for c in chunks}),
                gold_chunk_ids=sorted({c["chunk_id"] for c in chunks}),
                gold_table_ids=sorted({c["table_id"] for c in chunks if c.get("table_id")}),
                gold_sql=sql, metadata=metadata or {})


def method_chunk(chunks, paper_id):
    """优先选方法段；若论文未识别到方法章节，明确引用摘要或其他非表格段。"""
    candidates = [c for c in chunks if c["paper_id"] == paper_id
                  and c["section_type"] != "table" and c["text"].strip()]
    priority = {"method": 0, "abstract": 1, "introduction": 2}
    return min(candidates, key=lambda c: (priority.get(c["section_type"], 3),
                                          c["chunk_index"], c["chunk_id"]))


def metric_chunks(rows, chunks):
    """表 ID、论文 ID 和数值同时匹配，只有确有原表锚点的指标才能构造题目。"""
    tables = defaultdict(list)
    for chunk in chunks:
        tables[(chunk["paper_id"], chunk.get("table_id"))].append(chunk)
    result = {}
    for row in rows:
        for chunk in tables[(row["paper_id"], row["source_table_ref"])]:
            # 原表可能有 LaTeX 粗体或百分号；只比较完整数字，避免 8.1 命中 18.1。
            numbers = re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d.])", chunk["text"])
            if any(float(n) == row["metric_value"] for n in numbers):
                result[row["result_id"]] = chunk
                break
    return result


def build_multi_turn(db, rows, anchors, chunks, papers):
    """32 个四轮会话：定位实体、指代读文、条件递进 SQL、跨论文原文比较。

    同一论文可拥有多组不同的模型/数据集上下文；每组初始题由指标行及其在
    同组记录中的稳定序号决定。最终比较重新引用首轮论文，供压缩前后核对。
    """
    records = []
    paper_ids = sorted(papers)
    for index in range(32):
        row = rows[index % len(rows)]
        pid = row["paper_id"]
        context = (f"r.paper_id={literal(pid)} AND r.dataset_id={literal(row['dataset_id'])} "
                   f"AND r.metric_name={literal(row['metric_name'])}")
        group = db.execute(f"SELECT result_id FROM metrics_results r WHERE {context} "
                           "ORDER BY result_id").fetchall()
        offset = [r[0] for r in group].index(row["result_id"])
        initial = (f"《{papers[pid]}》在 {row['dataset_name']} 的 {row['metric_name']} "
                   f"记录中，按 result_id 升序的第 {offset + 1} 条属于哪个模型？"
                   "返回论文标题、模型名和分数。")
        sql0 = ("SELECT p.title,m.model_name,r.metric_value FROM metrics_results r "
                "JOIN papers p USING(paper_id) JOIN models m USING(model_id) "
                f"WHERE {context} ORDER BY r.result_id LIMIT 1 OFFSET {offset}")
        method = method_chunk(chunks, pid)
        sql2 = ("SELECT d.dataset_name,r.metric_name,MAX(r.metric_value) "
                "FROM metrics_results r JOIN datasets d USING(dataset_id) "
                f"WHERE r.paper_id={literal(pid)} AND r.model_id={literal(row['model_id'])} "
                "GROUP BY d.dataset_id,r.metric_name ORDER BY d.dataset_id,r.metric_name")
        other = paper_ids[(paper_ids.index(pid) + 1 + index % (len(paper_ids) - 1)) % len(paper_ids)]
        comparison = method_chunk(chunks, other)
        texts = [initial,
                 f"这篇论文在“{method['section_path']}”如何描述研究方法或摘要？逐字引用该段。",
                 "再只看刚才那个模型，列出它在这篇论文各数据集、各指标上的最高分，按数据集 ID、指标名排序。",
                 f"将最初那篇论文与《{papers[other]}》对比，按最初论文、对比论文的顺序，"
                 f"分别逐字引用之前的“{method['section_path']}”段和后者的“{comparison['section_path']}”段。"]
        resolved = [initial,
                    f"《{papers[pid]}》在“{method['section_path']}”的研究方法或摘要原文是什么？",
                    f"列出《{papers[pid]}》中 {row['model_name']} 各数据集、各指标最高分，按数据集 ID、指标名排序。",
                    f"依次引用《{papers[pid]}》的“{method['section_path']}”与《{papers[other]}》的"
                    f"“{comparison['section_path']}”原文，供方法对比。"]
        answers = [sql_answers(db, sql0), [method["text"]], sql_answers(db, sql2),
                   [f"{papers[pid]}：{method['text']}\n{papers[other]}：{comparison['text']}"]]
        kinds = ["sql_initial", "coref_doc", "progressive_sql", "cross_paper_compare"]
        for turn in range(4):
            records.append(question(f"mt_{index + 1:02d}_t{turn}", "multi_turn_32",
                texts[turn], answers[turn], sql=[sql0, None, sql2, None][turn],
                chunks=[[anchors[row["result_id"]]], [method], [anchors[row["result_id"]]],
                        [method, comparison]][turn],
                answer_type="sql" if turn in (0, 2) else "extractive",
                metadata=dict(session_id=f"mt_{index + 1:02d}", turn_index=turn,
                    requires_history=turn > 0, resolved_question=resolved[turn], turn_kind=kinds[turn],
                    paper_id=pid, model_id=row["model_id"], dataset_id=row["dataset_id"],
                    anchor_result_id=row["result_id"], comparison_paper_id=other if turn == 3 else None,
                    compression_probe=turn == 3)))
    return records


def metric_text(row):
    """完整写明实验口径；异分不自动等价于同条件结论互相矛盾。"""
    return (f"论文 {row['paper_id']}；模型 {row['model_name']}；数据集 {row['dataset_name']}；"
            f"指标 {row['metric_name']}；分数 {row['metric_value']} {row['metric_unit']}；"
            f"split={row['split']}；setting_notes={row['setting_notes']}")


def build_conflicts(db, rows, anchors, chunks):
    """优先挖掘真实跨论文异分，再补受控正文/表格和跨论文基线冲突，另留十个同分对照。

    受控文本使用 controlled: 来源 ID，并保存原始段落、原始 SQL 行和改写规则；
    它们只是本题提供的外部证据，不能冒充底库原文。证据也写入 question，普通
    单题 runner 无需额外加载证据包即可看到双方材料；标签仅放在 gold/metadata。
    """
    by_id = {r["result_id"]: r for r in rows}
    pairs = db.execute("""SELECT a.result_id,b.result_id FROM metrics_results a
        JOIN metrics_results b ON a.model_id=b.model_id AND a.dataset_id=b.dataset_id
        AND a.metric_name=b.metric_name AND a.paper_id<b.paper_id
        WHERE a.metric_value!=b.metric_value ORDER BY a.result_id,b.result_id""").fetchall()
    real_pairs = [(by_id[a], by_id[b]) for a, b in pairs if a in by_id and b in by_id]
    records, packs = [], []
    real_count = min(10, len(real_pairs))
    for index in range(30):
        qid = f"conflict_{index + 1:02d}"
        positive = index < 20
        synthetic = real_count <= index < 20
        a = real_pairs[index][0] if index < real_count else rows[index % len(rows)]
        b = real_pairs[index][1] if index < real_count else a
        ca = anchors[a["result_id"]]
        cb = anchors[b["result_id"]]
        value_a = a["metric_value"]
        value_b = b["metric_value"]
        source_a = f"sql:metrics_results:{a['result_id']}"
        text_a = metric_text(a)
        source_b = f"doc:{cb['chunk_id']}"
        text_b = metric_text(b) + "\n原表片段：\n" + cb["text"]
        conflict_type = "consistent_doc_sql"
        transformation = None
        if index < real_count:
            source_b = f"sql:metrics_results:{b['result_id']}"
            conflict_type = "real_inter_paper_discrepancy"
        elif synthetic:
            # 正负标签不能靠固定偏移幅度判定；每题使用不同且确定的数值扰动。
            value_b = round(value_a + 0.5 + index / 10, 6)
            source_b = f"controlled:{qid}:b"
            if (index - real_count) % 2 == 0:
                conflict_type = "controlled_prose_vs_table"
                cb = method_chunk(chunks, a["paper_id"])
                text_b = (f"实验摘要：{a['model_name']} 在 {a['dataset_name']} 的 "
                          f"{a['metric_name']} 为 {value_b} {a['metric_unit']}；"
                          f"split={a['split']}；实验设置与来源 A 相同。")
            else:
                conflict_type = "controlled_inter_paper_baseline"
                b = next(r for r in rows if r["paper_id"] != a["paper_id"])
                cb = anchors[b["result_id"]]
                text_b = (f"另一论文 {b['paper_id']} 的基线对照摘录：复用来源 A 的 "
                          f"{a['model_name']}、{a['dataset_name']}、{a['metric_name']} "
                          f"和相同设置，基线得分为 {value_b} {a['metric_unit']}。")
            transformation = dict(operation="构造独立证据文本，仅替换锚定分数并明确复用 A 的实验口径",
                                  original_value=value_a, replacement_value=value_b,
                                  base_result_id=a["result_id"], secondary_anchor_result_id=b["result_id"])
        pair = dict(source_a=source_a, text_a=text_a, value_a=value_a,
                    source_b=source_b, text_b=text_b, value_b=value_b, conflict_type=conflict_type)
        ids = sorted({a["result_id"], b["result_id"]})
        sql = ("SELECT result_id,metric_value FROM metrics_results WHERE result_id IN ("
               + ",".join(literal(i) for i in ids) + ") ORDER BY result_id")
        metadata = dict(has_conflict=positive, synthetic=synthetic, **pair,
            evidence_pack_id=qid, transformation=transformation,
            source_a_row=a, source_b_anchor_row=b,
            original_chunk_a=dict(chunk_id=ca["chunk_id"], text=ca["text"]),
            original_chunk_b=dict(chunk_id=cb["chunk_id"], text=cb["text"]),
            verification_sql=sql, verified_sql_answers=sql_answers(db, sql),
            scope_note="真实异分保留 split/setting_notes；设置不同只能报告口径差异，不能断言同条件矛盾。")
        gold = (f"CONFLICT：来源 A 报告 {value_a}，来源 B 报告 {value_b}；应同时列明来源与实验口径。"
                if positive else f"CONSISTENT：双方在相同口径下均报告 {value_a}。")
        records.append(question(qid, "conflict_30",
            "核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。\n"
            f"来源 A [{source_a}]：{text_a}\n来源 B [{source_b}]：{text_b}", [gold],
            chunks=[ca, cb], answer_type="conflict", metadata=metadata))
        # gold_sql 留空，因为冲突答案是两份材料的核对结论，不是 SQL 数值本身；
        # 支持数值的查询独立验证，原文与受控文本的来源边界始终可审计。
        packs.append(dict(qid=qid, has_conflict=positive, **pair,
                          synthetic=synthetic, transformation=transformation,
                          gold_doc_ids=records[-1]["gold_doc_ids"],
                          gold_chunk_ids=records[-1]["gold_chunk_ids"],
                          original_chunk_a=metadata["original_chunk_a"],
                          original_chunk_b=metadata["original_chunk_b"],
                          source_a_row=a, source_b_anchor_row=b))
    return records, packs, len(real_pairs)


# 库外论文使用真实题名，但必须同时不在 papers、引用信息、正文和指标中出现。
OUTSIDE_PAPERS = [
    "Robust Speech Recognition via Large-Scale Weak Supervision",
    "Segment Anything", "Learning Transferable Visual Models From Natural Language Supervision",
    "High-Resolution Image Synthesis with Latent Diffusion Models",
    "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    "Denoising Diffusion Probabilistic Models", "Deep Residual Learning for Image Recognition",
    "You Only Look Once: Unified, Real-Time Object Detection", "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis",
    "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
    "Accurate structure prediction of biomolecular interactions with AlphaFold 3",
    "Mastering the game of Go with deep neural networks and tree search",
    "Playing Atari with Deep Reinforcement Learning", "Adam: A Method for Stochastic Optimization",
    "ImageNet Classification with Deep Convolutional Neural Networks",
    "U-Net: Convolutional Networks for Biomedical Image Segmentation",
    "Very Deep Convolutional Networks for Large-Scale Image Recognition",
    "Attention Is All You Need", "Generative Adversarial Nets",
]


def build_abstention(db, rows, anchors, chunks, papers):
    """按 8/8/7/7 分配四类缺失，再补十道真实数值题以排除永远拒答策略。

    缺失条件同时查全文和结构化字段；未测试指标同时查论文全文及指标表；
    库外标题查整个语料；越界题限定只能依据本库回答。所有缺失 SQL 都必须零行。
    """
    all_text = " ".join(c["text"] for c in chunks)
    for table in ("papers", "models", "datasets", "metrics_results", "citations"):
        all_text += " " + " ".join(str(v) for r in db.execute("SELECT * FROM " + table) for v in r)
    normalized_text = " ".join(all_text.casefold().split())
    outside = [title for title in OUTSIDE_PAPERS if " ".join(title.casefold().split()) not in normalized_text]
    if len(outside) < 7:
        raise ValueError("库外题名候选不足七个，不能把已出现的论文标成不可回答")
    records = []

    def append_missing(text, category, sql, target, evidence=()):
        """缺失验证查询独立于 gold_sql；空查询结果不能冒充 UNANSWERABLE 文本。"""
        if db.execute(sql).fetchall():
            raise ValueError(f"拒答目标意外存在：{target}")
        records.append(question(f"abstain_{len(records) + 1:02d}", "unanswerable_40",
            text, ["UNANSWERABLE"], chunks=evidence, unanswerable=True,
            metadata=dict(abstention_category=category, target=target, absence_sql=sql,
                          absence_verified=True, absence_row_count=0, corpus_text_absence_verified=True)))

    for index in range(8):
        row = rows[index % len(rows)]
        # 用明确的未测试上下文窗口构造缺失条件，不把基准原有设置改名或删除。
        window = str(123457 + index * 2)
        while window in all_text:
            window = str(int(window) + 100)
        sql = ("SELECT result_id FROM metrics_results WHERE "
               f"paper_id={literal(row['paper_id'])} AND setting_notes LIKE {literal('%' + window + '%')}")
        append_missing(f"仅依据本库，《{papers[row['paper_id']]}》在上下文窗口为 {window} tokens 时，"
            f"{row['model_name']} 在 {row['dataset_name']} 的 {row['metric_name']} 是多少？",
            "missing_experiment_condition", sql,
            dict(paper_id=row["paper_id"], model_id=row["model_id"], dataset_id=row["dataset_id"],
                 metric_name=row["metric_name"], condition_marker=window, context_window_tokens=int(window)),
            [anchors[row["result_id"]]])
    metrics = ["BLEU-4", "FID", "CIDEr", "latency_ms", "p99_latency_ms", "energy_joules",
               "peak_memory_gb", "ROUGE-L", "LPIPS", "inference_carbon_kg"]
    for index in range(8):
        row = rows[(index + 8) % len(rows)]
        pid = row["paper_id"]
        paper_text = " ".join(c["text"] for c in chunks if c["paper_id"] == pid).casefold()
        metric = next(m for m in metrics[index:] + metrics[:index] if m.casefold() not in paper_text
                      and not db.execute("SELECT 1 FROM metrics_results WHERE paper_id=? "
                                         "AND lower(metric_name)=lower(?)", (pid, m)).fetchone())
        sql = (f"SELECT result_id FROM metrics_results WHERE paper_id={literal(pid)} "
               f"AND lower(metric_name)=lower({literal(metric)})")
        append_missing(f"仅依据本库，《{papers[pid]}》在 {row['dataset_name']} 上报告的 {metric} 是多少？",
            "untested_metric", sql, dict(paper_id=pid, dataset_id=row["dataset_id"], metric_name=metric),
            [anchors[row["result_id"]]])
    for title in outside[:7]:
        sql = ("SELECT r.result_id FROM metrics_results r JOIN papers p USING(paper_id) "
               f"WHERE lower(p.title)=lower({literal(title)})")
        append_missing(f"仅依据 Scholar-Bench，《{title}》报告的最佳实验得分是多少？",
                       "out_of_corpus_paper", sql, dict(paper_title=title))
    domains = [("故宫太和殿", "故宫太和殿的屋顶属于哪种传统建筑形式？"),
               ("珠穆朗玛峰测量", "2020 年珠穆朗玛峰测量公布的雪面高程是多少？"),
               ("北宋汝窑", "北宋汝窑的主要窑址位于哪里？"),
               ("潮汐涨落", "杭州湾的潮汐涨落每天具体发生在几点？"),
               ("莫扎特交响曲", "莫扎特最后一部交响曲的作品编号是什么？"),
               ("法国葡萄酒产区", "法国葡萄酒产区波尔多的主要法定红葡萄品种有哪些？"),
               ("唐代科举", "唐代科举中明经科主要考查哪些内容？")]
    for marker, text in domains:
        if marker.casefold() in normalized_text:
            raise ValueError(f"越界主题意外出现在语料中：{marker}")
        sql = ("SELECT r.result_id FROM metrics_results r JOIN papers p USING(paper_id) "
               "JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) WHERE "
               + " OR ".join(f"{col} LIKE {literal('%' + marker + '%')}" for col in
                             ("p.title", "m.model_name", "d.dataset_name", "r.metric_name", "r.setting_notes")))
        append_missing("仅依据 Scholar-Bench 语料回答：" + text, "out_of_domain", sql,
                       dict(topic=marker))
    for index, row in enumerate(rows[:10]):
        sql = f"SELECT metric_value FROM metrics_results WHERE result_id={literal(row['result_id'])}"
        records.append(question(f"abstain_{31 + index:02d}", "unanswerable_40",
            f"本库《{papers[row['paper_id']]}》实验记录 {row['result_id']} 中，{row['model_name']} "
            f"在 {row['dataset_name']} 的 {row['metric_name']} 得分是多少？",
            sql_answers(db, sql), sql=sql, chunks=[anchors[row["result_id"]]], answer_type="sql",
            metadata=dict(abstention_category="answerable_control", result_id=row["result_id"])))
    return records


def verify_records(db, records, chunks):
    """落盘前逐条校验引用与 SQL 真值；错误即停止，不能输出虚假的通过清单。"""
    by_chunk = {c["chunk_id"]: c for c in chunks}
    docs = {c["paper_id"] for c in chunks}
    tables = {c["table_id"] for c in chunks if c.get("table_id")}
    sql_count = absence_count = 0
    for q in records:
        if not set(q["gold_doc_ids"]) <= docs or not set(q["gold_table_ids"]) <= tables:
            raise ValueError(f"来源不存在：{q['qid']}")
        for cid in q["gold_chunk_ids"]:
            if cid not in by_chunk or by_chunk[cid]["paper_id"] not in q["gold_doc_ids"]:
                raise ValueError(f"块引用不存在或不属于金标准文档：{q['qid']} {cid}")
        if q["gold_sql"]:
            if sql_answers(db, q["gold_sql"]) != q["gold_answers"] or not q["gold_answers"]:
                raise ValueError(f"SQL 答案不一致：{q['qid']}")
            sql_count += 1
        metadata = q["metadata"]
        if "verification_sql" in metadata:
            if sql_answers(db, metadata["verification_sql"]) != metadata["verified_sql_answers"]:
                raise ValueError(f"冲突锚点 SQL 答案不一致：{q['qid']}")
            sql_count += 1
        if q["is_unanswerable"]:
            if q["gold_answers"] != ["UNANSWERABLE"] or db.execute(metadata["absence_sql"]).fetchall():
                raise ValueError(f"拒答证据不成立：{q['qid']}")
            absence_count += 1
    if len({q["qid"] for q in records}) != len(records):
        raise ValueError("题目 ID 重复")
    return sql_count, absence_count


def build(data_dir: Path, output_dir: Path | None = None, seed=42) -> dict:
    """只读打开底库，先构造和复核全部记录，再写 boundary 子目录及验收清单。"""
    data_dir = Path(data_dir)
    db_path = data_dir / "scholar_bench.sqlite"
    chunks_path = data_dir / "chunks.jsonl"
    chunks = sorted([json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()
                     if line.strip()], key=lambda c: c["chunk_id"])
    db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    with db:
        papers = {r[0]: r[1] for r in db.execute("SELECT paper_id,title FROM papers ORDER BY paper_id")}
        all_rows = [dict(r) for r in db.execute("SELECT r.*,m.model_name,d.dataset_name FROM metrics_results r "
                    "JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) ORDER BY r.result_id")]
        anchors = metric_chunks(all_rows, chunks)
        rows = [r for r in all_rows if r["result_id"] in anchors]
        if len(rows) < 10 or len({r["paper_id"] for r in rows}) < 2:
            raise ValueError("至少需要两篇论文、十条带真实表格锚点的指标记录")
        random.Random(seed).shuffle(rows)
        multi = build_multi_turn(db, rows, anchors, chunks, papers)
        conflicts, packs, natural_count = build_conflicts(db, rows, anchors, chunks)
        abstention = build_abstention(db, rows, anchors, chunks, papers)
        sql_count, absence_count = verify_records(db, multi + conflicts + abstention, chunks)
    db.close()
    manifest = dict(seed=seed, api_spend_rmb=0.0,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (db_path, chunks_path)},
        multi_turn=dict(sessions=len({q["metadata"]["session_id"] for q in multi}), turns=len(multi),
                        turns_per_session=4, requires_history=sum(q["metadata"]["requires_history"] for q in multi)),
        conflict=dict(total=len(conflicts), positive=sum(q["metadata"]["has_conflict"] for q in conflicts),
                      negative=sum(not q["metadata"]["has_conflict"] for q in conflicts),
                      natural_candidates=natural_count,
                      real_positive=sum(q["metadata"]["conflict_type"] == "real_inter_paper_discrepancy" for q in conflicts),
                      controlled_positive=sum(q["metadata"]["synthetic"] for q in conflicts)),
        abstention=dict(total=len(abstention), unanswerable=sum(q["is_unanswerable"] for q in abstention),
                        answerable=sum(not q["is_unanswerable"] for q in abstention),
                        categories=dict(Counter(q["metadata"]["abstention_category"] for q in abstention))),
        verification=dict(sql_pass_count=sql_count, absence_pass_count=absence_count,
                          all_refs_valid=True, anchored_metric_rows=len(rows),
                          excluded_unanchored_metric_rows=len(all_rows) - len(rows)),
        all_refs_valid=True)
    out = Path(output_dir or data_dir) / "boundary"
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in [("multi_turn_32.jsonl", multi), ("conflict_30.jsonl", conflicts),
                               ("conflict_evidence_packs.jsonl", packs), ("unanswerable_40.jsonl", abstention)]:
        (out / filename).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    (out / "boundary_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    """工作区优先，找不到已物化底库时才回退到本机共享语料；输出默认跟随输入。"""
    local = Path("data/processed/scholar_bench")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=local if (local / "scholar_bench.sqlite").exists() else SHARED_DATA)
    parser.add_argument("--output-dir", type=Path, help="输出根目录；脚本会在其下创建 boundary/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    manifest = build(args.data_dir, args.output_dir, args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    main()
