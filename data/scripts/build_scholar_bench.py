"""构建 arXiv HTML/LaTeX 论文库、可追溯实验指标 SQLite 库与冒烟问答集。

只提取人工审核列映射且数值无歧义的单元格；setting_notes 保存原表、行列、
表头、说明和原始值。未知模型元数据保留 NULL，不凭空补全。"""
from __future__ import annotations

from collections import Counter
import gzip
import io
import json
from pathlib import Path
import re
import sqlite3
import tarfile

from bs4 import BeautifulSoup
import yaml

from data.scripts.common import (chunk, classify_section, download, normalize, numeric_value,
                                 parser, question, sqlite_counts, stable_id, write_json, write_jsonl)

MANIFEST = Path(__file__).with_name("paper_manifest.yaml")
ARXIV_ID = re.compile(r"\b(?:\d{4}\.\d{4,5})(?:v\d+)?\b")


def markdown_table(rows: list[list[str]]) -> str:
    """将不等宽行补齐并转义竖线，保留原表顺序生成 Markdown 表格。"""
    if not rows:
        return ""
    width = max(map(len, rows))
    escaped = [[normalize(c).replace("|", "\\|") for c in row] + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(escaped[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in escaped[1:]])


def html_table_grid(table) -> tuple[list[list[str]], int]:
    """展开 rowspan/colspan，补齐二维网格，确保多层表头与原始单元格按列对齐。"""
    occupied, rows, header_count = {}, [], 0
    for row_idx, tr in enumerate(table.find_all("tr")):
        cells = tr.find_all(["td", "th"], recursive=False)
        if not cells:
            continue
        col = 0
        for cell in cells:
            while (row_idx, col) in occupied:
                col += 1
            text = normalize(cell.get_text(" "))
            for dy in range(int(cell.get("rowspan", 1))):
                for dx in range(int(cell.get("colspan", 1))):
                    # 跨行/跨列单元格复制到覆盖位置，后续行会跳过这些已占用列。
                    occupied[row_idx + dy, col + dx] = text
            col += int(cell.get("colspan", 1))
        last = max(c for r, c in occupied if r == row_idx)
        rows.append([occupied.get((row_idx, c), "") for c in range(last + 1)])
        if tr.find_parent("thead") or all(c.name == "th" for c in cells):
            header_count = len(rows)
    width = max(map(len, rows), default=0)
    return [r + [""] * (width - len(r)) for r in rows], header_count


def ancestor_path(node) -> str:
    """从外到内读取所属章节标题，识别摘要容器，形成带层级的章节路径。"""
    headings = []
    for parent in reversed(list(node.parents)):
        if parent.name in ("section", "article"):
            heading = parent.find(re.compile(r"^h[1-6]$"), recursive=False)
            if heading and "ltx_title_document" not in heading.get("class", []):
                headings.append(normalize(heading.get_text(" ")))
        if "ltx_abstract" in parent.get("class", []):
            headings.append("Abstract")
    return " > ".join(headings)


def extract_citations(root, paper_id: str) -> list[dict]:
    """将正文参考链接与书目中的 arXiv ID 对齐，保存引用位置和附近原文。"""
    bibliography = {}
    for item in root.select(".ltx_bibitem, li[id^='bib'], div[id^='bib']"):
        text = normalize(item.get_text(" "))
        ids = {m.split("v")[0] for m in ARXIV_ID.findall(text + " " + " ".join(a.get("href", "") for a in item.find_all("a")))}
        if ids:
            title = item.select_one(".ltx_bib_title")
            bibliography[item.get("id")] = (ids, normalize(title.get_text(" ")) if title else text)
    citations = {}
    for link in root.find_all("a", href=True):
        target = link["href"].split("#")[-1]
        if target not in bibliography or link.find_parent(class_="ltx_bibitem"):
            continue
        ids, title = bibliography[target]
        paragraph = link.find_parent("p") or link.parent
        snippet = normalize(paragraph.get_text(" "))[:1500]
        section = classify_section(ancestor_path(link))
        for cited in sorted(ids):
            key = stable_id(paper_id + cited + section + snippet)
            citations[key] = dict(citation_id=key, citing_paper_id=paper_id, cited_arxiv_id=cited,
                                  cited_title=title, section_type=section, context_snippet=snippet)
    # 部分 HTML 丢失正文引用链接；有 arXiv ID 的书目仍保留交叉引用。
    # 此类记录明确标为 Bibliography，避免冒充已定位的正文引用。
    seen = {c["cited_arxiv_id"] for c in citations.values()}
    for ids, title in bibliography.values():
        for cited in sorted(ids - seen):
            key = stable_id(paper_id + cited + "bibliography")
            citations[key] = dict(citation_id=key, citing_paper_id=paper_id, cited_arxiv_id=cited,
                                  cited_title=title, section_type="other", context_snippet="Bibliography: " + title[:1450])
            seen.add(cited)
    return list(citations.values())


def parse_html(html: str, paper_id: str, fallback_title="") -> dict:
    """按文档顺序提取章节、段落、公式、表格和说明，输出 Markdown 与可追溯块。

    先移除导航噪声、恢复公式 LaTeX，再跳过表内重复节点；表格另存二维结构供指标抽取。"""
    soup = BeautifulSoup(html, "lxml")
    root = soup.find("article") or soup.body or soup
    title_node = root.select_one(".ltx_title_document") or root.find("h1")
    title = normalize(title_node.get_text(" ")) if title_node else fallback_title
    authors = [normalize(a.get_text(" ")) for a in root.select(".ltx_personname")]
    citations = extract_citations(root, paper_id)
    for node in root.select("script, style, nav, .ltx_page_navbar, .ltx_page_footer"):
        node.decompose()
    # 优先恢复 MathML 中的原始 LaTeX；直接取文本会混合展示与语义分支，导致重复或乱码。
    for math in root.find_all("math"):
        annotation = math.find("annotation", attrs={"encoding": "application/x-tex"})
        latex = math.get("alttext") or (annotation.get_text() if annotation else math.get_text())
        display = math.get("display") == "block"
        delimiter = "$$" if display else "$"
        math.replace_with(delimiter + latex.strip() + delimiter)
    markdown, chunks, tables = ["# " + title], [], []
    stack = []
    for node in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "table", "figcaption", "div"]):
        if node.find_parent(["table", "figcaption"]) or node.find_parent(class_="ltx_bibliography"):
            continue
        if any("ltx_equation" in p.get("class", []) or "ltx_equationgroup" in p.get("class", []) for p in node.parents):
            continue
        name, classes = node.name, node.get("class", [])
        if name == "div" and "ltx_equation" not in classes and "ltx_equationgroup" not in classes:
            continue
        if name == "div" and node.find_parent(class_="ltx_equationgroup"):
            continue
        if name.startswith("h"):
            if node is title_node:
                continue
            text = normalize(node.get_text(" "))
            level = int(name[1])
            if "abstract" in " ".join(classes):
                markdown.append("## " + text)
                continue
            # 遇到同级或更高标题时回退栈，保证后续段落归属当前章节。
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
            markdown.append("#" * max(2, level) + " " + text)
            continue
        path = ancestor_path(node) or " > ".join(t for _, t in stack) or "Preamble"
        table_id, metadata = None, {}
        if name == "table":
            if "ltx_equation" in classes or "ltx_equationgroup" in classes:
                # LaTeXML 也用 HTML table 排版公式，这类节点按公式正文处理，不抽实验表。
                text = normalize(node.get_text(" "))
                if text:
                    chunks.append(chunk(paper_id, title, path, text, len(chunks)))
                    markdown.append(text)
                continue
            rows, header_count = html_table_grid(node)
            if not rows or not any(cell for row in rows for cell in row):
                continue
            figure = node.find_parent("figure")
            caption_node = figure.find("figcaption") if figure else None
            caption = normalize(caption_node.get_text(" ")) if caption_node else ""
            ref = (figure or node).get("id") or f"table_{len(tables) + 1}"
            # 同一 figure 可能含多张 tabular，添加出现次数后缀防止表 ID 冲突。
            occurrence = sum(t["ref"].split(":tabular")[0] == ref for t in tables)
            if occurrence:
                ref += f":tabular{occurrence + 1}"
            table_id = f"{paper_id}#{ref}"
            tables.append(dict(ref=ref, table_id=table_id, rows=rows, header_rows=header_count,
                               caption=caption, section_path=path))
            text, kind = markdown_table(rows), "table"
            metadata = {"source_table_ref": ref, "caption": caption}
        else:
            text = normalize(node.get_text(" "))
            kind = "caption" if name == "figcaption" else classify_section(path)
        if not text:
            continue
        c = chunk(paper_id, title, path, text, len(chunks), kind, table_id, **metadata)
        chunks.append(c)
        markdown.append(text)
    abstract = "\n".join(c["text"] for c in chunks if c["section_type"] == "abstract")
    return dict(title=title, authors=authors, abstract=abstract, markdown="\n\n".join(markdown) + "\n",
                chunks=chunks, tables=tables, citations=citations, source_format="html")


def latex_text(text: str) -> str:
    """展开常见正文格式宏，统一数学定界符；保留公式与未知命令，避免误删内容。"""
    text = re.sub(r"\\(?:label|index)\{[^}]*\}", "", text)
    text = re.sub(r"\\(?:textbf|textit|emph|textrm|textnormal|mbox)\{([^{}]*)\}", r"\1", text)
    text = text.replace(r"\[", "$$").replace(r"\]", "$$").replace(r"\(", "$").replace(r"\)", "$")
    text = re.sub(r"\\(?:begin|end)\{(?:equation|align|gather|displaymath)\*?\}", "$$", text)
    text = text.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_")
    return normalize(text)


def read_latex_source(content: bytes) -> str:
    """在内存读取源码归档，选择最浅主文件并展开 include/input，避免把归档路径写到磁盘。"""
    try:
        archive = tarfile.open(fileobj=io.BytesIO(content), mode="r:*")
    except tarfile.ReadError:
        return gzip.decompress(content).decode("utf-8", errors="replace") if content[:2] == b"\x1f\x8b" else content.decode("utf-8", errors="replace")
    with archive:
        files = {m.name: archive.extractfile(m).read().decode("utf-8", errors="replace")
                 for m in archive.getmembers() if m.isfile() and m.name.endswith((".tex", ".bbl"))}
    roots = sorted((n for n, s in files.items() if r"\begin{document}" in s),
                   key=lambda n: (len(Path(n).parts), n))
    if not roots:
        raise ValueError("No LaTeX document in arXiv source archive")

    def expand(name, visited):
        """递归展开归档内可找到的源文件，用已访问集合阻止循环包含。"""
        source = files[name]
        def include(match):
            """先按当前文件相对目录再按归档根目录查找目标，缺失或循环时保留原命令。"""
            target = match[1].strip()
            candidates = [str(Path(name).parent / target), target]
            candidates += [c + ".tex" for c in candidates]
            target = next((c for c in candidates if c in files), None)
            return expand(target, visited | {name}) if target and target not in visited else match[0]
        return re.sub(r"\\(?:input|include)\{([^}]+)\}", include, source)
    source = expand(roots[0], set())
    return source + "\n" + "\n".join(v for n, v in sorted(files.items()) if n.endswith(".bbl"))


def parse_latex(source: str, paper_id: str, fallback_title="") -> dict:
    """按章节与完整表格/摘要环境扫描源码，保留数学文本、表格行列及书目引用。"""
    source = re.sub(r"(?<!\\)%[^\n]*", "", source)
    title_match = re.search(r"\\title(?:\[[^]]*\])?\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", source)
    title = latex_text(title_match[1]) if title_match else fallback_title
    source = source.split(r"\begin{document}", 1)[-1]
    chunks, markdown, tables, stack = [], ["# " + title], [], []
    # 章节扫描将完整表格环境作为整体处理，避免把表内换行误切成正文。
    token = re.compile(r"\\(section|subsection|subsubsection)\*?\{([^}]+)\}|"
                       r"\\begin\{(table\*?|tabular\*?|abstract)\}(.*?)\\end\{\3\}", re.S)

    def add(text, path, kind=None, table_id=None, **metadata):
        """清理文本宏后写入非空段落，并保持块编号与 Markdown 内容一致。"""
        text = latex_text(text)
        if text:
            chunks.append(chunk(paper_id, title, path, text, len(chunks), kind, table_id, **metadata))
            markdown.append(text)

    cursor = 0
    for match in token.finditer(source):
        for paragraph in re.split(r"\n\s*\n", source[cursor:match.start()]):
            add(paragraph, " > ".join(stack) or "Preamble")
        if match[1]:
            depth = {"section": 1, "subsection": 2, "subsubsection": 3}[match[1]]
            stack = stack[:depth - 1] + [latex_text(match[2])]
            markdown.append("#" * (depth + 1) + " " + stack[-1])
        elif match[3] == "abstract":
            markdown.append("## Abstract")
            add(match[4], "Abstract", "abstract")
        else:
            body = match[4]
            tabular = re.search(r"\\begin\{tabular\*?\}(?:\{[^}]*\}){1,2}(.*?)\\end\{tabular\*?\}", body, re.S)
            body_rows = tabular[1] if tabular else re.sub(r"^\{[^}]*\}", "", body)
            body_rows = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\})", "", body_rows)
            rows = [[latex_text(cell) for cell in re.split(r"(?<!\\)&", row)] for row in re.split(r"\\\\(?:\[[^]]*\])?", body_rows) if "&" in row]
            caption = re.search(r"\\caption(?:\[[^]]*\])?\{([^\n]*)\}", match[4])
            ref_match = re.search(r"\\label\{([^}]+)\}", match[4])
            ref = ref_match[1] if ref_match else f"table_{len(tables) + 1}"
            table_id = f"{paper_id}#{ref}"
            path = " > ".join(stack) or "Tables"
            if rows:
                tables.append(dict(ref=ref, table_id=table_id, rows=rows, header_rows=0,
                                   caption=latex_text(caption[1]) if caption else "", section_path=path))
                # 表格保留逐行换行，不能走会压缩空白的正文清洗。
                c = chunk(paper_id, title, path, markdown_table(rows), len(chunks), "table", table_id,
                          source_table_ref=ref, caption=tables[-1]["caption"])
                chunks.append(c)
                markdown.append(c["text"])
                if caption:
                    add(caption[1], path, "caption", table_id)
        cursor = match.end()
    for paragraph in re.split(r"\n\s*\n", source[cursor:].split(r"\end{document}")[0]):
        add(paragraph, " > ".join(stack) or "Preamble")
    citations = []
    for idx, item in enumerate(re.split(r"\\bibitem(?:\[[^]]*\])?\{[^}]+\}", source)[1:]):
        for cited in sorted(set(ARXIV_ID.findall(item))):
            citations.append(dict(citation_id=stable_id(f"{paper_id}:bib:{idx}:{cited}"),
                                  citing_paper_id=paper_id, cited_arxiv_id=cited.split("v")[0],
                                  cited_title=latex_text(item)[:1000], section_type="other",
                                  context_snippet="Bibliography: " + latex_text(item)[:1400]))
    return dict(title=title, authors=[], abstract="\n".join(c["text"] for c in chunks if c["section_type"] == "abstract"),
                markdown="\n\n".join(markdown) + "\n", chunks=chunks, tables=tables, citations=citations,
                source_format="latex")


def fetch_paper(entry: dict, raw: Path) -> dict:
    """先尝试 arXiv/ar5iv HTML，正文不可用时回退到 arXiv LaTeX 源码。"""
    paper_id = entry["arxiv_id"]
    html_path = raw / (paper_id + ".html")
    try:
        download([f"https://arxiv.org/html/{paper_id}", f"https://ar5iv.labs.arxiv.org/html/{paper_id}"],
                 html_path, timeout=25, retries=2, delay=1.0)
        paper = parse_html(html_path.read_text(encoding="utf-8"), paper_id, entry["title"])
        if len(paper["chunks"]) < 5:
            raise ValueError("HTML has no usable paper body")
        return paper
    except (RuntimeError, ValueError) as error:
        print(f"{paper_id}: HTML unavailable ({error}); trying LaTeX", flush=True)
    archive = download([f"https://export.arxiv.org/e-print/{paper_id}", f"https://arxiv.org/src/{paper_id}"],
                       raw / (paper_id + ".tar.gz"), timeout=60, retries=2, delay=1.0)
    return parse_latex(read_latex_source(archive.read_bytes()), paper_id, entry["title"])


def create_schema(db: sqlite3.Connection) -> None:
    """创建论文、模型、数据集、实验指标与引用表，并建立常用查询索引。"""
    db.executescript("""
    PRAGMA foreign_keys=ON;
    CREATE TABLE papers(paper_id TEXT PRIMARY KEY, arxiv_id TEXT UNIQUE, title TEXT,
      authors_json TEXT, year INTEGER, venue TEXT, primary_category TEXT, abstract TEXT, md_path TEXT);
    CREATE TABLE models(model_id TEXT PRIMARY KEY, model_name TEXT, family TEXT,
      param_size_b REAL, open_weights INTEGER, org TEXT, release_year INTEGER);
    CREATE TABLE datasets(dataset_id TEXT PRIMARY KEY, dataset_name TEXT, task_type TEXT,
      domain TEXT, metric_primary TEXT, num_examples INTEGER);
    CREATE TABLE metrics_results(result_id TEXT PRIMARY KEY, paper_id TEXT, model_id TEXT,
      dataset_id TEXT, metric_name TEXT, metric_value REAL, metric_unit TEXT, split TEXT,
      setting_notes TEXT, source_table_ref TEXT, is_reported_baseline INTEGER,
      FOREIGN KEY(paper_id) REFERENCES papers(paper_id));
    CREATE TABLE citations(citation_id TEXT PRIMARY KEY, citing_paper_id TEXT,
      cited_arxiv_id TEXT, cited_title TEXT, section_type TEXT, context_snippet TEXT);
    CREATE INDEX metrics_paper ON metrics_results(paper_id);
    CREATE INDEX metrics_dataset ON metrics_results(dataset_id, metric_name);
    CREATE INDEX citations_citing ON citations(citing_paper_id);
    """)


def score_number(text: str):
    """移除数值格式宏后仅解析单个确定数值；误差棒、范围等歧义形式不抽取。"""
    text = text.replace("$", "")
    # 字体宏不影响数值，可先剥离；误差棒、区间仍保持不可解析，避免随意取一个数污染基准。
    for _ in range(3):
        text = re.sub(r"\\(?:mathbf|mathrm|textbf|underline|text)\{([^{}]*)\}", r"\1", text)
    return numeric_value(text.replace(r"\%", "%").strip().rstrip("/").strip())


OWN_METHODS = {"2005.11401": "rag", "2007.01282": "fusion|fid|ours",
               "2310.11511": "our self", "2401.15884": "crag", "2401.18059": "with raptor|^raptor",
               "2405.14831": "hipporag", "2210.03629": "react"}


def extract_metrics(paper_id: str, tables: list[dict], rules: dict) -> list[dict]:
    """严格按人工审核表格列映射抽取指标，核对表引用与表头，逐格保存原始来源。"""
    results = []
    found_refs = {t["ref"] for t in tables}
    missing = set(rules) - found_refs
    if missing:
        raise ValueError(f"{paper_id}: reviewed source table disappeared: {missing}")
    for table in tables:
        rule = rules.get(table["ref"])
        if not rule:
            continue
        rows, n = table["rows"], rule["header_rows"]
        group = ""
        # 先验证人工映射的表头仍匹配，源表改版时立即报错，不静默错列。
        for col, _, _, expected, _ in rule["columns"]:
            header = " / ".join(row[col] for row in rows[:n])
            if expected.lower() not in header.lower():
                raise ValueError(f"{paper_id} {table['ref']} column {col}: expected {expected!r}, got {header!r}")
        for row_idx, row in enumerate(rows[n:], start=n):
            if not any(score_number(row[c]) is not None for c, *_ in rule["columns"]):
                group = " / ".join(dict.fromkeys(cell for cell in row if cell))
                continue
            label = " / ".join(row[c] for c in rule["model_columns"] if row[c])
            if not label:
                continue
            for col, dataset, metric, expected, split in rule["columns"]:
                value = score_number(row[col])
                if value is None:
                    continue
                header = " / ".join(row[col] for row in rows[:n])
                model = label + (" / " + header if rule.get("column_model") else "")
                model_id, dataset_id = stable_id(model), stable_id(dataset)
                # 每个指标保留行列、原值、表头和说明，可追溯到具体源单元格。
                notes = {"source_url": f"https://arxiv.org/html/{paper_id}#{table['ref'].split(':tabular')[0]}",
                         "row_index": row_idx, "column_index": col, "raw_value": row[col],
                         "column_header": header, "row_label": label, "row_group": group,
                         "caption": table["caption"], "extraction": "reviewed_manifest_column_map"}
                results.append(dict(result_id=stable_id(f"{paper_id}:{table['ref']}:{row_idx}:{col}"),
                                    paper_id=paper_id, model_id=model_id, dataset_id=dataset_id,
                                    model_name=model, dataset_name=dataset, metric_name=metric,
                                    metric_value=value, metric_unit="percent_points", split=split,
                                    setting_notes=json.dumps(notes, ensure_ascii=False),
                                    source_table_ref=table["table_id"],
                                    is_reported_baseline=int(not re.search(OWN_METHODS.get(paper_id, r"^ours$"), label.lower()))))
    return results


def insert_metrics(db: sqlite3.Connection, results: list[dict]) -> None:
    """先写模型和数据集再写指标行；只从明确名称提取参数规模，其余未知信息留空。"""
    for result in results:
        size = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", result["model_name"])
        db.execute("INSERT OR IGNORE INTO models VALUES (?,?,?,?,?,?,?)", (
            result["model_id"], result["model_name"], None,
            float(size[1]) if size else None, None, None, None))
        db.execute("INSERT OR IGNORE INTO datasets VALUES (?,?,?,?,?,?)",
                   (result["dataset_id"], result["dataset_name"], "question_answering" if result["dataset_name"] != "FEVER" else "fact_verification",
                    "scientific_papers" if result["dataset_name"] == "QASPER" else "general", None, None))
        db.execute("INSERT INTO metrics_results VALUES (?,?,?,?,?,?,?,?,?,?,?)", tuple(result[k] for k in (
            "result_id", "paper_id", "model_id", "dataset_id", "metric_name", "metric_value",
            "metric_unit", "split", "setting_notes", "source_table_ref", "is_reported_baseline")))


def sql_answers(db: sqlite3.Connection, sql: str) -> list[str]:
    """执行金标准 SQL 并序列化结果行，NULL 保留显式标记。"""
    return [" | ".join("NULL" if v is None else str(v) for v in row) for row in db.execute(sql)]


def method_chunk(chunks: list[dict], paper_id: str) -> dict:
    """优先选择长度适中的方法段落，缺失时回退到摘要，用作确定性的原文问答证据。"""
    candidates = [c for c in chunks if c["paper_id"] == paper_id and c["section_type"] == "method"
                  and 120 <= len(c["text"]) <= 2500]
    if not candidates:
        candidates = [c for c in chunks if c["paper_id"] == paper_id and c["section_type"] == "abstract"]
    return candidates[0]


def smoke_questions(db: sqlite3.Connection, chunks: list[dict]) -> list[dict]:
    """构造 12 道 SQL、4 道方法查找及 4 道跨源冒烟题，答案来自真实执行和原文。"""
    queries = [
        ("How many papers are in Scholar-Bench?", "SELECT COUNT(*) FROM papers"),
        ("How many source-backed metric cells are recorded?", "SELECT COUNT(*) FROM metrics_results"),
        ("How many distinct benchmarks have recorded metrics?", "SELECT COUNT(DISTINCT dataset_id) FROM metrics_results"),
        ("How many papers were first submitted in 2023?", "SELECT COUNT(*) FROM papers WHERE year=2023"),
        ("What are the earliest and latest first-submission years?", "SELECT MIN(year), MAX(year) FROM papers"),
        ("How many arXiv citation contexts are recorded?", "SELECT COUNT(*) FROM citations"),
        ("How many benchmark metric cells are attributed to the Self-RAG paper?", "SELECT COUNT(*) FROM metrics_results WHERE paper_id='2310.11511'"),
        ("What is the highest recorded PopQA accuracy over all recorded settings?",
         "SELECT MAX(r.metric_value) FROM metrics_results r JOIN datasets d USING(dataset_id) WHERE d.dataset_name='PopQA' AND r.metric_name='accuracy'"),
        ("What is the average recorded QASPER F1 over all recorded settings, rounded to 3 decimals?",
         "SELECT ROUND(AVG(r.metric_value),3) FROM metrics_results r JOIN datasets d USING(dataset_id) WHERE d.dataset_name='QASPER' AND r.metric_name='F1'"),
        ("Which three papers contribute the most metric cells? Return title and count, breaking ties by paper ID.",
         "SELECT p.title, COUNT(*) AS n FROM papers p JOIN metrics_results r USING(paper_id) GROUP BY p.paper_id ORDER BY n DESC, p.paper_id LIMIT 3"),
        ("Which model settings attain the highest QASPER F1? Return paper title, model, dataset and score, breaking ties by result ID.",
         "SELECT p.title,m.model_name,d.dataset_name,r.metric_value FROM papers p JOIN metrics_results r USING(paper_id) JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) WHERE d.dataset_name='QASPER' AND r.metric_name='F1' ORDER BY r.metric_value DESC,r.result_id LIMIT 1"),
        ("How many recorded rows are reported baselines in papers first submitted in 2024?",
         "SELECT COUNT(*) FROM metrics_results r JOIN papers p USING(paper_id) WHERE p.year=2024 AND r.is_reported_baseline=1"),
    ]
    questions = [question(f"scholar_smoke_{i:04d}", "scholar_bench", "dev_smoke_20", text,
                          sql_answers(db, sql), "sql", sql=sql, qa_kind="sql", verified_by="sqlite_execution")
                 for i, (text, sql) in enumerate(queries, start=1)]
    ids = ["2310.11511", "2401.15884", "2401.18059", "2405.14831"]
    for pid in ids:
        c = method_chunk(chunks, pid)
        questions.append(question(f"scholar_smoke_{len(questions)+1:04d}", "scholar_bench", "dev_smoke_20",
                                  f"How does {c['title']} describe its approach in '{c['section_path']}'? Quote the first explanatory paragraph.",
                                  [c["text"]], docs=[pid], chunks=[c["chunk_id"]], qa_kind="method_lookup"))
    for pid in ids:
        c = method_chunk(chunks, pid)
        sql = ("SELECT m.model_name,d.dataset_name,r.metric_name,r.metric_value,r.source_table_ref "
               "FROM metrics_results r JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) "
               f"WHERE r.paper_id='{pid}' ORDER BY r.result_id LIMIT 1")
        row = db.execute(sql).fetchone()
        sql_result = sql_answers(db, sql)
        answer = sql_result[0] + " | Method: " + c["text"]
        questions.append(question(f"scholar_smoke_{len(questions)+1:04d}", "scholar_bench", "dev_smoke_20",
                                  f"For {c['title']}, return the model, benchmark, metric, value and table reference of the first result by result_id, then quote the first explanatory paragraph of '{c['section_path']}'.",
                                  [answer], "cross_source", docs=[pid], chunks=[c["chunk_id"]],
                                  tables=[row[4]], sql=sql, qa_kind="cross_source", sql_answers=sql_result,
                                  verified_by="sqlite_execution_and_exact_source_paragraph"))
    assert len(questions) == 20
    return questions


def build(raw_dir: Path, output_dir: Path, seed=42, manifest_path: Path = MANIFEST) -> dict:
    """按论文清单下载并解析，写 Markdown/SQLite/语料/问答，最后检查 M1 数量门槛。"""
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw, out = raw_dir / "arxiv", output_dir / "scholar_bench"
    md_dir = out / "papers_md"
    md_dir.mkdir(parents=True, exist_ok=True)
    chunks, results, papers, citations = [], [], [], []
    failures = {}
    for entry in manifest["papers"]:
        pid = entry["arxiv_id"]
        print(f"Scholar-Bench: {pid}", flush=True)
        try:
            paper = fetch_paper(entry, raw)
        except (RuntimeError, ValueError) as error:
            failures[pid] = str(error)
            continue
        md_path = md_dir / (pid + ".md")
        md_path.write_text(paper["markdown"], encoding="utf-8")
        chunks.extend(paper["chunks"])
        citations.extend(paper["citations"])
        paper_results = extract_metrics(pid, paper["tables"], manifest.get("metric_tables", {}).get(pid, {}))
        results.extend(paper_results)
        papers.append((pid, pid, paper["title"], json.dumps(paper["authors"], ensure_ascii=False),
                       2000 + int(pid[:2]), None, None, paper["abstract"], str(md_path.resolve())))
        print(f"  {len(paper['chunks'])} chunks, {len(paper_results)} metric cells, {len(paper['citations'])} citations", flush=True)
    db_path = out / "scholar_bench.sqlite"
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as db:
        create_schema(db)
        db.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?)", papers)
        insert_metrics(db, results)
        db.executemany("INSERT OR IGNORE INTO citations VALUES (?,?,?,?,?,?)",
                       [tuple(c[k] for k in ("citation_id", "citing_paper_id", "cited_arxiv_id", "cited_title", "section_type", "context_snippet")) for c in citations])
        questions = smoke_questions(db, chunks)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    flat = list(chunks)
    indices = Counter()
    for c in chunks:
        indices[c["paper_id"]] = max(indices[c["paper_id"]], c["chunk_index"] + 1)
    titles = {p[0]: p[2] for p in papers}
    # B1 使用额外拍平的指标行；原始 chunks 仍保持论文段落和表格结构。
    for r in results:
        pid = r["paper_id"]
        text = (f"Paper: {titles[pid]}; Model: {r['model_name']}; Dataset: {r['dataset_name']}; "
                f"Metric: {r['metric_name']}; Value: {r['metric_value']} {r['metric_unit']}; "
                f"Split: {r['split']}; Table: {r['source_table_ref']}; Settings: {r['setting_notes']}")
        flat.append(chunk(pid, titles[pid], "Experimental metric rows", text, indices[pid], "table",
                          r["source_table_ref"], result_id=r["result_id"]))
        indices[pid] += 1
    write_jsonl(out / "chunks.jsonl", chunks)
    write_jsonl(out / "flattened_chunks.jsonl", flat)
    write_jsonl(out / "dev_smoke_20.jsonl", questions)
    counts = sqlite_counts(db_path)
    stats = {"papers": len(papers), "chunks": len(chunks), "flattened_chunks": len(flat),
             "sqlite_rows": counts, "papers_with_metrics": len({r["paper_id"] for r in results}),
             "reviewed_metric_tables": sum(len(t) for t in manifest.get("metric_tables", {}).values()),
             "dev_questions": len(questions), "download_failures": failures, "api_spend_rmb": 0.0}
    write_json(out / "stats.json", stats)
    if len(papers) < 30 or counts["metrics_results"] < 150 or counts["citations"] < 100:
        raise ValueError(f"Scholar-Bench acceptance thresholds unmet: {stats}")
    return stats


def main():
    """读取目录、种子与论文清单参数，执行构建并输出统计。"""
    cli = parser(__doc__)
    cli.add_argument("--paper-manifest", type=Path, default=MANIFEST)
    args = cli.parse_args()
    print(json.dumps(build(args.raw_dir, args.output_dir, args.seed, args.paper_manifest), indent=2))


if __name__ == "__main__":
    main()
