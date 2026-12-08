"""通过标准 MCP 暴露多源原子工具；协议层只转发参数，证据账本仍由工具箱维护。

使用独立 fastmcp 包：本机 mcp 2.x 已移除 mcp.server.fastmcp 旧入口。
模型和索引仅在显式构建工具箱时初始化，导入模块与查看 --help 无需 GPU。
"""

import argparse
from pathlib import Path

from fastmcp import FastMCP


def create_mcp_server(toolbox, *, name: str = "scholar-harness-rag"):
    """注册带类型签名的六个原子工具及语料概览，SDK 自动生成 JSON 参数结构。"""
    server = FastMCP(name)

    @server.tool()
    def search_docs(query: str, paper_ids: list[str] | None = None,
                    section_types: list[str] | None = None, top_k: int = 5) -> dict:
        """混合检索论文，返回精排命中、CRAG 过滤记录、引用及低相关改写提示。"""
        return toolbox.search_docs(query, paper_ids=paper_ids,
                                   section_types=section_types, top_k=top_k)

    @server.tool()
    def grep_docs(pattern: str, paper_ids: list[str] | None = None,
                  is_regex: bool = False, max_hits: int = 10) -> dict:
        """按精确字符串或正则查找公式、超参和模型缩写，返回原文及引用。"""
        return toolbox.grep_docs(pattern, paper_ids=paper_ids,
                                 is_regex=is_regex, max_hits=max_hits)

    @server.tool()
    def list_paper_sections(paper_id: str) -> dict:
        """查看论文目录、各节首块与块数，选择后续阅读锚点。"""
        return toolbox.list_paper_sections(paper_id)

    @server.tool()
    def read_doc_window(paper_id: str, chunk_id: str,
                        before: int = 1, after: int = 2) -> dict:
        """读取同一论文锚点前后的有限邻块，逐步展开上下文并保留引用。"""
        return toolbox.read_doc_window(paper_id, chunk_id, before=before, after=after)

    @server.tool()
    def inspect_schema(table_names: list[str] | None = None, keyword: str | None = None,
                       limit: int = 8, sample_rows: int = 2) -> dict:
        """查看表结构与样例；大型表目录可按关键词筛选并限制返回表数。"""
        return toolbox.inspect_schema(table_names=table_names, keyword=keyword,
                                      limit=limit, sample_rows=sample_rows)

    @server.tool()
    def query_sql(sql: str) -> dict:
        """执行只读 SELECT/WITH 查询，返回引用及错误时的结构和自愈提示。"""
        # 工具箱先检查 SQL 白名单，底层 mode=ro 连接再兜底；不能绕过工具箱执行。
        return toolbox.query_sql(sql)

    @server.tool()
    def corpus_info() -> dict:
        """查看数据集、SQL 可用性及当前工具箱轮次已观测的文档/SQL 数量。"""
        return {"dataset": toolbox.dataset, "has_sql": toolbox.has_sql,
                "seen_chunk_count": len(toolbox.seen_chunk_ids),
                "seen_sql_count": len(toolbox.seen_sql_refs)}

    return server


def build_toolbox(dataset: str = "scholar_bench", data_dir: Path | None = None, *,
                  config_path: Path = Path("configs/default.yaml"),
                  retrieval_device: str | None = None):
    """读取本地语料并复用 index_chunks；纯文档数据集允许没有 SQLite 文件。"""
    from scholar_harness.config import load_config
    from scholar_harness.db import ReadOnlySQLiteRunner
    from scholar_harness.retrieval import (
        BGEM3Encoder, BGEReranker, CRAGRelevanceFilter, HybridRetrievalService,
    )
    from scholar_harness.tools import MultiSourceToolbox

    # 仅默认数据根目录缺失时使用共享语料；显式路径错误应直接暴露，避免读错数据。
    root = Path(data_dir) if data_dir is not None else Path("data/processed")
    if data_dir is None and not root.exists():
        root = Path("/home/wzh/scholar-harness-rag/data/processed")
    directory = root if (root / "chunks.jsonl").exists() else root / dataset
    config = load_config(config_path)
    retrieval = HybridRetrievalService(
        encoder=BGEM3Encoder(config.retrieval.embedding_model,
            device=retrieval_device or config.retrieval.embedding_device),
        reranker=BGEReranker(config.retrieval.rerank_model,
            device=retrieval_device or config.retrieval.rerank_device),
        crag_filter=CRAGRelevanceFilter(config.retrieval.crag_high_threshold,
                                      config.retrieval.crag_low_threshold),
    ).build_or_load(directory / "chunks.jsonl", directory / "index_chunks")
    database = directory / f"{dataset}.sqlite"
    # 执行器只打开已有库，不创建文件，也不运行写入或建表语句。
    sql_runner = ReadOnlySQLiteRunner(database, max_rows=config.harness.sql_max_rows,
        timeout_sec=config.harness.sql_timeout_sec) if database.exists() else None
    return MultiSourceToolbox(retrieval, sql_runner, dataset=dataset)


def main(argv=None):
    """解析启动参数后才加载本地模型；stdio 使用管道，HTTP 传输默认只监听回环地址。"""
    parser = argparse.ArgumentParser(description="科研多源检索 MCP 服务")
    parser.add_argument("--dataset", default="scholar_bench")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--retrieval-device")
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    toolbox = build_toolbox(args.dataset, args.data_dir, config_path=args.config,
                            retrieval_device=args.retrieval_device)
    server = create_mcp_server(toolbox)
    # stdio 不接受 host/port；禁用启动横幅，使协议标准输出只含 MCP 消息。
    options = {} if args.transport == "stdio" else {"host": args.host, "port": args.port}
    server.run(transport=args.transport, show_banner=False, **options)


if __name__ == "__main__":
    main()
