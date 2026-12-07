"""导出 B1 稠密检索与 B2 纯 SQL 基线，统一输出 EvalPrediction。"""

from .b1_naive_rag import B1NaiveVectorRAG
from .b2_pure_sql import B2PureTextToSQL

__all__ = ["B1NaiveVectorRAG", "B2PureTextToSQL"]
