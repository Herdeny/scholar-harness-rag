"""导出 B1 到 B4 基线，统一输出 EvalPrediction。"""

from .b1_naive_rag import B1NaiveVectorRAG
from .b2_pure_sql import B2PureTextToSQL
from .b3_fixed_pipeline import B3FixedPipelineRAG
from .b4_dynamic_harness import B4DynamicHarnessRAG

__all__ = ["B1NaiveVectorRAG", "B2PureTextToSQL", "B3FixedPipelineRAG", "B4DynamicHarnessRAG"]
