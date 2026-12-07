"""为同一检索服务提供 FastAPI 接口和标准库 HTTP 客户端。

先 build_or_load，再把服务传给 create_app；模块级 app 未配置索引，导入时不加载模型。"""

import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .types import ChunkRecord, SearchDocsResult


class SearchRequest(BaseModel):
    """HTTP 检索参数，包含可选论文/章节过滤、消融模式和 CRAG 开关。"""
    query: str
    paper_ids: list[str] | None = None
    section_types: list[str] | None = None
    top_k: int = 5
    candidate_k: int = 25
    mode: str = "hybrid_rerank"
    enable_crag: bool | None = None


class GrepRequest(BaseModel):
    """HTTP 精确查找参数，可在指定论文范围内使用子串或正则匹配。"""
    pattern: str
    paper_ids: list[str] | None = None
    is_regex: bool = False
    max_hits: int = 20


def create_app(service=None) -> FastAPI:
    """将已准备的检索服务绑定到 FastAPI；未就绪的请求统一返回 503。"""
    app = FastAPI(title="Scholar Hybrid Retrieval")
    app.state.service = service

    def ready():
        """取得当前服务并检查稠密索引已加载，避免请求落入未初始化实例。"""
        current = app.state.service
        if current is None or current.dense is None or current.dense.index is None:
            raise HTTPException(status_code=503, detail="Retrieval index is not loaded")
        return current

    @app.get("/health")
    def health():
        """报告已就绪状态与块总数。"""
        current = ready()
        return {"status": "ok", "chunks": len(current.dense.chunks)}

    @app.post("/search", response_model=SearchDocsResult)
    def search(request: SearchRequest):
        """按请求字段调用检索链，并用响应模型统一序列化。"""
        return ready().search_docs(**request.model_dump())

    @app.post("/grep", response_model=list[ChunkRecord])
    def grep(request: GrepRequest):
        """返回匹配原文块，便于查公式、缩写或精确数值。"""
        return ready().grep_docs(**request.model_dump())

    @app.get("/window", response_model=list[ChunkRecord])
    def window(paper_id: str, chunk_id: str, before: int = 1, after: int = 2):
        """按论文和锚点读取前后窗口。"""
        return ready().read_doc_window(paper_id, chunk_id, before, after)

    @app.get("/sections")
    def sections(paper_id: str):
        """列出指定论文的章节概况。"""
        return ready().list_paper_sections(paper_id)

    return app


class RemoteHybridRetrievalClient:
    """用与本地服务相同的方法调用远程检索，适用于模型与应用分机部署。"""
    def __init__(self, base_url: str, timeout=120):
        """统一移除端点尾部斜杠，并保存请求超时。"""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path, payload=None, params=None):
        """有 payload 时发送 JSON POST，否则发送 GET；查询参数统一做 URL 编码。"""
        url = self.base_url + path
        if params is not None:
            url += "?" + urlencode(params)
        request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def search_docs(self, query, paper_ids=None, section_types=None, top_k=5,
                    candidate_k=25, mode="hybrid_rerank", enable_crag=None) -> SearchDocsResult:
        """请求远程检索并还原为 SearchDocsResult，便于本地/远程互换。"""
        return SearchDocsResult.model_validate(self._request("/search", dict(
            query=query, paper_ids=paper_ids, section_types=section_types, top_k=top_k,
            candidate_k=candidate_k, mode=mode, enable_crag=enable_crag)))

    def grep_docs(self, pattern, paper_ids=None, is_regex=False, max_hits=20):
        """请求远程精确查找，并逐条验证为原文块。"""
        return [ChunkRecord.model_validate(item) for item in self._request("/grep", dict(
            pattern=pattern, paper_ids=paper_ids, is_regex=is_regex, max_hits=max_hits))]

    def read_doc_window(self, paper_id, chunk_id, before=1, after=2):
        """通过 GET 查询参数读取指定论文的邻近块。"""
        return [ChunkRecord.model_validate(item) for item in self._request("/window", params=dict(
            paper_id=paper_id, chunk_id=chunk_id, before=before, after=after))]

    def list_paper_sections(self, paper_id):
        """请求远程论文章节目录。"""
        return self._request("/sections", params={"paper_id": paper_id})


app = create_app()
