"""FastAPI adapter and standard-library HTTP client for the same local service.

    app = create_app(HybridRetrievalService().build_or_load(chunks, index_dir))
    uvicorn.run(app, host="127.0.0.1", port=8765)

The module-level app is intentionally unconfigured; importing it loads no models.
"""

import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .types import ChunkRecord, SearchDocsResult


class SearchRequest(BaseModel):
    query: str
    paper_ids: list[str] | None = None
    section_types: list[str] | None = None
    top_k: int = Field(default=5, ge=1)
    candidate_k: int = Field(default=25, ge=1)
    mode: str = "hybrid_rerank"
    enable_crag: bool | None = None


class GrepRequest(BaseModel):
    pattern: str
    paper_ids: list[str] | None = None
    is_regex: bool = False
    max_hits: int = Field(default=20, ge=1)


def create_app(service=None) -> FastAPI:
    app = FastAPI(title="Scholar Hybrid Retrieval")
    app.state.service = service

    def ready():
        current = app.state.service
        if current is None or current.dense is None or current.dense.index is None:
            raise HTTPException(status_code=503, detail="Retrieval index is not loaded")
        return current

    @app.get("/health")
    def health():
        current = ready()
        return {"status": "ok", "chunks": len(current.dense.chunks)}

    @app.post("/search", response_model=SearchDocsResult)
    def search(request: SearchRequest):
        try:
            return ready().search_docs(**request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/grep", response_model=list[ChunkRecord])
    def grep(request: GrepRequest):
        try:
            return ready().grep_docs(**request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/window", response_model=list[ChunkRecord])
    def window(paper_id: str, chunk_id: str, before: int = Query(1, ge=0), after: int = Query(2, ge=0)):
        return ready().read_doc_window(paper_id, chunk_id, before, after)

    @app.get("/sections")
    def sections(paper_id: str):
        return ready().list_paper_sections(paper_id)

    return app


class RemoteHybridRetrievalClient:
    def __init__(self, base_url: str, timeout=120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path, payload=None, params=None):
        url = self.base_url + path
        if params is not None:
            url += "?" + urlencode(params)
        request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def search_docs(self, query, paper_ids=None, section_types=None, top_k=5,
                    candidate_k=25, mode="hybrid_rerank", enable_crag=None) -> SearchDocsResult:
        return SearchDocsResult.model_validate(self._request("/search", dict(
            query=query, paper_ids=paper_ids, section_types=section_types, top_k=top_k,
            candidate_k=candidate_k, mode=mode, enable_crag=enable_crag)))

    def grep_docs(self, pattern, paper_ids=None, is_regex=False, max_hits=20):
        return [ChunkRecord.model_validate(item) for item in self._request("/grep", dict(
            pattern=pattern, paper_ids=paper_ids, is_regex=is_regex, max_hits=max_hits))]

    def read_doc_window(self, paper_id, chunk_id, before=1, after=2):
        return [ChunkRecord.model_validate(item) for item in self._request("/window", params=dict(
            paper_id=paper_id, chunk_id=chunk_id, before=before, after=after))]

    def list_paper_sections(self, paper_id):
        return self._request("/sections", params={"paper_id": paper_id})


app = create_app()
