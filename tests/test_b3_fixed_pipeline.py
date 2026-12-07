"""B3 离线契约测试：七阶段、一次补检、CRAG 拒答和滑动窗口，费用为零。"""

import json

import numpy as np
import pytest

from scholar_harness.baselines.b3_fixed_pipeline import B3FixedPipelineRAG
from scholar_harness.contracts import EvalQuestion
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.retrieval import CRAGRelevanceFilter, ScoredChunk, SearchDocsResult


STAGES = ["guardrails", "nlu_rewrite", "hybrid_retrieve", "rerank", "reflect",
          "generate", "memory"]


def question(text="How does RAG work?", qid="q1"):
    """构造标准问题，不暴露金标准证据给流水线。"""
    return EvalQuestion(qid=qid, dataset="scholar_bench", split="dev",
                        question=text, gold_answers=["Retrieval grounds generation."])


def client_at(tmp_path, answers):
    """每个测试使用独立磁盘缓存，所有响应均来自脚本而非网络。"""
    return UnifiedLLMClient(provider="mock", scripted_responses=answers,
                            cache=LLMDiskCache(tmp_path / "cache.sqlite3"))


def chunk(chunk_id, text=None):
    """为候选附上极小 RRF 分数，确保 CRAG 实际使用精排分数。"""
    return ScoredChunk(chunk_id=chunk_id, paper_id=f"paper-{chunk_id}",
                       title="Research", section_path="Methods",
                       text=text or chunk_id, final_score=0.01, rrf_score=0.01)


class TinyEncoder:
    """按主题词编码的确定性替身，不加载模型或占用 GPU。"""

    cache_key = "b3-offline-topics-v1"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.array([[1, float("retrieval" in text.lower()),
                          float("pasta" in text.lower())] for text in texts],
                        dtype=np.float32)


class TinyReranker:
    """按正文末行和可选查询查分表，记录每次真正的精排调用。"""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [self.scores.get((query, text.splitlines()[-1]),
                                self.scores.get(text.splitlines()[-1], 0.9))
                for text in texts]


class InMemoryRetrieval:
    """按查询返回固定候选池；真实精排、CRAG 和去重逻辑仍由 B3 执行。"""

    def __init__(self, batches, scores=None):
        self.batches = batches
        self.calls = []
        self.reranker = TinyReranker(scores or {})
        self.crag_filter = CRAGRelevanceFilter()

    def search_docs(self, **arguments):
        self.calls.append(arguments)
        return SearchDocsResult(query=arguments["query"], mode=arguments["mode"],
                                hits=self.batches[arguments["query"]])


def stage_records(result):
    """筛选固定阶段汇总，忽略公共 LLM 明细和补检工具明细。"""
    return [item for item in result.metadata["trace"] if "stage" in item]


def llm_inputs(result):
    """提取改写、自省、生成的用户载荷，核实记忆和证据边界。"""
    return [json.loads(item["messages"][-1]["content"])
            for item in result.metadata["trace"] if item.get("tool") == "llm"]


def test_seven_stages_sufficient_single_pass_grounded_answer(tmp_path):
    """SUFFICIENT 不补检，候选只精排一次，各阶段及调用费用均可追踪。"""
    candidates = [chunk("c1"), chunk("c2"), chunk("noise")]
    retrieval = InMemoryRetrieval({"RAG retrieval": candidates},
                                  {"c1": 0.8, "c2": 0.95, "noise": 0.02})
    client = client_at(tmp_path, ["RAG retrieval", "SUFFICIENT",
                                 "Retrieval grounds generation. [doc:c2]"])
    system = B3FixedPipelineRAG(retrieval, client, top_k=2, candidate_k=3)
    result = system.predict(question("  How\n does\tRAG\x00work?  "))

    assert result.metadata["stages"] == STAGES
    records = stage_records(result)
    assert [record["stage"] for record in records] == STAGES
    assert all(record["latency_ms"] >= 0 for record in records)
    assert records[0]["question"] == "How does RAG work?"
    assert records[2]["candidate_count"] == 3
    assert retrieval.calls == [{"query": "RAG retrieval", "top_k": 3,
        "candidate_k": 3, "mode": "hybrid_no_rerank", "enable_crag": False}]
    assert len(retrieval.reranker.calls) == 1
    assert retrieval.reranker.calls[0][1][0] == "Research\nMethods\nc1"
    ranked = records[3]["result"]
    assert [hit["rerank_score"] for hit in ranked["hits"]] == [0.95, 0.8]
    assert ranked["filtered_out"][0]["chunk_id"] == "noise"
    assert ranked["filtered_out"][0]["reason"] == "below_crag_low_threshold"
    assert not ranked["low_confidence_signal"]
    assert all(hit.rerank_score is None for hit in candidates)  # 不污染粗召回原始对象。
    assert result.retrieved_chunk_ids == ["c2", "c1"]
    assert result.retrieved_doc_ids == ["paper-c2", "paper-c1"]
    assert result.citations == ["[doc:c2]"] and not result.is_unanswerable
    assert result.metadata["filtered_out_count"] == 1
    assert result.metadata["tool_steps"] == 1
    assert not result.metadata["reflect_retried"]
    assert llm_inputs(result)[0]["memory"] == []
    assert [hit["chunk_id"] for hit in llm_inputs(result)[2]["evidence"]] == ["c2", "c1"]
    calls = [item for item in result.metadata["trace"] if item.get("tool") == "llm"]
    assert len(calls) == 3
    assert result.prompt_tokens == sum(item["usage"]["prompt_tokens"] for item in calls)
    assert result.completion_tokens == sum(item["usage"]["completion_tokens"] for item in calls)
    assert result.cost_rmb == 0.0 and result.latency_ms > 0
    assert records[-1]["memory"] == system.memory


def test_reflect_retry_once_merges_deduplicates_and_takes_top_k(tmp_path):
    """补检保留首次证据、合并重复块的较高分，且不产生第二轮自省。"""
    retrieval = InMemoryRetrieval({"initial": [chunk("old"), chunk("shared")],
        "expanded": [chunk("shared"), chunk("new"), chunk("lower"), chunk("noise")]},
        {"old": 0.9, ("initial", "shared"): 0.6,
         ("expanded", "shared"): 0.99, "new": 0.8, "lower": 0.7, "noise": 0.01})
    system = B3FixedPipelineRAG(retrieval, client_at(tmp_path, [
        "initial", "RETRY: expanded", "Combined evidence. [doc:old] [doc:shared]"]),
        top_k=3, candidate_k=4)
    result = system.predict(question())

    assert [call["query"] for call in retrieval.calls] == ["initial", "expanded"]
    assert len(retrieval.reranker.calls) == 2
    assert result.retrieved_chunk_ids == ["shared", "old", "new"]
    assert result.metadata["stages"] == STAGES
    assert result.metadata["reflect_retried"] and result.metadata["tool_steps"] == 2
    assert result.metadata["filtered_out_count"] == 1
    reflect = stage_records(result)[4]
    assert reflect["retry_query"] == "expanded"
    assert reflect["retry"]["retrieve_latency_ms"] >= 0
    assert reflect["retry"]["rerank_result"]["hits"][0]["rerank_score"] == 0.99
    assert len(llm_inputs(result)) == 3
    assert result.cost_rmb == 0.0


@pytest.mark.parametrize("initial", [[chunk("irrelevant")], []])
@pytest.mark.parametrize("reflection", ["SUFFICIENT", "RETRY: "])
def test_crag_empty_evidence_forces_one_retry_then_abstention(tmp_path, initial, reflection):
    """全部丢弃或无候选时，即使模型声称足够，也只补检一次并确定性拒答。"""
    retrieval = InMemoryRetrieval({"initial": initial,
        "How does RAG work?": [chunk("still_irrelevant")]},
        {"irrelevant": 0.01, "still_irrelevant": 0.01})
    system = B3FixedPipelineRAG(retrieval, client_at(tmp_path, [
        "initial", reflection, "Unsupported model guess. [doc:missing]"]))
    result = system.predict(question())

    assert len(retrieval.calls) == 2
    assert len(retrieval.reranker.calls) == (2 if initial else 1)
    assert result.is_unanswerable and result.answer == "UNANSWERABLE"
    assert result.citations == [] and result.retrieved_chunk_ids == []
    assert result.metadata["filtered_out_count"] == len(initial) + 1
    assert result.metadata["reflect_retried"]
    assert stage_records(result)[3]["result"]["low_confidence_signal"]
    assert stage_records(result)[4]["retry"]["rerank_result"]["low_confidence_signal"]
    assert llm_inputs(result)[2]["evidence"] == []
    assert result.metadata["stages"] == STAGES and result.cost_rmb == 0.0


def test_low_confidence_retry_can_recover_even_when_reflect_says_sufficient(tmp_path):
    """低置信信号独立触发一次补检，原始问题可找回被过度改写遗漏的证据。"""
    retrieval = InMemoryRetrieval({"initial": [chunk("noise")],
        "How does RAG work?": [chunk("recovered")]}, {"noise": 0.01})
    result = B3FixedPipelineRAG(retrieval, client_at(tmp_path, [
        "initial", "SUFFICIENT", "Recovered evidence. [doc:recovered]"])).predict(question())
    assert result.retrieved_chunk_ids == ["recovered"]
    assert not result.is_unanswerable and result.metadata["reflect_retried"]
    assert len(retrieval.calls) == 2


def test_memory_window_reaches_rewrite_and_reset_clears_history(tmp_path):
    """多轮传入先前问答、截去最旧轮次；历史快照不随后续内存更新而改变。"""
    retrieval = InMemoryRetrieval({f"query{i}": [chunk("c1")] for i in range(5)})
    answers = [value for i in range(5) for value in (
        f"query{i}", "SUFFICIENT", f"answer{i} [doc:c1]")]
    system = B3FixedPipelineRAG(retrieval, client_at(tmp_path, answers), max_memory_turns=2)
    results = [system.predict(question(f"turn{i}", f"q{i}"), reset_memory=False)
               for i in range(4)]

    assert llm_inputs(results[0])[0]["memory"] == []
    assert llm_inputs(results[1])[0]["memory"] == [
        {"question": "turn0", "answer": "answer0 [doc:c1]"}]
    assert [turn["question"] for turn in llm_inputs(results[3])[0]["memory"]] == ["turn1", "turn2"]
    assert [turn["question"] for turn in system.memory] == ["turn2", "turn3"]
    assert stage_records(results[0])[-1]["memory"] == [
        {"question": "turn0", "answer": "answer0 [doc:c1]"}]
    assert "memory" not in llm_inputs(results[3])[2]  # 历史不能替代本轮证据。
    reset = system.predict(question("new conversation", "q4"))
    assert llm_inputs(reset)[0]["memory"] == []
    assert system.memory == [{"question": "new conversation", "answer": "answer4 [doc:c1]"}]


@pytest.mark.parametrize("text", ["", " \n\t\x00\x7f "])
def test_empty_guardrail_abstains_without_calls(tmp_path, text):
    """空输入在护栏提前返回，不检索、不调用模型，也不追加无效记忆。"""
    retrieval = InMemoryRetrieval({})
    system = B3FixedPipelineRAG(retrieval, client_at(tmp_path, []))
    result = system.predict(question(text))
    assert result.is_unanswerable and result.metadata["stages"] == ["guardrails"]
    assert retrieval.calls == [] and system.memory == []
    assert result.prompt_tokens == result.completion_tokens == result.cost_rmb == 0
    assert result.metadata["tool_steps"] == 0


def test_long_guardrail_empty_rewrite_fallback_and_disabled_memory(tmp_path):
    """超长输入截断，空改写回退原问题；零轮窗口不积累历史。"""
    cleaned = "Q" * 8000
    retrieval = InMemoryRetrieval({cleaned: [chunk("c1")]})
    system = B3FixedPipelineRAG(retrieval, client_at(tmp_path, [
        "  ", "SUFFICIENT", "Answer. [doc:c1]"]), max_memory_turns=0)
    result = system.predict(question("Q" * 9000))
    assert stage_records(result)[0]["truncated"]
    assert result.metadata["rewritten_query"] == cleaned
    assert llm_inputs(result)[2]["question"] == cleaned
    assert system.memory == []


@pytest.mark.parametrize("corpus_file", ["flattened_chunks.jsonl", "chunks.jsonl"])
def test_from_data_uses_local_encoder_and_separate_corpus_index(tmp_path, monkeypatch, corpus_file):
    """真实 FTS/FAISS 建索引，编码和精排用替身；两个文件可独立选择。"""
    for filename, chunk_id in [("flattened_chunks.jsonl", "table"), ("chunks.jsonl", "body")]:
        (tmp_path / filename).write_text(chunk(chunk_id, "retrieval").model_dump_json() + "\n",
                                         encoding="utf-8")
    encoder, reranker = TinyEncoder(), TinyReranker({"retrieval": 0.95})
    kwargs = {} if corpus_file == "flattened_chunks.jsonl" else {"corpus_file": corpus_file}
    expected = "table" if corpus_file == "flattened_chunks.jsonl" else "body"
    system = B3FixedPipelineRAG.from_data(tmp_path, client_at(tmp_path, [
        "retrieval", "SUFFICIENT", f"Supported. [doc:{expected}]"]),
        encoder=encoder, reranker=reranker, **kwargs)
    calls = []
    for name in ("sparse", "dense"):
        original = getattr(system.retrieval, name).search

        def counted(*args, name=name, original=original, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(getattr(system.retrieval, name), "search", counted)
    result = system.predict(question())
    assert result.retrieved_chunk_ids == [expected]
    assert result.citations == [f"[doc:{expected}]"]
    assert calls == ["sparse", "dense"] and len(reranker.calls) == 1
    assert encoder.calls == 2  # 一次建库、一次查询，精排阶段不会重新编码查询。
    assert (tmp_path / f"index_b3_{corpus_file.removesuffix('.jsonl')}").is_dir()
    assert result.cost_rmb == 0.0
