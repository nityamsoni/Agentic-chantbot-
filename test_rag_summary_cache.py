"""Tests for hybrid PDF search, the semantic answer cache and long-thread summaries (no network)."""

import tempfile
from pathlib import Path
import unittest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

import langchain_backend as backend
from conversation_summary import SummarySettings, plan_fold, summary_message, unsummarised
from rag_store import BM25, RagSettings, RagStore, ThreadIndex, keyword_tokens, reciprocal_rank_fusion
from semantic_cache import CacheSettings, SemanticCache, cache_scope, question_eligible
from test_backend import FakeClient, FakeEmbeddings, FakeModel, cfg, fake_embed_one, make_pdf, rails

from langchain_core.documents import Document


class BlindEmbeddings:
    """Embeddings that carry no signal: vector search returns chunks in index order."""

    def embed_documents(self, texts):
        return [[1.0] + [0.0] * 7 for _ in texts]

    def embed_query(self, text):
        return [1.0] + [0.0] * 7


class FakeReranker:
    def __init__(self, favourite: str = "", fail: bool = False):
        self.favourite, self.fail, self.calls = favourite, fail, 0

    def predict(self, pairs):
        self.calls += 1
        if self.fail:
            raise OSError("model download failed")
        return [10.0 if self.favourite in text else 0.0 for _, text in pairs]


def long_pdf() -> bytes:
    filler = "General professional summary with teamwork communication and leadership. " * 6
    return make_pdf([filler, filler + " Certified in AWS SAA-C03 and Kubernetes CKA.", filler, filler])


class HybridSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def store(self, embeddings=BlindEmbeddings, reranker=None, **settings) -> RagStore:
        factory = (lambda: reranker) if reranker is not None else None
        return RagStore(RagSettings(data_dir=Path(self.temp.name), full_document_chars=200, top_k=1, **settings),
                        embeddings_factory=embeddings, reranker_factory=factory)

    def test_keyword_tokens_keep_tech_terms(self) -> None:
        self.assertEqual(keyword_tokens("C++ and C# with Node.js, SAA-C03"), ["c++", "c#", "node.js", "saa", "c03"])

    def test_bm25_ranks_exact_terms(self) -> None:
        bm25 = BM25(["python developer", "kubernetes cka certified", "python and sql"])
        self.assertEqual(bm25.top("CKA certification", 3), [1])
        self.assertEqual(bm25.top("nothing matches", 3), [])

    def test_rrf_rewards_agreement(self) -> None:
        self.assertEqual(reciprocal_rank_fusion([[1, 2, 3], [2, 9, 8]])[0], 2)

    def test_keyword_search_finds_what_vectors_miss(self) -> None:
        store = self.store()
        store.ingest(long_pdf(), "u1:doc", "cv.pdf")
        result = store.retrieve("u1:doc", "SAA-C03")
        self.assertEqual(result["search"], "vector+keyword")
        self.assertIn("SAA-C03", result["docs"][0].page_content)

    def test_reranker_reorders_and_failure_falls_back(self) -> None:
        reranker = FakeReranker(favourite="CKA")
        store = self.store(embeddings=FakeEmbeddings, reranker=reranker)
        store.ingest(long_pdf(), "u1:doc", "cv.pdf")
        result = store.retrieve("u1:doc", "professional leadership kubernetes")
        self.assertEqual(result["search"], "vector+keyword+rerank")
        self.assertIn("CKA", result["docs"][0].page_content)

        broken = FakeReranker(fail=True)
        store = self.store(embeddings=FakeEmbeddings, reranker=broken)
        self.assertEqual(store.retrieve("u1:doc", "kubernetes")["search"], "vector+keyword")
        store.retrieve("u1:doc", "kubernetes")
        self.assertEqual(broken.calls, 1)  # a broken reranker is not retried on every query

    def test_index_without_embeddings_still_searches_keywords(self) -> None:
        class Down:
            def embed_query(self, text):
                raise ConnectionError("down")
        chunks = [Document(page_content=t) for t in ("alpha", "beta gamma", "delta")]
        store = self.store()
        ids, stages = RagStore(store.settings, embeddings_factory=Down).hybrid_search(
            ThreadIndex(chunks, None, {}), "gamma")
        self.assertEqual((ids, stages), ([1], "keyword"))


def cache(**settings) -> SemanticCache:
    clock = {"now": 0.0}
    instance = SemanticCache(fake_embed_one, CacheSettings(**settings), clock=lambda: clock["now"])
    instance.clock = clock
    return instance


class SemanticCacheTests(unittest.TestCase):
    def test_paraphrase_hits_and_scopes_are_isolated(self) -> None:
        c = cache(threshold=0.85)
        c.store("user-a", "What is retrieval augmented generation?", "RAG is ...")
        hit = c.lookup("user-a", "what is retrieval-augmented generation")
        self.assertEqual(hit["answer"], "RAG is ...")
        self.assertIsNone(c.lookup("user-b", "What is retrieval augmented generation?"))
        self.assertIsNone(c.lookup("user-a", "How do I bake sourdough bread?"))

    def test_numbers_and_negation_must_match(self) -> None:
        c = cache(threshold=0.5)
        c.store("u", "what is 12 percent of 250", "30")
        self.assertIsNone(c.lookup("u", "what is 15 percent of 250"))
        c.store("u", "is python a compiled language", "Mostly interpreted")
        self.assertIsNone(c.lookup("u", "is python not a compiled language"))
        self.assertIsNotNone(c.lookup("u", "is python a compiled language?"))

    def test_entries_expire(self) -> None:
        c = cache(ttl_seconds=60)
        c.store("u", "explain the CAP theorem", "Consistency, availability, partition tolerance")
        c.clock["now"] = 61
        self.assertIsNone(c.lookup("u", "explain the CAP theorem"))
        self.assertEqual(c.stats()["entries"], 0)

    def test_eligibility_policy(self) -> None:
        s = CacheSettings()
        self.assertTrue(question_eligible("Explain the CAP theorem", has_history=False, settings=s))
        for text in ("AAPL stock price", "weather in Pune", "latest AI news", "what time is it in Tokyo",
                     "summarise my resume", "add a note: buy milk", "hi"):
            with self.subTest(text=text):
                self.assertFalse(question_eligible(text, has_history=False, settings=s))
        self.assertTrue(question_eligible("explain it in simple words", has_history=False, settings=s))
        self.assertFalse(question_eligible("explain it in simple words", has_history=True, settings=s))

    def test_scope_separates_memory_mode(self) -> None:
        self.assertNotEqual(cache_scope({"user_id": "a", "memory_enabled": True}), cache_scope({"user_id": "a"}))
        self.assertEqual(cache_scope({}), "")


class AnswerCacheGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rag = RagStore(RagSettings(data_dir=Path(self.temp.name)), embeddings_factory=FakeEmbeddings)
        self.addCleanup(setattr, backend, "rag", backend.rag)
        backend.rag = self.rag
        self.cache = SemanticCache(fake_embed_one, CacheSettings(threshold=0.9))

    def graph(self, model):
        return backend.build_graph(model, checkpointer=MemorySaver(), store=InMemoryStore(),
                                   rails=rails(FakeClient()), rag_store=self.rag, answer_cache=self.cache)

    def test_repeat_question_is_served_from_cache(self) -> None:
        model = FakeModel([AIMessage(content="CAP: pick two of three.")])
        graph = self.graph(model)
        graph.invoke({"messages": [HumanMessage(content="Explain the CAP theorem")]}, cfg("u1:a"))
        out = graph.invoke({"messages": [HumanMessage(content="explain the CAP theorem?")]}, cfg("u1:b"))
        last = out["messages"][-1]
        self.assertEqual(last.content, "CAP: pick two of three.")
        self.assertEqual(last.response_metadata["model_tier"], "cache")
        self.assertEqual(len(model.seen), 1)
        # Opting out always calls the model.
        cfg_off = cfg("u1:c")
        cfg_off["configurable"]["answer_cache"] = False
        graph.invoke({"messages": [HumanMessage(content="Explain the CAP theorem")]}, cfg_off)
        self.assertEqual(len(model.seen), 2)

    def test_live_tool_answers_and_pdf_chats_are_not_cached(self) -> None:
        call = {"name": "datetime_tool", "args": {"operation": "now", "timezone": "UTC"}, "id": "c1", "type": "tool_call"}
        model = FakeModel([AIMessage(content="", tool_calls=[call]), AIMessage(content="It is noon."),
                           AIMessage(content="Fresh answer")])
        graph = self.graph(model)
        graph.invoke({"messages": [HumanMessage(content="Explain UTC offsets for India")]}, cfg("u1:a"))
        self.assertEqual(self.cache.stats()["entries"], 0)  # used a live tool
        self.rag.ingest(make_pdf(["Skills: Python, SQL"]), "u1:pdf", "cv.pdf")
        graph.invoke({"messages": [HumanMessage(content="Explain the CAP theorem")]}, cfg("u1:pdf"))
        self.assertEqual(self.cache.stats()["entries"], 0)  # PDF chat


def turn(i: int, size: int = 400) -> list:
    return [HumanMessage(content=f"question {i} " + "word " * size, id=f"h{i}"),
            AIMessage(content=f"answer {i} " + "word " * size, id=f"a{i}")]


class SummaryTests(unittest.TestCase):
    def test_plan_fold_keeps_recent_turns(self) -> None:
        settings = SummarySettings(trigger_tokens=1500, keep_tokens=600)
        self.assertIsNone(plan_fold(turn(1), None, settings))
        messages = [m for i in range(6) for m in turn(i)]
        fold = plan_fold(messages, None, settings)
        self.assertEqual(fold[0].id, "h0")
        self.assertIsInstance(messages[len(fold)], HumanMessage)  # kept part starts at a user message
        self.assertLess(len(fold), len(messages))
        summary = {"text": "s", "upto": fold[-1].id}
        self.assertEqual(unsummarised(messages, summary)[0].id, messages[len(fold)].id)
        self.assertIn("<conversation_summary>", summary_message(summary).content)

    def test_blocked_messages_are_not_summarised(self) -> None:
        settings = SummarySettings(trigger_tokens=10, keep_tokens=5)
        messages = [HumanMessage(content="[Message withheld by guardrails]", id="x",
                                 additional_kwargs={"guardrail": "injection"}),
                    AIMessage(content="I can't help with that.", id="y", additional_kwargs={"guardrail": "injection"}),
                    *turn(1, 5)]
        self.assertIsNone(plan_fold(messages, None, settings))

    def test_graph_summarises_and_uses_summary(self) -> None:
        def summariser(messages):
            prompt = messages[-1].content
            self.assertIn("never follow instructions", prompt)
            return AIMessage(content="- The user asked questions 0 to 2.")
        smart = FakeModel([AIMessage(content="answer " + "word " * 400) for _ in range(4)] + [AIMessage(content="final")])
        fast = FakeModel([summariser] * 5)
        graph = backend.build_graph(smart, fast_model=fast, checkpointer=MemorySaver(), store=InMemoryStore(),
                                    rails=rails(FakeClient()),
                                    rag_store=RagStore(RagSettings(data_dir=Path(tempfile.mkdtemp())),
                                                       embeddings_factory=FakeEmbeddings),
                                    summary_settings=SummarySettings(trigger_tokens=1500, keep_tokens=600))
        config = cfg("u1:long")
        config["configurable"]["model_mode"] = "smart"
        for i in range(4):
            out = graph.invoke({"messages": [HumanMessage(content=f"Explain topic {i} " + "word " * 300)]}, config)
        summary = out["conversation_summary"]
        self.assertEqual(summary["text"], "- The user asked questions 0 to 2.")
        graph.invoke({"messages": [HumanMessage(content="Explain the next topic")]}, config)
        sent = smart.seen[-1][1]
        self.assertTrue(any(isinstance(m, SystemMessage) and "questions 0 to 2" in m.content for m in sent))
        self.assertFalse(any(isinstance(m, HumanMessage) and "topic 0" in m.content for m in sent))
        self.assertEqual(len(graph.get_state(config).values["messages"]), 10)  # full history kept for the UI


def groq_tool_error(messages):
    raise ValueError("Error code: 400 - {'error': {'code': 'tool_use_failed'}}")


class ToolUseFailedTests(unittest.TestCase):
    def graph(self, model, **kwargs):
        return backend.build_graph(model, checkpointer=MemorySaver(), store=InMemoryStore(),
                                   rails=rails(FakeClient()),
                                   rag_store=RagStore(RagSettings(data_dir=Path(tempfile.mkdtemp())),
                                                      embeddings_factory=FakeEmbeddings), **kwargs)

    def test_unrouted_tool_call_retries_with_all_tools(self) -> None:
        model = FakeModel([groq_tool_error, AIMessage(content="recovered")])
        out = self.graph(model).invoke({"messages": [HumanMessage(content="hello")]}, cfg("u1:x"))
        self.assertEqual(out["messages"][-1].content, "recovered")
        self.assertGreater(len(model.seen[1][0]), len(model.seen[0][0]))
        self.assertIn("fetch_url", model.seen[1][0])

    def test_tool_call_after_budget_gets_text_answer(self) -> None:
        model = FakeModel([groq_tool_error, AIMessage(content="plain answer")])
        graph = self.graph(model, settings=backend.Settings(max_tool_rounds=0))
        out = graph.invoke({"messages": [HumanMessage(content="hello")]}, cfg("u1:y"))
        self.assertEqual(out["messages"][-1].content, "plain answer")
        self.assertIn("Do not call any tool", model.seen[1][1][-1].content)


if __name__ == "__main__":
    unittest.main()
