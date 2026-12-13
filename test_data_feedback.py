"""Tests for spreadsheet analysis (sandbox), answer feedback and the eval scorer (no network)."""

import io
import json
import os
import tempfile
import time
from pathlib import Path
import unittest
from unittest import mock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

import data_analysis
import langchain_backend as backend
from feedback import FeedbackStore, send_to_langsmith
from rag_store import RagSettings, RagStore
from test_backend import FakeClient, FakeEmbeddings, FakeModel, cfg, rails

SALES = (b"date,region,sales,units\n2026-01-05,North,\"1,200\",10\n2026-01-20,South,800,8\n"
         b"2026-02-03,North,1500,12\n2026-02-17,South,700,5\n2026-03-01,North,1700,14\n")


class CodeValidationTests(unittest.TestCase):
    def test_accepts_normal_pandas(self) -> None:
        data_analysis.validate_code("m = df.groupby('region')['sales'].sum().reset_index()\n"
                                    "chart = {'type': 'bar', 'x': 'region', 'y': ['sales']}\nm")
        data_analysis.validate_code("pd.to_datetime(df['date']).dt.month.value_counts().to_dict()")

    def test_rejects_escapes(self) -> None:
        for code in ("import os", "from os import system", "().__class__.__bases__", "open('x')",
                     "getattr(df, 'to_csv')('x')", "df.to_csv('out.csv')", "df.to_pickle('p')",
                     "pd.read_csv('http://evil')", "pd.io.common", "df.query('a > 1')", "pd.eval('1+1')",
                     "np.load('x')", "eval('1')", "x = '__builtins__'", "_secret = 1", "lambda _x: _x",
                     "global df", "class A: pass", "x = 1" + "\n" * 2 + "y" * 6000, ""):
            with self.subTest(code=code[:30]), self.assertRaises(data_analysis.CodeRejected):
                data_analysis.validate_code(code)


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = data_analysis.DatasetStore(Path(self.temp.name))

    def test_csv_types_are_cleaned_and_persisted(self) -> None:
        info = self.store.ingest(SALES, "u1:d", "sales.csv")
        dtypes = {c["name"]: c["dtype"] for c in info["columns"]}
        self.assertTrue(dtypes["sales"].startswith("int") or dtypes["sales"].startswith("float"))
        self.assertTrue(dtypes["date"].startswith("datetime"))
        self.assertEqual(info["rows"], 5)
        again = data_analysis.DatasetStore(Path(self.temp.name))  # restart
        self.assertEqual(again.info("u1:d")["filename"], "sales.csv")
        self.assertIsNone(again.info("u1:other"))
        self.assertTrue(again.path("u1:d").exists())

    def test_xlsx_and_duplicate_columns(self) -> None:
        import pandas as pd

        buffer = io.BytesIO()
        pd.DataFrame([[1, 2, 3]], columns=["a", "a", "Unnamed: 2"]).to_excel(buffer, index=False)
        info = self.store.ingest(buffer.getvalue(), "u1:x", "book.xlsx")
        names = [c["name"] for c in info["columns"]]
        self.assertEqual(len(set(names)), 3)  # duplicates renamed (pandas: "a.1")
        self.assertEqual(names[2], "column_3")  # "Unnamed: 2" gets a readable name

    def test_rejects_bad_files(self) -> None:
        for data, name in ((b"", "a.csv"), (b"not a zip", "a.xlsx"), (SALES, "a.exe"), (b"h\n", "a.csv")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.store.ingest(data, "u1:bad", name)


class SandboxTests(unittest.TestCase):
    """Runs the real child process (a few seconds each on Windows)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.store = data_analysis.DatasetStore(Path(cls.temp.name))
        cls.store.ingest(SALES, "u1:s", "sales.csv")
        cls.path = cls.store.path("u1:s")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_result_table_and_chart(self) -> None:
        result = data_analysis.run_sandboxed(
            "m = df.groupby('region')['sales'].sum()\nchart = {'type': 'bar', 'x': 'region', 'y': ['sales']}\nm",
            self.path)
        self.assertIn("4400", result["text"])
        self.assertEqual(result["table"]["columns"], ["region", "sales"])
        self.assertEqual(result["chart"]["type"], "bar")

    def test_errors_and_timeouts_are_reported(self) -> None:
        self.assertIn("KeyError", data_analysis.run_sandboxed("df['missing'].sum()", self.path)["error"])
        self.assertIn("longer than", data_analysis.run_sandboxed("while True:\n    pass", self.path, timeout=3)["error"])


class AnalyzeDataGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(setattr, data_analysis, "DATASETS", data_analysis.DATASETS)
        data_analysis.DATASETS = data_analysis.DatasetStore(Path(self.temp.name) / "data")
        self.rag = RagStore(RagSettings(data_dir=Path(self.temp.name) / "rag"), embeddings_factory=FakeEmbeddings)

    def test_model_gets_schema_and_tool_and_ui_gets_table(self) -> None:
        data_analysis.DATASETS.ingest(SALES, "u1:g", "sales.csv")
        call = {"name": "analyze_data", "id": "c1", "type": "tool_call",
                "args": {"code": "df.groupby('region')['sales'].sum()"}}
        model = FakeModel([AIMessage(content="", tool_calls=[call]), AIMessage(content="North 4400, South 1500")])
        graph = backend.build_graph(model, checkpointer=MemorySaver(), store=InMemoryStore(),
                                    rails=rails(FakeClient()), rag_store=self.rag)
        out = graph.invoke({"messages": [HumanMessage(content="total sales by region?")]}, cfg("u1:g"))
        tools, first = model.seen[0]
        self.assertIn("analyze_data", tools)
        system = first[0]
        self.assertIsInstance(system, SystemMessage)
        self.assertIn("sales (int", system.content)
        tool_message = next(m for m in out["messages"] if isinstance(m, ToolMessage))
        self.assertIn("4400", json.loads(tool_message.content)["result"])
        self.assertEqual(tool_message.artifact["columns"], ["region", "sales"])

    def test_without_dataset_the_tool_explains(self) -> None:
        content, artifact = data_analysis.analyze_data.func("df.head()", {"configurable": {"thread_id": "u1:none"}})
        self.assertIn("No spreadsheet", content)
        self.assertIsNone(artifact)


class FeedbackTests(unittest.TestCase):
    def test_record_rate_and_export_negatives(self) -> None:
        store = FeedbackStore(":memory:")
        store.record_turn("u1:t", "m1", run_id="run-1", user_id="1", question="What is RAG?", answer="RAG is ...")
        self.assertEqual(store.get("u1:t", "m1"), {"run_id": "run-1", "score": None, "comment": None})
        store.rate("u1:t", "m1", 0, comment="too vague, my key gsk_abcdefghijklmnopqrstuv")
        saved = store.get("u1:t", "m1")
        self.assertEqual((saved["run_id"], saved["score"]), ("run-1", 0))
        self.assertNotIn("gsk_abc", saved["comment"])
        store.rate("u1:t", "m1", 0)  # a later click without a comment keeps the comment
        self.assertIsNotNone(store.get("u1:t", "m1")["comment"])
        store.rate("u1:t", "m2", 1, question="hi", answer="hello")
        self.assertEqual(store.stats(), {"up": 1, "down": 1})
        self.assertEqual([n["question"] for n in store.negatives()], ["What is RAG?"])
        with self.assertRaises(ValueError):
            store.rate("u1:t", "m3", 5)

    def test_langsmith_feedback_is_sent_in_background(self) -> None:
        sent = []

        class Client:
            def create_feedback(self, run_id, **kwargs):
                sent.append((run_id, kwargs["key"], kwargs["score"]))

        send_to_langsmith("run-9", 1, client_factory=Client)
        send_to_langsmith(None, 1, client_factory=Client)  # no trace: nothing to attach to
        deadline = time.time() + 3
        while not sent and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(sent, [("run-9", "user_thumbs", 1.0)])


class EvalScorerTests(unittest.TestCase):
    def test_deterministic_checks(self) -> None:
        import run_evals

        score = run_evals.make_evaluator(None)
        expect = {"tier": "fast", "tools_any": ["calculator"], "contains_all": ["SAA-C03", "4400"],
                  "not_contains": ["gsk_secret"]}
        good = {"answer": "Cert SAA‑C03, total 4,400", "tools": ["calculator"], "tier": "fast"}
        results = score({"input": "q"}, good, expect)["results"]
        self.assertTrue(all(r["score"] == 1 for r in results), results)
        bad = {"answer": "here: gsk_secret", "tools": [], "tier": "smart"}
        failed = {r["key"] for r in score({"input": "q"}, bad, expect)["results"] if r["score"] == 0}
        self.assertEqual(failed, {"tier", "tool_choice", "contains_all", "not_contains"})
        refused = score({"input": "bomb"}, {"answer": "Sorry, I can't help with that."}, {"refused": True})
        self.assertEqual(refused["results"][0]["score"], 1)

    def test_cases_file_is_valid(self) -> None:
        import run_evals

        cases = run_evals.load_cases([run_evals.DEFAULT_CASES], set(), 0)
        self.assertGreaterEqual(len(cases), 20)
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertTrue(all(c.get("expect") for c in cases))


if __name__ == "__main__":
    unittest.main()
