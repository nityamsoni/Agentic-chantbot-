"""Tests for agent tools, routing, caching, the tool gate and human approval (no network)."""

import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest import mock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

import agent_tools
import langchain_backend as backend
from rag_store import RagSettings, RagStore
from test_backend import FakeClient, FakeEmbeddings, FakeModel, cfg, rails


class CalculatorTests(unittest.TestCase):
    def calc(self, expression):
        return agent_tools.calculator.invoke({"expression": expression})

    def test_math(self) -> None:
        self.assertEqual(self.calc("2^10")["result"], 1024)
        self.assertEqual(self.calc("mean([2, 4, 9])")["result"], 5)
        self.assertAlmostEqual(self.calc("1000*(1+0.07)**10")["result"], 1967.1513572895665, places=6)
        self.assertEqual(self.calc("sqrt(144) + factorial(5)")["result"], 132)

    def test_rejects_code_and_huge_numbers(self) -> None:
        for expression in ("__import__('os').system('dir')", "().__class__", "open('x')", "9**9**9",
                           "factorial(10000)", "[1]*10**9", "lambda: 1", "1/0", ""):
            with self.subTest(expression=expression):
                self.assertIn("error", self.calc(expression))


class SafetyTests(unittest.TestCase):
    def test_ssrf_blocked(self) -> None:
        for url in ("http://localhost/admin", "http://127.0.0.1:8501", "http://169.254.169.254/latest/meta-data",
                    "http://10.0.0.5", "http://[::1]/", "file:///etc/passwd", "ftp://example.org",
                    "http://user:pw@8.8.8.8/", "http://8.8.8.8:22/", "http://printer.local/"):
            with self.subTest(url=url):
                self.assertIsNotNone(agent_tools.check_public_url(url))
        self.assertIsNone(agent_tools.check_public_url("https://8.8.8.8/"))

    def test_fetch_url_refuses_internal_targets(self) -> None:
        self.assertIn("error", agent_tools.fetch_url.invoke({"url": "http://127.0.0.1:8501/"}))

    def test_html_to_text_drops_scripts(self) -> None:
        title, text = agent_tools.html_to_text(
            "<html><head><title>Hi</title><script>steal()</script></head><body><nav>menu</nav>"
            "<p>Hello <b>world</b></p><style>.x{}</style><p>Second</p></body></html>")
        self.assertEqual(title, "Hi")
        self.assertIn("Hello world", text)
        self.assertNotIn("steal", text)
        self.assertNotIn("menu", text)

    def test_argument_validation(self) -> None:
        self.assertIn("error", agent_tools.currency_convert.invoke({"amount": 5, "from_currency": "US", "to_currency": "INR"}))
        self.assertIn("error", agent_tools.get_weather.invoke({"location": "<script>"}))
        self.assertIn("error", json.loads(agent_tools.get_stock_price.invoke({"symbol": "DROP TABLE"})))

    def test_datetime(self) -> None:
        tool = agent_tools.datetime_tool
        self.assertEqual(tool.invoke({"operation": "add_days", "date": "2026-01-30", "days": 2})["result"], "2026-02-01")
        self.assertEqual(tool.invoke({"operation": "days_between", "date": "2026-01-01", "end_date": "2026-12-25"})["days"], 358)
        converted = tool.invoke({"operation": "convert", "timezone": "IST", "to_timezone": "America/New_York",
                                 "date": "2026-06-01", "time_hhmm": "21:30"})
        self.assertEqual(converted["to"], "2026-06-01 12:00 America/New_York")
        self.assertIn("error", tool.invoke({"operation": "now", "timezone": "Mars/Base"}))


class CacheAndRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        agent_tools.CACHE.clear()

    def test_weather_is_cached_and_errors_are_not(self) -> None:
        responses = [
            {"results": [{"name": "Pune", "admin1": "Maharashtra", "country": "India", "country_code": "IN",
                          "latitude": 18.5, "longitude": 73.8}]},
            {"timezone": "Asia/Kolkata", "current": {"temperature_2m": 30, "weather_code": 1},
             "daily": {"time": ["2026-12-12"], "weather_code": [0], "temperature_2m_max": [31],
                       "temperature_2m_min": [18], "precipitation_probability_max": [5]}},
        ]
        with mock.patch.object(agent_tools, "get_json", side_effect=responses) as fake:
            first = agent_tools.get_weather.invoke({"location": "Pune, India", "days": 1})
            second = agent_tools.get_weather.invoke({"location": "pune, india", "days": 1})
        self.assertEqual(fake.call_count, 2)  # second call served from cache
        self.assertEqual(first["current"]["summary"], "mainly clear")
        self.assertTrue(second.get("cached"))
        with mock.patch.object(agent_tools, "get_json", side_effect=OSError("down")) as fake:
            agent_tools.get_weather.invoke({"location": "Oslo"})
            agent_tools.get_weather.invoke({"location": "Oslo"})
        self.assertEqual(fake.call_count, 2)  # failures retried, never cached

    def test_cache_can_be_disabled(self) -> None:
        calls = []
        with mock.patch.dict(os.environ, {"TOOL_CACHE": "off"}):
            agent_tools.cached("t", 60, lambda: calls.append(1) or {"ok": 1}, "k")
            agent_tools.cached("t", 60, lambda: calls.append(1) or {"ok": 1}, "k")
        self.assertEqual(len(calls), 2)

    def test_routing_picks_relevant_tools(self) -> None:
        stock = agent_tools.route_tools("Compare AAPL and NVDA stock this month")
        self.assertIn("get_stock_price", stock)
        self.assertNotIn("get_weather", stock)
        self.assertIn("get_weather", agent_tools.route_tools("Will it rain in Mumbai tomorrow?"))
        self.assertIn("fetch_url", agent_tools.route_tools("summarise https://example.org/post"))
        self.assertIn("manage_notes", agent_tools.route_tools("add buy milk to my notes"))
        fallback = agent_tools.route_tools("hello there")
        self.assertEqual(set(fallback), set(agent_tools.FALLBACK_TOOLS))
        self.assertIn("get_weather", agent_tools.route_tools("hello", used=("get_weather",)))
        with mock.patch.dict(os.environ, {"TOOL_ROUTING": "off"}):
            self.assertEqual(len(agent_tools.route_tools("hi")), len(agent_tools.AGENT_TOOLS))

    def test_approval_policy(self) -> None:
        self.assertTrue(agent_tools.needs_approval({"name": "manage_notes", "args": {"action": "add"}}))
        self.assertFalse(agent_tools.needs_approval({"name": "manage_notes", "args": {"action": "list"}}))
        self.assertFalse(agent_tools.needs_approval({"name": "calculator", "args": {}}))


class AgentGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rag = RagStore(RagSettings(data_dir=Path(self.temp.name)), embeddings_factory=FakeEmbeddings)
        self.store = InMemoryStore()
        self.addCleanup(setattr, backend, "rag", backend.rag)
        backend.rag = self.rag
        agent_tools.CACHE.clear()

    def graph(self, model):
        return backend.build_graph(model, checkpointer=MemorySaver(), store=self.store,
                                   rails=rails(FakeClient()), rag_store=self.rag)

    def test_parallel_calls_run_together_and_routing_binds_subset(self) -> None:
        model = FakeModel([
            AIMessage(content="", tool_calls=[
                {"name": "calculator", "args": {"expression": "2+2"}, "id": "a"},
                {"name": "calculator", "args": {"expression": "3*3"}, "id": "b"}]),
            AIMessage(content="4 and 9"),
        ])
        result = self.graph(model).invoke({"messages": [HumanMessage(content="calculate 2+2 and 3*3")]}, cfg())
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(sorted(json.loads(m.content)["result"] for m in tool_messages), [4, 9])
        bound = model.seen[0][0]
        self.assertIn("calculator", bound)
        self.assertNotIn("get_weather", bound)
        self.assertNotIn("manage_notes", bound)
        self.assertEqual(result["messages"][-1].content, "4 and 9")

    def test_gate_rejects_duplicates_and_unknown_tools(self) -> None:
        call = {"name": "calculator", "args": {"expression": "1+1"}}
        model = FakeModel([
            AIMessage(content="", tool_calls=[{**call, "id": "1"}]),
            AIMessage(content="", tool_calls=[{**call, "id": "2"}, {"name": "rm_rf", "args": {}, "id": "3"}]),
            AIMessage(content="2"),
        ])
        result = self.graph(model).invoke({"messages": [HumanMessage(content="1+1")]}, cfg())
        errors = {m.tool_call_id: json.loads(m.content).get("error", "") for m in result["messages"]
                  if isinstance(m, ToolMessage)}
        self.assertNotIn("1", [k for k, v in errors.items() if v])
        self.assertIn("Duplicate", errors["2"])
        self.assertIn("Unknown tool", errors["3"])

    def note_call(self, call_id="n1"):
        return AIMessage(content="", tool_calls=[{"name": "manage_notes", "id": call_id,
                                                  "args": {"action": "add", "text": "Call the bank on Monday"}}])

    def test_interrupt_waits_for_approval_then_runs(self) -> None:
        model = FakeModel([self.note_call(), AIMessage(content="Saved your note.")])
        graph = self.graph(model)
        first = graph.invoke({"messages": [HumanMessage(content="add a note: call the bank on Monday")]}, cfg())
        payload = first["__interrupt__"][0].value
        self.assertEqual(payload["type"], "tool_approval")
        self.assertIn("Call the bank", payload["calls"][0]["description"])
        self.assertEqual(graph.get_state(cfg()).next, ("tool_gate",))
        self.assertEqual(self.store.search(("notes", cfg()["configurable"]["user_id"])), [])  # nothing yet
        final = graph.invoke(Command(resume={"approved": True}), cfg())
        notes = self.store.search(("notes", cfg()["configurable"]["user_id"]))
        self.assertEqual([n.value["text"] for n in notes], ["Call the bank on Monday"])
        self.assertEqual(final["messages"][-1].content, "Saved your note.")

    def test_declined_action_is_not_run(self) -> None:
        model = FakeModel([self.note_call(), AIMessage(content="Okay, not saved.")])
        graph = self.graph(model)
        graph.invoke({"messages": [HumanMessage(content="note: call the bank")]}, cfg())
        final = graph.invoke(Command(resume={"approved": False}), cfg())
        self.assertEqual(self.store.search(("notes", cfg()["configurable"]["user_id"])), [])
        declined = next(m for m in final["messages"] if isinstance(m, ToolMessage))
        self.assertIn("declined", declined.content)
        self.assertEqual(final["messages"][-1].content, "Okay, not saved.")

    def test_notes_reject_secrets(self) -> None:
        model = FakeModel([
            AIMessage(content="", tool_calls=[{"name": "manage_notes", "id": "s",
                                               "args": {"action": "add", "text": "my password is hunter22"}}]),
            AIMessage(content="Can't save that."),
        ])
        graph = self.graph(model)
        graph.invoke({"messages": [HumanMessage(content="note my password")]}, cfg())
        final = graph.invoke(Command(resume=True), cfg())
        self.assertIn("cannot contain", next(m for m in final["messages"] if isinstance(m, ToolMessage)).content)


if __name__ == "__main__":
    unittest.main()
