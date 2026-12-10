import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

import automatic_memory_demo as demo


class ExtractMemoryNodeTests(unittest.TestCase):
    def test_extracts_only_latest_text_and_returns_partial_update(self):
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="Earlier message."),
                AIMessage(content="Earlier response."),
                HumanMessage(content="  I prefer Python.  "),
            ],
        }
        original = deepcopy(state)
        for result in (
            {"memories": [], "status": "completed"},
            {"memories": [], "status": "failed", "error": "Provider unavailable."},
        ):
            with self.subTest(status=result["status"]):
                with patch.object(demo, "extract_memories", return_value=result) as extract:
                    update = demo.extract_memory_node(state)
                extract.assert_called_once_with("  I prefer Python.  ")
                self.assertEqual(update, {"memory_extraction": result})
                self.assertIs(update["memory_extraction"], result)
                self.assertEqual(state, original)

    def test_rejects_invalid_latest_input_without_calling_extractor(self):
        for messages, error, description in (
            ([], ValueError, "at least one message"),
            ([HumanMessage(content="Earlier"), AIMessage(content="Reply")],
             TypeError, "HumanMessage"),
            ([HumanMessage(content=[{"type": "text", "text": "A text block"}])],
             TypeError, "text as a string"),
            ([HumanMessage(content=" \n ")], ValueError, "must not be blank"),
        ):
            with self.subTest(description=description):
                with patch.object(demo, "extract_memories") as extract:
                    with self.assertRaisesRegex(error, description):
                        demo.extract_memory_node({"messages": messages})
                extract.assert_not_called()


class ChatbotTests(unittest.TestCase):
    def test_uses_injected_user_memory_and_history_and_returns_only_new_response(self):
        store = InMemoryStore()
        store.put(("tim", "projects"), "current_project", {"value": "Atlas"})
        store.put(("alex", "projects"), "current_project", {"value": "Sprout"})
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="Hello!"),
                HumanMessage(content="What is my project?"),
            ],
        }
        original = deepcopy(state)
        reply = AIMessage(content="Atlas.")
        with (
            patch.object(demo, "model") as model,
            patch.object(demo, "format_memories", wraps=demo.format_memories) as format_memories,
        ):
            model.invoke.return_value = reply
            update = demo.chatbot(state, Runtime(context=demo.Context(user_id="tim"), store=store))
        format_memories.assert_called_once()
        model.invoke.assert_called_once()
        supplied = model.invoke.call_args.args[0]
        self.assertEqual(supplied[0], SystemMessage(content=demo.SYSTEM_PROMPT))
        self.assertEqual(json.loads(supplied[1].content.split("\n", 1)[1]), [{
            "namespace": ["tim", "projects"],
            "key": "current_project",
            "value": {"value": "Atlas"},
        }])
        self.assertEqual(supplied[2:], state["messages"])
        self.assertEqual(update, {"messages": [reply]})
        self.assertEqual(state, original)

    def test_user_without_memories_receives_empty_json_context(self):
        with patch.object(demo, "model") as model:
            model.invoke.return_value = AIMessage(content="I do not know.")
            demo.chatbot(
                {"messages": [HumanMessage(content="What is my project?")]},
                Runtime(context=demo.Context(user_id="new-user"), store=InMemoryStore()),
            )
        self.assertEqual(
            model.invoke.call_args.args[0][1].content,
            "Saved user memories (JSON data):\n[]",
        )

    def test_missing_store_raises_before_model_invocation(self):
        with patch.object(demo, "model") as model:
            with self.assertRaisesRegex(RuntimeError, "requires a memory store"):
                demo.chatbot(
                    {"messages": [HumanMessage(content="Hello")]},
                    Runtime(context=demo.Context(user_id="tim")),
                )
        model.invoke.assert_not_called()


class BuildGraphTests(unittest.TestCase):
    def test_graph_extracts_persists_to_supplied_store_and_checkpoints_state(self):
        store = InMemoryStore()
        app = demo.build_graph(store)
        config = {"configurable": {"thread_id": "tim:1"}}
        message = "I prefer Python for my AI projects."
        extraction: demo.ExtractionResult = {
            "memories": [{
                "category": "preferences",
                "key": "programming_language",
                "value": "Python",
                "evidence": message,
                "reason": "Useful for future code examples.",
            }],
            "status": "completed",
        }
        with (
            patch.object(demo, "extract_memories", return_value=extraction) as extract,
            patch.object(demo, "model") as model,
            patch("builtins.print"),
        ):
            model.invoke.return_value = AIMessage(content="I'll remember that you prefer Python.")
            result = app.invoke(
                {"messages": [HumanMessage(content=message)]},
                config=config,
                context=demo.Context(user_id="tim"),
            )
        extract.assert_called_once_with(message)
        self.assertEqual(result["memory_extraction"], extraction)
        saved = store.get(("tim", "preferences"), "programming_language")
        assert saved is not None
        self.assertEqual(saved.value, {
            "value": "Python",
            "evidence": message,
            "reason": "Useful for future code examples.",
            "source": "automatic_extraction",
        })
        model.invoke.assert_called_once()
        supplied = model.invoke.call_args.args[0]
        self.assertEqual(
            json.loads(supplied[1].content.split("\n", 1)[1]),
            [{
                "namespace": ["tim", "preferences"],
                "key": "programming_language",
                "value": saved.value,
            }],
        )
        self.assertEqual([message.content for message in supplied[2:]], [message])
        self.assertEqual(
            [item.content for item in result["messages"]],
            [message, "I'll remember that you prefer Python."],
        )
        self.assertEqual(app.get_state(config).values, result)
        self.assertEqual(
            app.get_state({"configurable": {"thread_id": "alex:1"}}).values,
            {},
        )
        self.assertEqual(store.search(("alex",)), [])

    def test_failed_extraction_does_not_store_memories(self):
        store = InMemoryStore()
        app = demo.build_graph(store)
        extraction: demo.ExtractionResult = {
            "memories": [],
            "status": "failed",
            "error": "Provider unavailable.",
        }
        with (
            patch.object(demo, "extract_memories", return_value=extraction),
            patch.object(demo, "model") as model,
            patch("builtins.print") as print_message,
        ):
            model.invoke.return_value = AIMessage(content="How can I help with Python?")
            result = app.invoke(
                {"messages": [HumanMessage(content="I prefer Python.")]},
                config={"configurable": {"thread_id": "tim:failed"}},
                context=demo.Context(user_id="tim"),
            )
        self.assertEqual(result["memory_extraction"], extraction)
        self.assertEqual(store.search(("tim",)), [])
        model.invoke.assert_called_once()
        self.assertEqual(result["messages"][-1].content, "How can I help with Python?")
        print_message.assert_any_call("Cannot persist memories, extraction failed: Provider unavailable.")


if __name__ == "__main__":
    unittest.main()
