import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

import cross_conversation_memory_demo as demo


class MemoryLifecycleTests(unittest.TestCase):
    def setUp(self):
        memory_store = InMemoryStore()
        for user_id, project in (("tim", "Atlas"), ("alex", "NewsFinder")):
            memory_store.put((user_id, "projects"), "current_project", {"value": project})
        store_patch = patch.object(demo, "store", memory_store)
        store_patch.start()
        self.addCleanup(store_patch.stop)
        app_patch = patch.object(
            demo, "app",
            demo.workflow.compile(checkpointer=InMemorySaver(), store=memory_store),
        )
        self.app = app_patch.start()
        self.addCleanup(app_patch.stop)

    def test_interactive_updates_and_deletes_are_visible_in_new_conversations(self):
        with (
            patch.object(demo, "model") as model,
            patch("builtins.input", side_effect=[
                "tim", "What is my project?",
                "/remember projects current_project Atlas Next",
                "/new", "What is my project?",
                "/forget projects current_project",
                "/new", "What is my project?", "exit",
                "alex", "What is my project?", "exit", "exit",
            ]),
            patch("builtins.print"),
        ):
            model.invoke.side_effect = [
                AIMessage(content="Atlas."),
                AIMessage(content="Atlas Next."),
                AIMessage(content="I do not know."),
                AIMessage(content="NewsFinder."),
            ]
            demo.interactive_chat()
        requests = [call.args[0] for call in model.invoke.call_args_list]
        self.assertEqual(len(requests), 4)
        for request, expected in zip(requests, ("Atlas", "Atlas Next", None, "NewsFinder")):
            memories = json.loads(request[1].content.split("\n", 1)[1])
            self.assertEqual(
                [memory["value"]["value"] for memory in memories],
                [] if expected is None else [expected],
            )
            self.assertEqual(
                [(message.type, message.content) for message in request[2:]],
                [("human", "What is my project?")],
            )
        self.assertIsNone(demo.store.get(("tim", "projects"), "current_project"))
        alex = demo.store.get(("alex", "projects"), "current_project")
        assert alex is not None
        self.assertEqual(alex.value, {"value": "NewsFinder"})

    def test_message_helper_rejects_unknown_users_and_invalid_threads_before_invocation(self):
        for user_id, thread_id in (
            ("unknown", "unknown:1"), ("", ":1"),
            ("tim", "alex:1"), ("alex", "tim:1"),
            ("tim", "tim"), ("tim", "tim:"), ("tim", "tim:   "),
        ):
            with self.subTest(user_id=user_id, thread_id=thread_id):
                with patch.object(demo, "app") as app:
                    with self.assertRaises(ValueError):
                        demo.send_message(user_id, thread_id, "Hello")
                app.invoke.assert_not_called()

    def test_direct_graph_invocation_also_rejects_mismatched_and_unknown_users(self):
        with patch.object(demo, "model") as model:
            for user_id, thread_id in (("tim", "alex:1"), ("unknown", "unknown:1")):
                with self.subTest(user_id=user_id):
                    with self.assertRaises(ValueError):
                        self.app.invoke(
                            {"messages": [HumanMessage(content="Hello")]},
                            config={"configurable": {"thread_id": thread_id}},
                            context=demo.Context(user_id=user_id),
                        )
            model.invoke.assert_not_called()

    def test_memory_mutations_reject_unknown_users_and_invalid_fields(self):
        for operation, args in (
            (demo.update_memory, ("unknown", "projects", "current_project", "Other")),
            (demo.delete_memory, ("unknown", "projects", "current_project")),
            (demo.update_memory, ("tim", "", "key", "value")),
            (demo.update_memory, ("tim", "projects", " ", "value")),
            (demo.update_memory, ("tim", "projects", "key", " ")),
            (demo.delete_memory, ("tim", " ", "key")),
            (demo.delete_memory, ("tim", "projects", "")),
            (demo.delete_memory, ("tim", "projects", "missing")),
        ):
            with self.subTest(operation=operation.__name__, args=args):
                with self.assertRaises(ValueError):
                    operation(*args)
        tim = demo.store.get(("tim", "projects"), "current_project")
        assert tim is not None
        self.assertEqual(tim.value, {"value": "Atlas"})

    def test_json_formatter_preserves_nested_values_and_handles_empty_memories(self):
        value = {"value": 'Atlas "AI"\nplatform', "details": {"active": True}}
        demo.store.put(("tim", "projects"), "current_project", value)
        self.assertEqual(json.loads(demo.format_memories(demo.store.search(("tim",)))), [{
            "namespace": ["tim", "projects"],
            "key": "current_project",
            "value": value,
        }])
        self.assertEqual(demo.format_memories([]), "[]")

    def test_chatbot_uses_injected_store_instead_of_module_global(self):
        injected = InMemoryStore()
        injected.put(("tim", "projects"), "current_project", {"value": "Injected project"})
        app = demo.workflow.compile(checkpointer=InMemorySaver(), store=injected)
        with patch.object(demo, "model") as model:
            model.invoke.return_value = AIMessage(content="Injected project.")
            app.invoke(
                {"messages": [HumanMessage(content="What is my project?")]},
                config={"configurable": {"thread_id": "tim:injected"}},
                context=demo.Context(user_id="tim"),
            )
        memories = json.loads(model.invoke.call_args.args[0][1].content.split("\n", 1)[1])
        self.assertEqual([memory["value"] for memory in memories], [{"value": "Injected project"}])

    def test_invalid_commands_report_errors_without_calling_model(self):
        with (
            patch.object(demo, "model") as model,
            patch("builtins.input", side_effect=[
                "tim", "/remember projects", "/forget", "/forget projects missing",
                "/unknown", "exit", "exit",
            ]),
            patch("builtins.print") as print_message,
        ):
            demo.interactive_chat()
        model.invoke.assert_not_called()
        print_message.assert_any_call("Usage: /remember CATEGORY KEY VALUE")
        print_message.assert_any_call("Usage: /forget CATEGORY KEY")
        print_message.assert_any_call("Unknown command. Use /remember, /forget, or /new.")
        self.assertTrue(any(
            "No saved memory exists" in str(call) for call in print_message.call_args_list
        ))


class InteractiveChatTests(unittest.TestCase):
    def test_chat_retains_thread_history_and_shares_only_the_selected_users_memories(self):
        app = demo.workflow.compile(checkpointer=InMemorySaver(), store=demo.store)
        with (
            patch.object(demo, "app", app),
            patch.object(demo, "model") as model,
            patch("builtins.input", side_effect=[
                "tim", "What is my project?", "What language do I prefer?", "exit",
                "tim", "Do you still know my project?", "exit",
                "alex", "What is my project?", "exit", "exit",
            ]),
            patch("builtins.print") as print_message,
        ):
            model.invoke.side_effect = [
                AIMessage(content="Atlas."),
                AIMessage(content="Python."),
                AIMessage(content="Atlas."),
                AIMessage(content="NewsFinder."),
            ]
            demo.interactive_chat()

        requests = [call.args[0] for call in model.invoke.call_args_list]
        self.assertEqual(len(requests), 4)
        self.assertEqual(
            [message.content for message in requests[1][2:]],
            ["What is my project?", "Atlas.", "What language do I prefer?"],
        )
        self.assertEqual(
            [message.content for message in requests[2][2:]],
            ["Do you still know my project?"],
        )
        for request, user_id, project in (
            (requests[0], "tim", "Atlas"),
            (requests[2], "tim", "Atlas"),
            (requests[3], "alex", "NewsFinder"),
        ):
            memories = json.loads(request[1].content.split("\n", 1)[1])
            self.assertTrue(all(memory["namespace"][0] == user_id for memory in memories))
            self.assertEqual(
                next(memory["value"] for memory in memories if memory["key"] == "current_project"),
                {"value": project},
            )
        self.assertEqual(
            [message.content for message in requests[3][2:]],
            ["What is my project?"],
        )
        print_message.assert_any_call("AI:", "NewsFinder.")

    def test_invalid_user_and_empty_message_do_not_invoke_the_model(self):
        with (
            patch.object(demo, "model") as model,
            patch("builtins.input", side_effect=["unknown", "tim", " ", "exit", "exit"]),
            patch("builtins.print") as print_message,
        ):
            demo.interactive_chat()
        model.invoke.assert_not_called()
        print_message.assert_any_call("Choose tim or alex.")
        print_message.assert_any_call("Please enter a message.")


if __name__ == "__main__":
    unittest.main()
