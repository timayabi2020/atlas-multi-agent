import unittest
from copy import deepcopy
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

import intelligent_memory_graph as demo


class ProcessDeletionNodeTests(unittest.TestCase):
    def test_uses_latest_text_and_resets_stale_results_even_on_classification_failure(self):
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="Earlier text."),
                AIMessage(content="Earlier response."),
                HumanMessage(content="  Forget my preferred language.  "),
            ],
            "memory_extraction": {"status": "completed", "memories": []},
            "memory_persistence": [{
                "category": "profile", "key": "name",
                "operation": "CREATE", "reason": "Previous turn.",
            }],
        }
        original = deepcopy(state)
        store = InMemoryStore()
        for status in ("deleted", "failed", "no_deletion", "clarification_required"):
            with self.subTest(status=status):
                result = {
                    "status": status, "intent": "delete_single",
                    "category": "preferences", "key": "programming_language",
                    "deleted_count": 1 if status == "deleted" else 0,
                    "reason": "Example result.",
                }
                with patch.object(demo, "process_memory_deletion", return_value=result) as process:
                    update = demo.process_deletion_node(
                        state, {"configurable": {"user_id": "tim"}}, store=store
                    )
                process.assert_called_once_with(
                    "tim", "  Forget my preferred language.  ", store
                )
                self.assertEqual(update, {
                    "memory_deletion": result,
                    "memory_extraction": None,
                    "memory_persistence": [],
                })
                self.assertIs(update["memory_deletion"], result)
                self.assertEqual(state, original)

    def test_rejects_missing_or_invalid_user_id_without_processing(self):
        for config in ({}, {"configurable": {}}, *(
            {"configurable": {"user_id": user_id}} for user_id in (None, "", " ", 123)
        )):
            with self.subTest(config=config), patch.object(demo, "process_memory_deletion") as process:
                with self.assertRaisesRegex(ValueError, "nonblank user_id"):
                    demo.process_deletion_node(
                        {"messages": [HumanMessage(content="Forget my name.")]},
                        config, store=InMemoryStore(),
                    )
                process.assert_not_called()

    def test_rejects_invalid_latest_message_without_processing(self):
        for messages, error, description in (
            ([], ValueError, "at least one message"),
            ([HumanMessage(content="Forget my name."), AIMessage(content="Reply")],
             TypeError, "HumanMessage"),
            ([HumanMessage(content=[{"type": "text", "text": "Forget my name."}])],
             TypeError, "text as a string"),
            ([HumanMessage(content=" \n ")], ValueError, "must not be blank"),
        ):
            with self.subTest(description=description), patch.object(
                demo, "process_memory_deletion"
            ) as process:
                with self.assertRaisesRegex(error, description):
                    demo.process_deletion_node(
                        {"messages": messages},
                        {"configurable": {"user_id": "tim"}},
                        store=InMemoryStore(),
                    )
                process.assert_not_called()

    def test_graph_injects_store_and_applies_state_resets(self):
        store = InMemoryStore()
        store.put(("tim", "profile"), "name", {"value": "Tim"})
        store.put(("alex", "profile"), "name", {"value": "Alex"})
        graph = StateGraph(demo.AgentState)
        graph.add_node("process_deletion", demo.process_deletion_node)
        graph.add_edge(START, "process_deletion")
        graph.add_edge("process_deletion", END)
        app = graph.compile(store=store)
        message = HumanMessage(content="Forget my name.")
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            return_value={
                "status": "completed", "intent": "delete_single",
                "category": "profile", "key": "name",
                "reason": "Explicit request.", "evidence": message.content,
            },
        ):
            result = app.invoke(
                {
                    "messages": [message],
                    "memory_extraction": {"status": "completed", "memories": []},
                    "memory_persistence": [{
                        "category": "profile", "key": "name",
                        "operation": "NO_OP", "reason": "Previous turn.",
                    }],
                },
                {"configurable": {"user_id": "tim"}},
            )
        self.assertEqual(result["memory_deletion"]["status"], "deleted")
        self.assertIsNone(result["memory_extraction"])
        self.assertEqual(result["memory_persistence"], [])
        self.assertEqual(result["messages"], [message])
        self.assertIsNone(store.get(("tim", "profile"), "name"))
        self.assertIsNotNone(store.get(("alex", "profile"), "name"))

    def test_store_errors_propagate_without_mutating_input_state(self):
        state: demo.AgentState = {"messages": [HumanMessage(content="Forget my name.")]}
        original = deepcopy(state)
        with patch.object(
            demo, "process_memory_deletion", side_effect=RuntimeError("Store unavailable")
        ):
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                demo.process_deletion_node(
                    state, {"configurable": {"user_id": "tim"}}, store=InMemoryStore()
                )
        self.assertEqual(state, original)

    def test_experiment_runner_uses_fresh_inventory_for_each_case(self):
        def classify(message, inventory):
            self.assertEqual(inventory, [{
                "category": "preferences", "key": "programming_language",
            }])
            intent = {
                "What is Docker?": "no_deletion",
                "Forget my preferred programming language.": "delete_single",
                "Forget that.": "ambiguous",
                "Forget everything about me.": "delete_all",
                "Do not forget my preferred programming language.": "no_deletion",
            }[message]
            return {
                "status": "completed", "intent": intent,
                "category": "preferences" if intent == "delete_single" else None,
                "key": "programming_language" if intent == "delete_single" else None,
                "reason": "Mocked classification.", "evidence": message,
            }

        with patch(
            "intelligent_memory_deletion.classify_deletion_intent", side_effect=classify
        ) as classifier, patch("builtins.print"):
            demo.run_deletion_node_experiments()
        self.assertEqual(classifier.call_count, 5)


if __name__ == "__main__":
    unittest.main()
