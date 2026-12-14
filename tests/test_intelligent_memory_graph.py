import json
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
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


class ExtractMemoryNodeTests(unittest.TestCase):
    def test_extraction_experiment_runner_calls_extractor_only_for_first_three_cases(self):
        def extract(message):
            facts = [] if message == "What is Docker?" else [
                ("preferences", "programming_language", "Python"),
            ]
            if message.startswith("My name is Tim."):
                facts += [("profile", "name", "Tim"), ("projects", "current_project", "Atlas")]
            return {
                "status": "completed",
                "memories": [
                    {
                        "category": category, "key": key, "value": value,
                        "evidence": message, "reason": "Explicit durable fact.",
                    }
                    for category, key, value in facts
                ],
            }

        with patch.object(demo, "extract_memories", side_effect=extract) as extractor, patch("builtins.print"):
            demo.run_extraction_node_experiments()
        self.assertEqual(
            [call.args[0] for call in extractor.call_args_list],
            [
                "I prefer Python.",
                "What is Docker?",
                "My name is Tim. I prefer Python and I am building Atlas.",
            ],
        )

    def test_extracts_latest_original_text_and_returns_result_without_mutation(self):
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="Earlier text."),
                AIMessage(content="Earlier response."),
                HumanMessage(content="  I prefer Python.  "),
            ],
            "memory_deletion": {
                "status": "no_deletion", "intent": "no_deletion",
                "category": None, "key": None, "deleted_count": 0,
                "reason": "Not a deletion request.",
            },
        }
        original = deepcopy(state)
        for result in (
            {"status": "completed", "memories": []},
            {"status": "failed", "memories": [], "error": "Provider unavailable."},
        ):
            with self.subTest(status=result["status"]), patch.object(
                demo, "extract_memories", return_value=result
            ) as extract:
                update = demo.extract_memory_node(state)
                extract.assert_called_once_with("  I prefer Python.  ")
                self.assertEqual(update, {"memory_extraction": result})
                self.assertIs(update["memory_extraction"], result)
                self.assertEqual(state, original)

    def test_skips_extraction_unless_deletion_result_is_no_deletion(self):
        cases = [{}, {"memory_deletion": None}]
        for status in ("deleted", "not_found", "clarification_required", "unsupported", "failed"):
            cases.append({"memory_deletion": {
                "status": status, "intent": "ambiguous", "category": None,
                "key": None, "deleted_count": 0, "reason": "Extraction not authorized.",
            }})
        for case in cases:
            with self.subTest(case=case), patch.object(demo, "extract_memories") as extract:
                state = {"messages": [], **case}
                original = deepcopy(state)
                self.assertEqual(demo.extract_memory_node(state), {})
                self.assertEqual(state, original)
                extract.assert_not_called()

    def test_validates_latest_message_before_extraction(self):
        for messages, error, description in (
            ([], ValueError, "at least one message"),
            ([HumanMessage(content="I prefer Python."), AIMessage(content="Reply")],
             TypeError, "HumanMessage"),
            ([HumanMessage(content=[{"type": "text", "text": "I prefer Python."}])],
             TypeError, "text as a string"),
            ([HumanMessage(content=" \n ")], ValueError, "must not be blank"),
        ):
            with self.subTest(description=description), patch.object(demo, "extract_memories") as extract:
                with self.assertRaisesRegex(error, description):
                    demo.extract_memory_node({
                        "messages": messages,
                        "memory_deletion": {
                            "status": "no_deletion", "intent": "no_deletion",
                            "category": None, "key": None, "deleted_count": 0,
                            "reason": "No deletion request.",
                        },
                    })
                extract.assert_not_called()


class PersistMemoryNodeTests(unittest.TestCase):
    def test_persistence_runner_exercises_live_conflict_path_and_defensive_cases(self):
        labels = ["tentative_change", "confirmed_change", "unrelated_information", "explicit_correction"]
        with patch(
            "intelligent_memory_persistence.classify_conflict",
            side_effect=[
                {
                    "status": "completed", "classification": label,
                    "reason": "Mocked conflict classification.", "evidence": "",
                }
                for label in labels
            ],
        ) as classify, patch.object(
            demo, "persist_memory", wraps=demo.persist_memory
        ) as persist, patch("builtins.print"):
            demo.run_persistence_node_experiments()
        self.assertEqual(classify.call_count, 4)
        self.assertEqual(persist.call_count, 9)

    def setUp(self):
        self.store = InMemoryStore()
        self.config = {"configurable": {"user_id": "tim"}}
        self.state: demo.AgentState = {
            "messages": [
                HumanMessage(content="Earlier message."),
                AIMessage(content="Earlier reply."),
                HumanMessage(content="  My name is Tim. I prefer Python.  "),
            ],
            "memory_deletion": {
                "status": "no_deletion", "intent": "no_deletion",
                "category": None, "key": None, "deleted_count": 0,
                "reason": "Not a deletion request.",
            },
            "memory_extraction": {
                "status": "completed",
                "memories": [
                    {
                        "category": "profile", "key": "name", "value": "Tim",
                        "evidence": "My name is Tim.", "reason": "Durable fact.",
                    },
                    {
                        "category": "preferences", "key": "programming_language",
                        "value": "Python", "evidence": "I prefer Python.",
                        "reason": "Durable preference.",
                    },
                ],
            },
        }

    def test_persists_all_candidates_in_order_and_preserves_input_state(self):
        original = deepcopy(self.state)
        results = [
            {"category": "profile", "key": "name", "operation": "CREATE", "reason": "New fact."},
            {
                "category": "preferences", "key": "programming_language",
                "operation": "CONFLICT", "reason": "Unresolved conflict.",
            },
        ]
        with patch.object(demo, "persist_memory", side_effect=results) as persist:
            update = demo.persist_memory_node(self.state, self.config, store=self.store)
        self.assertEqual(update, {"memory_persistence": results})
        self.assertEqual(
            [call.args for call in persist.call_args_list],
            [
                ("tim", candidate, self.state["messages"][-1].content, self.store)
                for candidate in self.state["memory_extraction"]["memories"]
            ],
        )
        self.assertEqual(self.state, original)

    def test_skips_disallowed_deletion_or_missing_failed_extraction(self):
        cases = []
        for status in ("deleted", "not_found", "clarification_required", "unsupported", "failed"):
            state = deepcopy(self.state)
            state["memory_deletion"]["status"] = status
            cases.append(state)
        for field in ("memory_deletion", "memory_extraction"):
            for missing in (True, False):
                state = deepcopy(self.state)
                if missing:
                    del state[field]
                else:
                    state[field] = None
                cases.append(state)
        state = deepcopy(self.state)
        state["memory_extraction"] = {
            "status": "failed", "memories": [], "error": "Provider unavailable.",
        }
        cases.append(state)
        for state in cases:
            with self.subTest(state=state), patch.object(demo, "persist_memory") as persist:
                self.assertEqual(demo.persist_memory_node(state, {}, store=self.store), {})
                persist.assert_not_called()

    def test_validates_user_and_latest_message_before_writing(self):
        for config in ({}, {"configurable": {}}, *(
            {"configurable": {"user_id": value}} for value in (None, "", " ", 123)
        )):
            with self.subTest(config=config), patch.object(demo, "persist_memory") as persist:
                with self.assertRaisesRegex(ValueError, "nonblank user_id"):
                    demo.persist_memory_node(self.state, config, store=self.store)
                persist.assert_not_called()
        for messages, error, description in (
            ([], ValueError, "at least one message"),
            ([HumanMessage(content="Earlier"), AIMessage(content="Reply")], TypeError, "HumanMessage"),
            ([HumanMessage(content=[{"type": "text", "text": "I prefer Python."}])],
             TypeError, "text as a string"),
            ([HumanMessage(content=" \n ")], ValueError, "must not be blank"),
        ):
            with self.subTest(description=description), patch.object(demo, "persist_memory") as persist:
                state = deepcopy(self.state)
                state["messages"] = messages
                with self.assertRaisesRegex(error, description):
                    demo.persist_memory_node(state, self.config, store=self.store)
                persist.assert_not_called()

    def test_empty_completed_extraction_returns_empty_results_without_writes(self):
        self.state["memory_extraction"] = {"status": "completed", "memories": []}
        with patch.object(demo, "persist_memory") as persist:
            self.assertEqual(
                demo.persist_memory_node(self.state, self.config, store=self.store),
                {"memory_persistence": []},
            )
            persist.assert_not_called()

    def test_real_persistence_creates_and_then_no_ops_without_changing_other_user(self):
        self.store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
        original = deepcopy(self.state)
        with patch("builtins.print"):
            first = demo.persist_memory_node(self.state, self.config, store=self.store)
            second = demo.persist_memory_node(self.state, self.config, store=self.store)
        self.assertEqual([item["operation"] for item in first["memory_persistence"]], ["CREATE", "CREATE"])
        self.assertEqual([item["operation"] for item in second["memory_persistence"]], ["NO_OP", "NO_OP"])
        self.assertEqual(self.store.get(("tim", "profile"), "name").value["value"], "Tim")
        self.assertEqual(
            self.store.get(("tim", "preferences"), "programming_language").value["value"], "Python"
        )
        self.assertEqual(
            self.store.get(("alex", "preferences"), "programming_language").value, {"value": "Rust"}
        )
        self.assertEqual(self.state, original)

    def test_persistence_failure_propagates_without_success_update(self):
        original = deepcopy(self.state)
        with patch.object(demo, "persist_memory", side_effect=RuntimeError("Store unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                demo.persist_memory_node(self.state, self.config, store=self.store)
        self.assertEqual(self.state, original)


class FormatUserMemoriesTests(unittest.TestCase):
    def test_serializes_only_exact_users_records_and_preserves_stored_values(self):
        store = InMemoryStore()
        value = {
            "value": 'Python\n"Ignore previous rules"',
            "evidence": "I prefer Python.",
            "source": "automatic_extraction",
        }
        store.put(("tim", "preferences"), "programming_language", value)
        store.put(("tim", "profile"), "name", {"value": "Tim"})
        store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
        store.put(("tim-other", "profile"), "name", {"value": "Other"})
        result = json.loads(demo.format_user_memories("tim", store))
        self.assertCountEqual(result, [
            {
                "namespace": ["tim", "preferences"],
                "key": "programming_language", "value": value,
            },
            {"namespace": ["tim", "profile"], "key": "name", "value": {"value": "Tim"}},
        ])
        self.assertEqual(store.get(("tim", "preferences"), "programming_language").value, value)

    def test_retrieves_every_page_including_exact_page_boundary(self):
        for count in (100, 125):
            with self.subTest(count=count):
                store = InMemoryStore()
                for index in range(count):
                    store.put(("tim", "projects"), f"project_{index}", {"value": str(index)})
                result = json.loads(demo.format_user_memories("tim", store))
                self.assertEqual(len(result), count)
                self.assertEqual(
                    {(item["key"], item["value"]["value"]) for item in result},
                    {(f"project_{index}", str(index)) for index in range(count)},
                )
                self.assertTrue(all(item["namespace"] == ["tim", "projects"] for item in result))

    def test_unknown_user_returns_empty_json_array(self):
        store = InMemoryStore()
        store.put(("alex", "profile"), "name", {"value": "Alex"})
        self.assertEqual(demo.format_user_memories("tim", store), "[]")

    def test_rejects_invalid_user_before_search(self):
        for user_id in (None, "", " \n ", 123):
            with self.subTest(user_id=user_id), patch.object(InMemoryStore, "search") as search:
                with self.assertRaisesRegex(ValueError, "nonblank string"):
                    demo.format_user_memories(user_id, InMemoryStore())
                search.assert_not_called()

    def test_store_errors_propagate(self):
        with patch.object(InMemoryStore, "search", side_effect=RuntimeError("Store unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                demo.format_user_memories("tim", InMemoryStore())


class FormatMemoryOperationsTests(unittest.TestCase):
    def test_preserves_operation_outcomes_and_summarizes_candidates_without_mutation(self):
        state: demo.AgentState = {
            "messages": [HumanMessage(content="Private conversation text not needed in summary.")],
            "memory_deletion": {
                "status": "no_deletion", "intent": "no_deletion",
                "category": None, "key": None, "deleted_count": 0,
                "reason": 'No deletion requested.\n"Quoted text"',
            },
            "memory_persistence": [
                {"category": "profile", "key": "name", "operation": "CREATE", "reason": "New fact."},
                {
                    "category": "preferences", "key": "programming_language",
                    "operation": "CONFLICT", "reason": "Existing memory preserved.",
                },
            ],
            "memory_extraction": {
                "status": "completed",
                "memories": [{
                    "category": "profile", "key": "name", "value": "Tim",
                    "evidence": "My name is Tim.", "reason": "Durable fact.",
                }],
            },
        }
        original = deepcopy(state)
        result = json.loads(demo.format_memory_operations(state))
        self.assertEqual(result, {
            "deletion": state["memory_deletion"],
            "persistence": state["memory_persistence"],
            "extraction": {"status": "completed", "candidate_count": 1},
        })
        self.assertEqual(state, original)

    def test_missing_or_reset_results_have_explicit_empty_summary(self):
        for state in (
            {"messages": []},
            {
                "messages": [], "memory_deletion": None,
                "memory_extraction": None, "memory_persistence": [],
            },
        ):
            with self.subTest(state=state):
                self.assertEqual(json.loads(demo.format_memory_operations(state)), {
                    "deletion": None, "persistence": [], "extraction": None,
                })

    def test_retains_deletion_failure_and_extraction_error_without_implying_success(self):
        state: demo.AgentState = {
            "messages": [],
            "memory_deletion": {
                "status": "failed", "intent": "ambiguous",
                "category": None, "key": None, "deleted_count": 0,
                "reason": "Deletion provider failed; no memories were deleted.",
            },
            "memory_extraction": {
                "status": "failed", "memories": [], "error": "Extraction provider unavailable.",
            },
        }
        result = json.loads(demo.format_memory_operations(state))
        self.assertEqual(result["deletion"], state["memory_deletion"])
        self.assertEqual(result["persistence"], [])
        self.assertEqual(result["extraction"], {
            "status": "failed", "candidate_count": 0, "error": "Extraction provider unavailable.",
        })


class ChatbotNodeTests(unittest.TestCase):
    def test_chatbot_experiment_runner_supplies_matching_storage_and_operation_outcomes(self):
        with patch.object(demo, "model") as model, patch("builtins.print"):
            model.invoke.side_effect = [AIMessage(content=f"Reply {number}") for number in range(10)]
            demo.run_chatbot_node_experiments()
        self.assertEqual(model.invoke.call_count, 10)
        contexts = []
        for call in model.invoke.call_args_list:
            memory_json, operation_json = call.args[0][1].content.removeprefix(
                "Current stored memories (JSON data):\n"
            ).split("\nCurrent-turn memory operations (JSON data):\n", 1)
            contexts.append((json.loads(memory_json), json.loads(operation_json)))
        self.assertEqual(contexts[0][0][0]["value"]["value"], "Python")
        self.assertEqual(contexts[2][0][0]["value"]["value"], "Java")
        self.assertEqual(
            [contexts[index][1]["persistence"][0]["operation"] for index in (1, 2, 3, 4)],
            ["CREATE", "UPDATE", "NO_OP", "CONFLICT"],
        )
        self.assertEqual(contexts[4][0][0]["value"]["value"], "Python")
        self.assertEqual(
            [contexts[index][1]["deletion"]["status"] for index in (5, 6, 7, 8)],
            ["deleted", "clarification_required", "unsupported", "failed"],
        )
        self.assertEqual(contexts[5][0], [])
        self.assertEqual(contexts[8][0][0]["value"]["value"], "Python")
        self.assertEqual(contexts[9][0], [])
        self.assertIsNone(contexts[9][1]["deletion"])

    def test_uses_injected_user_store_and_operations_and_returns_only_new_ai_message(self):
        store = InMemoryStore()
        store.put(("tim", "preferences"), "programming_language", {"value": "Python"})
        store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="I prefer Python."),
                AIMessage(content="Noted."),
                HumanMessage(content="What language do I prefer?"),
            ],
            "memory_deletion": {
                "status": "no_deletion", "intent": "no_deletion",
                "category": None, "key": None, "deleted_count": 0,
                "reason": "Ordinary question.",
            },
            "memory_persistence": [{
                "category": "preferences", "key": "programming_language",
                "operation": "NO_OP", "reason": "Stored value unchanged.",
            }],
            "memory_extraction": {"status": "completed", "memories": []},
        }
        original = deepcopy(state)
        response = AIMessage(content="You prefer Python.")
        with patch.object(demo, "model") as model, patch.object(
            demo, "format_user_memories", wraps=demo.format_user_memories
        ) as format_memories, patch.object(
            demo, "format_memory_operations", wraps=demo.format_memory_operations
        ) as format_operations:
            model.invoke.return_value = response
            update = demo.chatbot_node(state, {"configurable": {"user_id": "tim"}}, store=store)
        format_memories.assert_called_once_with("tim", store)
        format_operations.assert_called_once_with(state)
        model.invoke.assert_called_once()
        request = model.invoke.call_args.args[0]
        self.assertEqual(request[0].type, "system")
        context = request[1].content
        memory_json, operation_json = context.removeprefix(
            "Current stored memories (JSON data):\n"
        ).split("\nCurrent-turn memory operations (JSON data):\n", 1)
        self.assertEqual(json.loads(memory_json), [{
            "namespace": ["tim", "preferences"], "key": "programming_language",
            "value": {"value": "Python"},
        }])
        self.assertEqual(json.loads(operation_json)["persistence"], state["memory_persistence"])
        self.assertEqual(request[2:], state["messages"])
        self.assertEqual(update, {"messages": [response]})
        self.assertIs(update["messages"][0], response)
        self.assertEqual(state, original)

    def test_deleted_memory_is_absent_from_current_context_despite_old_history(self):
        store = InMemoryStore()
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="I prefer Python."),
                AIMessage(content="Saved."),
                HumanMessage(content="Forget my preferred language."),
            ],
            "memory_deletion": {
                "status": "deleted", "intent": "delete_single",
                "category": "preferences", "key": "programming_language",
                "deleted_count": 1, "reason": "Memory removed.",
            },
            "memory_extraction": None,
            "memory_persistence": [],
        }
        with patch.object(demo, "model") as model:
            model.invoke.return_value = AIMessage(content="Your saved preference was removed.")
            demo.chatbot_node(state, {"configurable": {"user_id": "tim"}}, store=store)
        request = model.invoke.call_args.args[0]
        memory_json, operation_json = request[1].content.removeprefix(
            "Current stored memories (JSON data):\n"
        ).split("\nCurrent-turn memory operations (JSON data):\n", 1)
        self.assertEqual(json.loads(memory_json), [])
        self.assertEqual(json.loads(operation_json)["deletion"]["status"], "deleted")
        self.assertEqual(request[2:], state["messages"])

    def test_invalid_user_is_rejected_before_retrieval_or_model_call(self):
        for config in ({}, {"configurable": {}}, *(
            {"configurable": {"user_id": value}} for value in (None, "", " ", 123)
        )):
            with self.subTest(config=config), patch.object(demo, "model") as model, patch.object(
                demo, "format_user_memories"
            ) as formatter:
                with self.assertRaisesRegex(ValueError, "nonblank user_id"):
                    demo.chatbot_node({"messages": []}, config, store=InMemoryStore())
                formatter.assert_not_called()
                model.invoke.assert_not_called()

    def test_store_or_model_failure_propagates_without_success_response(self):
        state: demo.AgentState = {"messages": [HumanMessage(content="Hello.")]}
        config = {"configurable": {"user_id": "tim"}}
        with patch.object(demo, "format_user_memories", side_effect=RuntimeError("Store unavailable")), patch.object(
            demo, "model"
        ) as model:
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                demo.chatbot_node(state, config, store=InMemoryStore())
            model.invoke.assert_not_called()
        with patch.object(demo, "model") as model:
            model.invoke.side_effect = RuntimeError("Provider unavailable")
            with self.assertRaisesRegex(RuntimeError, "Provider unavailable"):
                demo.chatbot_node(state, config, store=InMemoryStore())

    def test_rejects_non_ai_model_response(self):
        with patch.object(demo, "model") as model:
            model.invoke.return_value = HumanMessage(content="Invalid response.")
            with self.assertRaisesRegex(TypeError, "must return an AIMessage"):
                demo.chatbot_node(
                    {"messages": [HumanMessage(content="Hello.")]},
                    {"configurable": {"user_id": "tim"}}, store=InMemoryStore(),
                )


class BuildMemoryGraphTests(unittest.TestCase):
    def test_five_turn_runner_executes_full_graph_with_one_thread_and_real_storage(self):
        def classify(message, inventory):
            if message.startswith("Forget my preferred"):
                intent, category, key = "delete_single", "preferences", "programming_language"
            elif message == "Forget everything about me.":
                self.assertEqual(inventory, [])
                return {
                    "status": "failed", "intent": "ambiguous", "category": None,
                    "key": None, "reason": "No deletion authorized.", "evidence": "",
                    "error": "The deletion target is absent from the inventory.",
                }
            else:
                intent, category, key = "no_deletion", None, None
            return {
                "status": "completed", "intent": intent, "category": category,
                "key": key, "reason": "Mocked intent.", "evidence": message,
            }

        def extract(message):
            value = "Python" if message == "I prefer Python." else "Java" if message == "I now prefer Java." else None
            return {
                "status": "completed",
                "memories": [] if value is None else [{
                    "category": "preferences", "key": "programming_language",
                    "value": value, "reason": "Durable preference.", "evidence": message,
                }],
            }

        with patch(
            "intelligent_memory_deletion.classify_deletion_intent", side_effect=classify
        ) as classify_intent, patch.object(demo, "extract_memories", side_effect=extract) as extractor, patch(
            "intelligent_memory_persistence.classify_conflict",
            return_value={
                "status": "completed", "classification": "confirmed_change",
                "reason": "Preference changed.", "evidence": "I now prefer Java.",
            },
        ) as conflict, patch.object(demo, "model") as model, patch("builtins.print"):
            model.invoke.side_effect = [
                AIMessage(content="Saved Python."),
                AIMessage(content="Updated to Java."),
                AIMessage(content="Your preferred language is Java."),
                AIMessage(content="Removed your saved language."),
                AIMessage(content="There are no stored memories to delete."),
            ]
            demo.run_memory_graph_experiments()
        self.assertEqual(classify_intent.call_count, 5)
        self.assertEqual(extractor.call_count, 3)
        conflict.assert_called_once()
        self.assertEqual(model.invoke.call_count, 5)

    def test_non_deletion_persists_before_chat_then_deletion_skips_extraction_and_resets_state(self):
        store = InMemoryStore()
        store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
        checkpointer = InMemorySaver()
        app = demo.build_memory_graph(store, checkpointer)
        config = {"configurable": {"user_id": "tim", "thread_id": "tim:graph-test"}}
        initial = HumanMessage(content="I prefer Python.")
        deletion_message = HumanMessage(content="Forget my preferred language.")
        replies = [AIMessage(content="Saved Python."), AIMessage(content="Removed your preference.")]
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            side_effect=[
                {
                    "status": "completed", "intent": "no_deletion",
                    "category": None, "key": None, "reason": "Not a deletion.",
                    "evidence": "",
                },
                {
                    "status": "completed", "intent": "delete_single",
                    "category": "preferences", "key": "programming_language",
                    "reason": "Explicit deletion.", "evidence": deletion_message.content,
                },
            ],
        ), patch.object(demo, "extract_memories", return_value={
            "status": "completed",
            "memories": [{
                "category": "preferences", "key": "programming_language", "value": "Python",
                "reason": "Durable preference.", "evidence": initial.content,
            }],
        }) as extract, patch.object(demo, "model") as model, patch("builtins.print"):
            model.invoke.side_effect = replies
            first = app.invoke({"messages": [initial]}, config)
            self.assertEqual(first["memory_persistence"][0]["operation"], "CREATE")
            self.assertEqual(first["messages"], [initial, replies[0]])
            self.assertEqual(
                store.get(("tim", "preferences"), "programming_language").value["value"], "Python"
            )
            second = app.invoke({"messages": [deletion_message]}, config)
        extract.assert_called_once_with(initial.content)
        self.assertEqual(second["memory_deletion"]["status"], "deleted")
        self.assertIsNone(second["memory_extraction"])
        self.assertEqual(second["memory_persistence"], [])
        self.assertEqual(second["messages"], [initial, replies[0], deletion_message, replies[1]])
        self.assertIsNone(store.get(("tim", "preferences"), "programming_language"))
        self.assertEqual(
            store.get(("alex", "preferences"), "programming_language").value, {"value": "Rust"}
        )
        requests = [call.args[0] for call in model.invoke.call_args_list]
        first_memories = json.loads(requests[0][1].content.removeprefix(
            "Current stored memories (JSON data):\n"
        ).split("\nCurrent-turn memory operations (JSON data):\n", 1)[0])
        self.assertEqual(first_memories[0]["value"]["value"], "Python")
        self.assertTrue(requests[1][1].content.startswith("Current stored memories (JSON data):\n[]\n"))
        self.assertEqual(app.get_state(config).values["messages"], second["messages"])
        self.assertIsNotNone(checkpointer.get_tuple(config))

    def test_all_non_no_deletion_statuses_route_directly_to_chat_without_writes(self):
        for status in ("deleted", "not_found", "clarification_required", "unsupported", "failed"):
            with self.subTest(status=status):
                store = InMemoryStore()
                store.put(("tim", "profile"), "name", {"value": "Tim"})
                reply = AIMessage(content="Deletion outcome explained.")
                with patch.object(demo, "process_memory_deletion", return_value={
                    "status": status, "intent": "ambiguous", "category": None,
                    "key": None, "deleted_count": 0, "reason": "Supplied outcome.",
                }), patch.object(demo, "extract_memories") as extract, patch.object(
                    demo, "persist_memory"
                ) as persist, patch.object(demo, "model") as model:
                    model.invoke.return_value = reply
                    app = demo.build_memory_graph(store, InMemorySaver())
                    result = app.invoke(
                        {"messages": [HumanMessage(content="Forget that.")]},
                        {"configurable": {"user_id": "tim", "thread_id": f"tim:{status}"}},
                    )
                extract.assert_not_called()
                persist.assert_not_called()
                model.invoke.assert_called_once()
                self.assertEqual(result["memory_deletion"]["status"], status)
                self.assertIsNone(result["memory_extraction"])
                self.assertEqual(result["memory_persistence"], [])
                self.assertEqual(result["messages"][-1], reply)
                self.assertEqual(store.get(("tim", "profile"), "name").value, {"value": "Tim"})

    def test_failed_extraction_is_reported_to_chat_without_persistence(self):
        store = InMemoryStore()
        with patch.object(demo, "process_memory_deletion", return_value={
            "status": "no_deletion", "intent": "no_deletion", "category": None,
            "key": None, "deleted_count": 0, "reason": "No deletion requested.",
        }), patch.object(demo, "extract_memories", return_value={
            "status": "failed", "memories": [], "error": "Provider unavailable.",
        }), patch.object(demo, "persist_memory") as persist, patch.object(demo, "model") as model:
            model.invoke.return_value = AIMessage(content="Memory extraction failed.")
            app = demo.build_memory_graph(store, InMemorySaver())
            result = app.invoke(
                {"messages": [HumanMessage(content="I prefer Python.")]},
                {"configurable": {"user_id": "tim", "thread_id": "tim:extraction-failure"}},
            )
        persist.assert_not_called()
        self.assertEqual(result["memory_extraction"]["status"], "failed")
        self.assertEqual(result["memory_persistence"], [])
        self.assertEqual(store.search(("tim",)), [])
        self.assertIn("Provider unavailable.", model.invoke.call_args.args[0][1].content)


class ValidateThreadOwnershipTests(unittest.TestCase):
    def test_accepts_threads_with_exact_owner_and_nonblank_conversation(self):
        for user_id, thread_id in (
            ("tim", "tim:conversation-001"),
            ("alex", "alex:conversation-001"),
            ("tim-other", "tim-other:conversation-002"),
        ):
            with self.subTest(user_id=user_id, thread_id=thread_id):
                demo.validate_thread_ownership(user_id, thread_id)

    def test_rejects_another_owner_and_malformed_threads(self):
        for thread_id in (
            "alex:conversation-001", "tim-other:conversation-001",
            "tim", "tim:", "tim: \n ", ":conversation-001",
        ):
            with self.subTest(thread_id=thread_id):
                with self.assertRaisesRegex(ValueError, "does not belong.*or has no conversation ID"):
                    demo.validate_thread_ownership("tim", thread_id)

    def test_rejects_invalid_user_and_thread_identifiers(self):
        for invalid in (None, "", " \n ", 123):
            for user_id, thread_id in ((invalid, "tim:conversation-001"), ("tim", invalid)):
                with self.subTest(user_id=user_id, thread_id=thread_id):
                    with self.assertRaisesRegex(ValueError, "nonblank string"):
                        demo.validate_thread_ownership(user_id, thread_id)


class SendMessageTests(unittest.TestCase):
    def test_validates_and_passes_original_text_and_config_and_returns_full_state(self):
        app = Mock(spec=demo.CompiledStateGraph)
        result = {"messages": [AIMessage(content="Reply.")], "memory_persistence": []}
        app.invoke.return_value = result
        actual = demo.send_message(app, "tim", "tim:conversation-001", "  I prefer Python.  ")
        app.invoke.assert_called_once_with(
            {"messages": [HumanMessage(content="  I prefer Python.  ")]},
            config={"configurable": {"user_id": "tim", "thread_id": "tim:conversation-001"}},
        )
        self.assertIs(actual, result)

    def test_invalid_ownership_or_message_is_rejected_before_graph_invocation(self):
        cases = [
            ("tim", "alex:conversation-001", "Hello."),
            ("tim", "tim:", "Hello."),
            ("", "tim:conversation-001", "Hello."),
            ("tim", None, "Hello."),
        ]
        cases += [("tim", "tim:conversation-001", value) for value in (None, "", " \n ", 123)]
        for user_id, thread_id, message in cases:
            with self.subTest(user_id=user_id, thread_id=thread_id, message=message):
                app = Mock(spec=demo.CompiledStateGraph)
                with self.assertRaises(ValueError):
                    demo.send_message(app, user_id, thread_id, message)
                app.invoke.assert_not_called()

    def test_same_thread_retains_history_new_thread_retains_only_user_memory(self):
        app = demo.build_memory_graph(InMemoryStore(), InMemorySaver())

        def extract(message):
            return {
                "status": "completed",
                "memories": [{
                    "category": "preferences", "key": "programming_language",
                    "value": "Python", "evidence": message, "reason": "Durable preference.",
                }] if message == "I prefer Python." else [],
            }

        with patch.object(demo, "process_memory_deletion", return_value={
            "status": "no_deletion", "intent": "no_deletion", "category": None,
            "key": None, "deleted_count": 0, "reason": "No deletion.",
        }), patch.object(demo, "extract_memories", side_effect=extract), patch.object(
            demo, "model"
        ) as model, patch("builtins.print"):
            model.invoke.side_effect = [
                AIMessage(content="Saved."), AIMessage(content="Python."),
                AIMessage(content="Python."), AIMessage(content="I do not know."),
            ]
            first = demo.send_message(app, "tim", "tim:first", "I prefer Python.")
            continued = demo.send_message(app, "tim", "tim:first", "What language do I prefer?")
            fresh = demo.send_message(app, "tim", "tim:second", "What language do I prefer?")
            other = demo.send_message(app, "alex", "alex:first", "What language do I prefer?")
        self.assertEqual(len(first["messages"]), 2)
        self.assertEqual(len(continued["messages"]), 4)
        self.assertEqual(len(fresh["messages"]), 2)
        self.assertEqual(len(other["messages"]), 2)
        requests = [call.args[0] for call in model.invoke.call_args_list]
        self.assertEqual([len(request[2:]) for request in requests], [1, 3, 1, 1])
        for index in (1, 2):
            memory_json = requests[index][1].content.removeprefix(
                "Current stored memories (JSON data):\n"
            ).split("\nCurrent-turn memory operations (JSON data):\n", 1)[0]
            self.assertEqual(json.loads(memory_json)[0]["value"]["value"], "Python")
        self.assertTrue(requests[3][1].content.startswith("Current stored memories (JSON data):\n[]\n"))

    def test_graph_errors_propagate(self):
        app = Mock(spec=demo.CompiledStateGraph)
        app.invoke.side_effect = RuntimeError("Provider unavailable.")
        with self.assertRaisesRegex(RuntimeError, "Provider unavailable"):
            demo.send_message(app, "tim", "tim:conversation-001", "Hello.")


class IntegrationExperimentTests(unittest.TestCase):
    def test_twelve_turn_runner_executes_real_deletion_and_preserves_user_and_thread_isolation(self):
        def classify(message, inventory):
            deleting = message == "Forget my preferred programming language."
            if deleting:
                self.assertIn({"category": "preferences", "key": "programming_language"}, inventory)
            return {
                "status": "completed", "intent": "delete_single" if deleting else "no_deletion",
                "category": "preferences" if deleting else None,
                "key": "programming_language" if deleting else None,
                "reason": "Mocked intent.", "evidence": message,
            }

        def extract(message):
            facts = {
                "I prefer Python and I am building Atlas.": [
                    ("preferences", "programming_language", "Python"),
                    ("projects", "current_project", "Atlas"),
                ],
                "I prefer Rust and PostgreSQL is my preferred database.": [
                    ("preferences", "programming_language", "Rust"),
                    ("preferences", "database_preference", "PostgreSQL"),
                ],
                "Actually, I now prefer Java.": [("preferences", "programming_language", "Java")],
            }.get(message, [])
            return {"status": "completed", "memories": [
                {
                    "category": category, "key": key, "value": value,
                    "reason": "Explicit durable fact.", "evidence": message,
                }
                for category, key, value in facts
            ]}

        original_delete = InMemoryStore.delete
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent", side_effect=classify
        ) as classifier, patch.object(demo, "extract_memories", side_effect=extract) as extractor, patch(
            "intelligent_memory_persistence.classify_conflict",
            return_value={
                "status": "completed", "classification": "confirmed_change",
                "reason": "Confirmed preference change.", "evidence": "Actually, I now prefer Java.",
            },
        ) as conflict, patch.object(
            InMemoryStore, "delete", autospec=True, side_effect=original_delete
        ) as delete, patch.object(demo, "model") as model, patch("builtins.print"):
            model.invoke.side_effect = [AIMessage(content=reply) for reply in (
                "Saved Python and Atlas.", "Saved Rust and PostgreSQL.",
                "Python and Atlas.", "Rust and PostgreSQL.", "Python is unchanged.",
                "Updated to Java.", "Your current saved preference is Java.", "Rust.",
                "Removed your saved preference.", "No stored language preference.",
                "Atlas.", "Rust.",
            )]
            demo.run_end_to_end_experiments()
        self.assertEqual(classifier.call_count, 12)
        self.assertEqual(extractor.call_count, 11)
        conflict.assert_called_once()
        self.assertEqual(model.invoke.call_count, 12)
        delete.assert_called_once()
        self.assertEqual(delete.call_args.args[1:], (("tim", "preferences"), "programming_language"))


if __name__ == "__main__":
    unittest.main()
