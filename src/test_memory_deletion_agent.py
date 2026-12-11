import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

import memory_deletion_agent as demo


class ClassifyDeletionIntentTests(unittest.TestCase):
    def setUp(self):
        self.inventory = [
            {"category": "preferences", "key": "programming_language", "value": "Python"},
            {"category": "profile", "key": "name", "value": "Tim"},
        ]
        self.message = "Forget my preferred programming language."
        self.content: demo.DeletionContent = {
            "intent": "delete_single",
            "category": "preferences",
            "key": "programming_language",
            "reason": "The user explicitly requests removal of the stored language preference.",
            "evidence": self.message,
        }

    def test_sends_separate_rules_and_inventory_and_returns_target_without_mutation(self):
        original = deepcopy(self.inventory)
        with patch.object(demo, "deletion_model") as model:
            model.invoke.return_value = self.content
            result = demo.classify_deletion_intent(self.message, self.inventory)
        model.invoke.assert_called_once()
        supplied = model.invoke.call_args.args[0]
        self.assertEqual(supplied[0], SystemMessage(content=demo.SYSTEM_PROMPT))
        self.assertIsInstance(supplied[1], HumanMessage)
        self.assertEqual(json.loads(supplied[1].content), {
            "user_message": self.message,
            "available_memories": self.inventory,
        })
        self.assertEqual(result, {**self.content, "status": "completed"})
        self.assertEqual(self.inventory, original)

    def test_category_and_all_intents_accept_only_inventory_scoped_targets(self):
        for intent, category, message in (
            ("delete_category", "preferences", "Delete all my saved preferences."),
            ("delete_all", None, "Forget all my stored memories."),
        ):
            with self.subTest(intent=intent), patch.object(demo, "deletion_model") as model:
                content = {
                    **self.content, "intent": intent, "category": category,
                    "key": None, "evidence": message,
                }
                model.invoke.return_value = content
                result = demo.classify_deletion_intent(message, self.inventory)
                self.assertEqual(result, {**content, "status": "completed"})

    def test_rejects_invented_targets_invalid_scope_and_unverifiable_evidence(self):
        for update in (
            {"key": "preferred_language"},
            {"category": "projects"},
            {"intent": "delete_category"},
            {"intent": "delete_category", "category": "projects", "key": None},
            {"intent": "delete_all"},
            {"intent": "no_deletion"},
            {"intent": "ambiguous"},
            {"intent": "unsupported"},
            {"reason": " "},
            {"evidence": ""},
            {"evidence": " "},
            {"evidence": self.message.lower()},
        ):
            with self.subTest(update=update):
                with patch.object(demo, "deletion_model") as model, patch("builtins.print") as printing:
                    model.invoke.return_value = {**self.content, **update}
                    result = demo.classify_deletion_intent(self.message, self.inventory)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["intent"], "ambiguous")
                self.assertIsNone(result["category"])
                self.assertIsNone(result["key"])
                self.assertNotIn(self.message, str(printing.call_args_list))

    def test_empty_inventory_cannot_produce_a_delete_all_target(self):
        with patch.object(demo, "deletion_model") as model, patch("builtins.print"):
            model.invoke.return_value = {
                **self.content, "intent": "delete_all", "category": None, "key": None,
            }
            result = demo.classify_deletion_intent(self.message, [])
        self.assertEqual(result["status"], "failed")

    def test_preserves_non_deletion_and_ambiguous_outputs_with_null_targets(self):
        for intent in ("no_deletion", "ambiguous"):
            with self.subTest(intent=intent), patch.object(demo, "deletion_model") as model:
                model.invoke.return_value = {
                    **self.content, "intent": intent,
                    "category": None, "key": None, "evidence": "",
                }
                result = demo.classify_deletion_intent("What do you remember?", self.inventory)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["intent"], intent)

    def test_invalid_inventory_and_blank_message_do_not_call_provider(self):
        with patch.object(demo, "deletion_model") as model, patch("builtins.print"):
            for inventory in (
                [{"key": "name"}],
                [{"category": "profile", "key": ""}],
                [{"category": "profile", "key": "name", "value": object()}],
            ):
                with self.subTest(inventory=inventory):
                    result = demo.classify_deletion_intent(self.message, inventory)
                    self.assertEqual(result["status"], "failed")
            result = demo.classify_deletion_intent(" \n ", self.inventory)
            self.assertEqual(result["intent"], "no_deletion")
            self.assertEqual(result["status"], "completed")
        model.invoke.assert_not_called()

    def test_provider_and_parser_errors_are_failed_not_deletion_authorizations(self):
        for error in (
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException("Invalid provider output"),
        ):
            with self.subTest(error=type(error).__name__):
                with patch.object(demo, "deletion_model") as model, patch("builtins.print"):
                    model.invoke.side_effect = error
                    result = demo.classify_deletion_intent(self.message, self.inventory)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["intent"], "ambiguous")
                self.assertIsNone(result["category"])
                self.assertIsNone(result["key"])


class DeletionExperimentRunnerTests(unittest.TestCase):
    def test_runs_every_case_and_does_not_count_wrong_targets_or_failed_ambiguity_as_passes(self):
        outputs = [
            ("delete_single", "projects", "current_project"),
            ("delete_single", "projects", "current_project"),
            ("delete_category", "preferences", None),
            ("delete_all", None, None),
            ("no_deletion", None, None),
            ("no_deletion", None, None),
            ("ambiguous", None, None),
            ("no_deletion", None, None),
            ("no_deletion", None, None),
        ]
        requests = []

        def respond(messages):
            payload = json.loads(messages[1].content)
            requests.append(payload)
            index = len(requests) - 1
            if index == 6:
                raise OutputParserException("Invalid output")
            intent, category, key = outputs[index]
            return {
                "intent": intent,
                "category": category,
                "key": key,
                "reason": "Test classification.",
                "evidence": payload["user_message"],
            }

        with patch.object(demo, "deletion_model") as model, patch("builtins.print") as printing:
            model.invoke.side_effect = respond
            success = demo.run_deletion_experiments()
        self.assertFalse(success)
        self.assertEqual(model.invoke.call_count, 9)
        printing.assert_any_call("\n7/9 experiments passed.")
        self.assertEqual(requests[-1]["user_message"], "Delete Alex's programming language preference.")
        self.assertTrue(all(
            request["available_memories"] == requests[0]["available_memories"]
            for request in requests
        ))
        self.assertEqual(requests[0]["available_memories"][0]["value"], "Tim")


if __name__ == "__main__":
    unittest.main()
