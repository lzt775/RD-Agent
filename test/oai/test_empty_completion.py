from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from rdagent.oai.backend import litellm as adapter
from rdagent.oai.backend.base import EmptyChatCompletionError


class EmptyCompletionTest(TestCase):
    def test_null_content_is_reported_before_continuation_or_outer_retry(self):
        usage = SimpleNamespace(completion_tokens=1024, completion_tokens_details=SimpleNamespace(reasoning_tokens=1024))
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None),
                                                            finish_reason="length")], usage=usage)
        with (
            patch.object(adapter, "logger") as log,
            patch.object(adapter.LITELLM_SETTINGS, "chat_stream", False),
            patch.object(adapter, "completion", return_value=response) as completion,
            patch.object(adapter, "completion_cost", return_value=0),
            patch.object(adapter, "token_counter", return_value=0),
            patch.object(adapter.LiteLLMAPIBackend, "get_complete_kwargs", return_value={"model":"offline"}),
        ):
            backend = adapter.LiteLLMAPIBackend(False, False, False, False)
            with self.assertRaisesRegex(EmptyChatCompletionError, "finish_reason=length"):
                backend.build_messages_and_create_chat_completion("test", "test", reject_empty_response=True)
            completion.assert_called_once()
            self.assertNotIn("reject_empty_response", completion.call_args.kwargs)
            metrics = log.log_object.call_args.args[0]
            self.assertEqual(metrics["finish_reason"], "length")
            self.assertEqual(metrics["provider_reasoning_tokens"], 1024)
