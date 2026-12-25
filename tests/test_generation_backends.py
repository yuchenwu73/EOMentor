import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from swift.infer_engine import InferRequest, RequestConfig

from eomentor.grounding.backends import VLLM_SETTINGS, SwiftBackend, VllmBackend


class GenerationBackendTests(unittest.TestCase):
    """Check both engine adapters against the same requests without loading model weights."""
    def backend(self, cls, replies):
        backend = cls.__new__(cls)
        backend.engine = Mock()
        backend.engine.infer.return_value = replies
        backend.seed = 123
        return backend

    def test_greedy_requests_preserve_order_images_tools_and_raw_replies(self):
        call = SimpleNamespace(function=SimpleNamespace(name="crop_zoom", arguments='{"region_id":"G2_R0_C0"}'))
        messages = [SimpleNamespace(content=None, tool_calls=[call]),
                    SimpleNamespace(content="<answer>box</answer>", tool_calls=None)]
        replies = [
            SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                            usage=SimpleNamespace(completion_tokens=count))
            for message, finish, count in zip(messages, ["tool_calls", "stop"], [8, 4])
        ]
        requests = [
            {"messages": [{"role": "user", "content": "<image>locate the vehicle"}],
             "images": ["original.jpg"], "tools": [{"type": "function", "function": {"name": "crop_zoom"}}]},
            {"messages": [{"role": "user", "content": "Answer from this crop"}], "images": ["crop.jpg"]},
        ]
        for cls in (SwiftBackend, VllmBackend):
            with self.subTest(cls=cls.__name__):
                backend = self.backend(cls, replies)
                result = backend.generate_many(requests, 44)
                inputs, config = backend.engine.infer.call_args.args
                self.assertEqual(inputs, [InferRequest(**r) for r in requests])
                self.assertEqual(config, RequestConfig(max_tokens=44, temperature=0.0, top_p=1.0, top_k=0,
                                                       repetition_penalty=1.0, seed=123))
                self.assertEqual(backend.engine.infer.call_args.kwargs, {"use_tqdm": False})
                self.assertEqual(result, [
                    {"text": "", "tool_calls": [{"name": "crop_zoom", "arguments": call.function.arguments}],
                     "completion_tokens": 8, "finish_reason": "tool_calls"},
                    {"text": "<answer>box</answer>", "tool_calls": [], "completion_tokens": 4,
                     "finish_reason": "stop"},
                ])

    def test_backend_errors_reach_the_caller(self):
        failure = RuntimeError("engine failed")
        for cls in (SwiftBackend, VllmBackend):
            with self.subTest(cls=cls.__name__):
                backend = self.backend(cls, [failure])
                with self.assertRaises(RuntimeError) as raised:
                    backend.generate_many([{"messages": []}], 2)
                self.assertIs(raised.exception, failure)

    def test_empty_batches_and_vllm_chunk_limit(self):
        swift = self.backend(SwiftBackend, [])
        self.assertEqual(swift.generate_many([], 2), [])
        swift.engine.infer.assert_called_once()

        vllm = self.backend(VllmBackend, [])
        self.assertEqual(vllm.generate_many([], 2), [])
        limit = VLLM_SETTINGS["chunk_size"]
        with self.assertRaisesRegex(ValueError, "chunk size"):
            vllm.generate_many([{"messages": []}] * (limit + 1), 2)
        vllm.engine.infer.assert_not_called()
        vllm.generate_many([{"messages": []}] * limit, 2)
        vllm.engine.infer.assert_called_once()
