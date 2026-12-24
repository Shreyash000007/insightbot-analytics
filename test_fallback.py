import json
import unittest
from unittest.mock import Mock, patch

import requests

from llm_fallback import FallbackTransport, key_pool


def response(status, payload=None, retry='60'):
    result = Mock(status_code=status, headers={'retry-after': retry})
    result.json.return_value = payload or {}
    result.iter_content.return_value = [json.dumps(payload or {}).encode('utf-8')]
    return result


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict('os.environ', {
            'GEMINI_API_KEYS': 'gemini-two', 'GROQ_API_KEYS': 'groq-one,groq-two',
            'GROQ_MODEL': 'llama-3.3-70b-versatile', 'LLM_REQUEST_INTERVAL_SECONDS': '0'}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def client(self):
        return FallbackTransport('gemini-one', 'models/gemini-2.5-flash', 3)

    def test_deduplicates_keys_preserving_order(self):
        self.assertEqual(key_pool('one', 'two,one,three'), ['one', 'two', 'three'])

    def test_fallback_gemini_model_preserves_primary_model(self):
        with patch.dict('os.environ', {'GEMINI_FALLBACK_MODEL': 'models/gemini-3.1-flash-lite'}):
            client = self.client()
        self.assertEqual(client.slots[0]['model'], 'models/gemini-2.5-flash')
        self.assertEqual(client.slots[1]['model'], 'models/gemini-3.1-flash-lite')

    @patch('llm_fallback.requests.post')
    def test_quota_then_invalid_key_then_groq_success(self, post):
        post.side_effect = [response(429), response(400), response(200, {
            'choices': [{'message': {'content': 'OK'}}], 'usage': {'total_tokens': 8}})]
        client = self.client()
        self.assertEqual(client._call('hello'), ('OK', None))
        self.assertEqual([e['provider'] for e in client.events], ['gemini', 'gemini', 'groq'])
        self.assertEqual(client.events[-1]['total_tokens'], 8)
        self.assertEqual(post.call_args.kwargs['headers']['Authorization'], 'Bearer groq-one')
        self.assertTrue(client.slots[1]['disabled'])
        self.assertGreater(client.slots[0]['ready_at'], 0)

    @patch('llm_fallback.requests.post')
    def test_cooling_and_invalid_slots_are_skipped(self, post):
        post.side_effect = [response(429), response(401), response(200, {
            'choices': [{'message': {'content': 'first'}}]}), response(200, {
            'choices': [{'message': {'content': 'second'}}]})]
        client = self.client()
        client._call('first')
        self.assertEqual(client._call('second'), ('second', None))
        self.assertEqual(post.call_count, 4)
        self.assertEqual(client.events[-1]['provider'], 'groq')

    @patch('llm_fallback.requests.post')
    def test_all_unavailable_stops_without_repeating_requests(self, post):
        post.return_value = response(429)
        client = self.client()
        self.assertIsNotNone(client._call('hello')[1])
        self.assertIsNotNone(client._call('hello')[1])
        self.assertEqual(post.call_count, 4)

    @patch('llm_fallback.requests.post')
    def test_transport_errors_do_not_expose_secrets(self, post):
        post.side_effect = requests.Timeout('secret-gemini-one in request URL')
        client = self.client()
        _, error = client._call('hello')
        serialized = json.dumps(client.events) + error
        self.assertNotIn('secret', serialized)
        self.assertNotIn('gemini-one', serialized)
        self.assertNotIn('groq-one', serialized)

    @patch('llm_fallback.requests.post')
    def test_request_budget_includes_failed_fallback_attempts(self, post):
        post.return_value = response(429)
        client = self.client()
        client.request_budget = 2
        _, error = client._call('hello')
        self.assertEqual(post.call_count, 2)
        self.assertIn('budget exhausted', error)

    @patch('llm_fallback.requests.post')
    def test_gemini_parsing_skips_thought_parts(self, post):
        post.return_value = response(200, {'candidates': [{'content': {'parts': [
            {'text': 'hidden', 'thought': True}, {'text': 'answer'}]}}],
            'usageMetadata': {'totalTokenCount': 12}})
        client = self.client()
        self.assertEqual(client._call('hello'), ('answer', None))
        self.assertEqual(client.events[-1]['total_tokens'], 12)
        self.assertEqual(post.call_args.kwargs['json']['generationConfig']['maxOutputTokens'], 4096)


if __name__ == '__main__':
    unittest.main()
