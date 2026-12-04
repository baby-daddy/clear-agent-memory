"""Input compatibility and HTTP recovery without real network calls."""
import copy
import json
import os
import ssl
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from llm_client import Budget, BudgetExhausted, ChatClient, ModelRequestError, RetryPolicy, parse_json
from semantic_progress import TaskSpec


class InputTests(unittest.TestCase):
    def spec(self, value=50.0):
        return {'constraints': [
            {'id': 'p', 'kind': 'product', 'value': 'shirt', 'source_quote': 'shirt'},
            {'id': 'price', 'kind': 'price', 'value': value, 'source_quote': 'lower than 50.00'}]}

    def test_price_restores_source_spelling_without_mutating_input(self):
        for value in (50, 50.0, '50', '50.0', '50.00', '5e1'):
            with self.subTest(value=value):
                data = self.spec(value)
                original = copy.deepcopy(data)
                spec = TaskSpec.from_dict(data, 'shirt lower than 50.00')
                self.assertEqual(spec.constraints[-1].value, '50.00')
                self.assertEqual(data, original)
                self.assertEqual(TaskSpec.from_dict(spec.to_dict(), spec.instruction), spec)

    def test_invalid_numeric_bounds_remain_rejected(self):
        for value in (True, False, None, [], {}, float('inf'), float('nan'), 'sNaN', '-50', '500', '50.01'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TaskSpec.from_dict(self.spec(value), 'shirt lower than 50.00')

    def test_price_quote_may_include_sentence_punctuation(self):
        data = self.spec()
        data['constraints'][-1]['source_quote'] += '.'
        spec = TaskSpec.from_dict(data, 'shirt lower than 50.00.')
        self.assertEqual(spec.constraints[-1].value, '50.00')

    def test_numeric_substring_cannot_change_the_bound(self):
        for quote in ('lower than 150.00', 'lower than -50.00', 'lower than 1,050.00'):
            data = self.spec()
            data['constraints'][-1]['source_quote'] = quote
            with self.subTest(quote=quote), self.assertRaises(ValueError):
                TaskSpec.from_dict(data, 'shirt ' + quote)

    def test_all_supported_aliases_keep_every_constraint(self):
        aliases = {'use': 'attribute', 'audience': 'attribute', 'material': 'attribute',
                   'brand': 'attribute', 'feature': 'attribute', 'color': 'option',
                   'size': 'option', 'quantity': 'option', 'flavor': 'option'}
        data = self.spec()
        for alias in aliases:
            data['constraints'].append({'id': alias, 'kind': ' ' + alias.upper() + ' ',
                                        'value': alias, 'source_quote': alias})
        spec = TaskSpec.from_dict(data, 'shirt lower than 50.00 ' + ' '.join(aliases))
        self.assertEqual(len(spec.constraints), len(data['constraints']))
        for c in spec.constraints[2:]:
            self.assertEqual((c.kind, c.value, c.source_quote), (aliases[c.id], c.id, c.id))

    def test_malformed_containers_fail_with_schema_error(self):
        for data in (None, [], {}, {'constraints': None}, {'constraints': {}},
                     {'constraints': [None]}, {'constraints': [{}]}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                TaskSpec.from_dict(data, 'shirt')

    def test_bad_field_types_unknown_fields_and_unknown_kinds_are_not_dropped(self):
        for field, value in (('id', []), ('source_quote', None), ('group', {}),
                             ('value', ['shirt']), ('kind', 'imaginary'), ('new_field', 'text')):
            data = self.spec()
            data['constraints'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                TaskSpec.from_dict(data, 'shirt lower than 50.00')



class Response:
    def __init__(self, status=200, usage=None, content='click[Buy Now]', headers=None):
        self.status_code, self.headers = status, headers or {}
        self.data = {'usage': usage, 'choices': [{'message': {'content': content}}]}
        self.closed = False

    def json(self):
        return self.data

    def close(self):
        self.closed = True


class Transport:
    def __init__(self, *outcomes):
        self.outcomes, self.calls, self.closed = list(outcomes), [], False

    def post(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self):
        self.closed = True


class TransportTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'OPENAI_API_KEY': 'PRIVATE_TEST_KEY', 'OPENAI_TEMPERATURE': '0',
                                      'OPENAI_BASE_URL': 'https://example.invalid/v1', 'USE_PROXY': '1',
                                      'PROXY_URL': 'http://proxy.example.invalid:8080'})
        env.start()
        self.addCleanup(env.stop)
        sleeper = patch('llm_client.time.sleep')
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)
        self.events = []

    def client(self, transport, **kwargs):
        return ChatClient(on_event=self.events.append, transport=transport, **kwargs)

    def test_ssl_rebuilds_connection_and_retries_identical_request(self):
        first = Transport(requests.exceptions.SSLError('unexpected EOF PRIVATE_TEST_KEY'))
        response = Response(usage={'total_tokens': 12})
        second = Transport(response)
        client = self.client(first, session_factory=lambda: second)
        self.assertEqual(client.complete('task', 'task_spec', 10), 'click[Buy Now]')
        self.assertTrue(first.closed and response.closed)
        self.assertEqual(first.calls, second.calls)
        self.assertIs(first.calls[0][1]['verify'], True)
        self.assertEqual(first.calls[0][1]['proxies']['https'], 'http://proxy.example.invalid:8080')
        self.assertEqual(client.budget.calls, 2)
        self.assertEqual(client.budget.charged_tokens, Budget.estimate('task') + 10 + 12)
        self.assertEqual(client.budget.reported_tokens, 12)
        self.assertEqual(client.budget.estimated_calls, 1)
        self.assertNotIn('PRIVATE_TEST_KEY', json.dumps(self.events))
        self.assertEqual([e['call_index'] for e in self.events if e['event'] == 'model_call'], [1, 2])

    def test_retryable_statuses_and_transport_failures_can_recover(self):
        outcomes = [Response(status=s) for s in (408, 429, 500, 502, 503, 504)]
        outcomes += [requests.exceptions.ProxyError('proxy down'), requests.exceptions.ReadTimeout('slow'),
                     requests.exceptions.ConnectTimeout('slow'), requests.exceptions.ConnectionError('reset')]
        for failure in outcomes:
            with self.subTest(failure=type(failure).__name__):
                client = self.client(Transport(failure, Response(usage={'total_tokens': 20})))
                client.complete('hi', output_tokens=10)
                self.assertEqual(client.budget.calls, 2)

    def test_auth_and_request_errors_are_not_retried(self):
        for status in (400, 401, 403, 404, 422):
            with self.subTest(status=status):
                client = self.client(Transport(Response(status)))
                with self.assertRaises(ModelRequestError) as caught:
                    client.complete('hi', output_tokens=10)
                self.assertFalse(caught.exception.retryable)
                self.assertEqual(client.budget.calls, 1)
        self.sleep.assert_not_called()

    def test_certificate_verification_failure_stops_without_disabling_tls(self):
        transport = Transport(requests.exceptions.SSLError('CERTIFICATE_VERIFY_FAILED PRIVATE_TEST_KEY'))
        client = self.client(transport)
        with self.assertRaises(ModelRequestError) as caught:
            client.complete('hi', output_tokens=10)
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(client.budget.calls, 1)
        self.assertIs(transport.calls[0][1]['verify'], True)
        self.assertNotIn('PRIVATE_TEST_KEY', str(caught.exception))

    def test_retry_limit_is_finite_with_capped_backoff(self):
        client = self.client(Transport(*(Response(503) for _ in range(8))))
        with self.assertRaises(ModelRequestError):
            client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.calls, 8)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1, 2, 4, 8, 15, 15, 15])

    def test_call_budget_blocks_retry_without_sleep_or_extra_request(self):
        transport = Transport(Response(503), Response())
        client = self.client(transport, budget=Budget(max_calls=1, max_tokens=10000))
        with self.assertRaises(BudgetExhausted):
            client.complete('hi', output_tokens=10)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(client.budget.estimated_calls, 1)
        self.sleep.assert_not_called()

    def test_token_budget_blocks_retry_and_counts_failed_reservation(self):
        reservation = Budget.estimate('hi') + 10
        transport = Transport(Response(503))
        client = self.client(transport, budget=Budget(max_tokens=reservation))
        with self.assertRaises(BudgetExhausted):
            client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.charged_tokens, reservation)
        self.assertEqual(len(transport.calls), 1)

    def test_no_budget_means_no_request(self):
        transport = Transport()
        client = self.client(transport, budget=Budget(max_tokens=1))
        with self.assertRaises(BudgetExhausted):
            client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.calls, 0)
        self.assertFalse(transport.calls)

    def test_invalid_usage_is_estimated_consistently(self):
        for usage in (None, [], {'total_tokens': True}, {'total_tokens': -1}, {'total_tokens': '12'}):
            with self.subTest(usage=usage):
                client = self.client(Transport(Response(usage=usage)))
                client.complete('hi', output_tokens=10)
                self.assertEqual(client.budget.estimated_calls, 1)
                self.assertEqual(client.budget.charged_tokens, self.events[-1]['charged_tokens'])
                self.assertEqual(client.budget.reported_tokens, 0)

    def test_empty_output_retry_keeps_reported_usage(self):
        client = self.client(Transport(Response(usage={'total_tokens': 5}, content=''),
                                       Response(usage={'total_tokens': 9})))
        client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.reported_tokens, 14)
        self.assertEqual(client.budget.charged_tokens, 14)

    def test_retry_after_does_not_change_requested_backoff(self):
        client = self.client(Transport(*(Response(429, headers={'Retry-After': '9999'}) for _ in range(7)),
                                       Response()))
        client.complete('hi', output_tokens=10)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1, 2, 4, 8, 15, 15, 15])

    def test_seven_ssl_failures_then_success_share_budget_and_rebuild_every_session(self):
        sessions = [Transport(requests.exceptions.SSLError('UNEXPECTED_EOF_WHILE_READING')) for _ in range(7)]
        sessions.append(Transport(Response(usage={'total_tokens': 12})))
        with patch('llm_client.requests.Session', side_effect=sessions) as factory:
            client = ChatClient(on_event=self.events.append)
            self.assertEqual(client.complete('hi', output_tokens=10), 'click[Buy Now]')
        self.assertEqual(factory.call_count, 8)
        self.assertTrue(all(s.closed for s in sessions[:-1]))
        self.assertTrue(all(s.calls == sessions[0].calls for s in sessions))
        self.assertEqual(client.budget.calls, 8)
        self.assertEqual(client.budget.estimated_calls, 7)
        self.assertEqual(client.budget.charged_tokens, 7 * (Budget.estimate('hi') + 10) + 12)
        failures = [e for e in self.events if e['event'] == 'model_call' and e['error']]
        retries = [e for e in self.events if e['event'] == 'model_retry']
        self.assertEqual([e['error_kind'] for e in failures], ['SSLError'] * 7)
        self.assertEqual([e['delay_seconds'] for e in retries], [1, 2, 4, 8, 15, 15, 15])
        self.assertTrue(all(e['connection_rebuilt'] for e in retries))

    def test_eighth_ssl_failure_stops_without_ninth_request(self):
        sessions = [Transport(requests.exceptions.SSLError('unexpected EOF')) for _ in range(8)]
        with patch('llm_client.requests.Session', side_effect=sessions) as factory:
            client = ChatClient(on_event=self.events.append)
            with self.assertRaises(ModelRequestError):
                client.complete('hi', output_tokens=10)
        self.assertEqual(factory.call_count, 8)
        self.assertEqual(client.budget.calls, 8)
        self.assertEqual(client.budget.estimated_calls, 8)
        self.assertEqual(self.sleep.call_count, 7)

    def test_wrapped_certificate_and_permanent_tls_errors_do_not_retry(self):
        certificate = ssl.SSLCertVerificationError(1, 'opaque verification failure')
        wrapped = requests.exceptions.ConnectionError('connection wrapper')
        wrapped.__cause__ = certificate
        errors = [wrapped, requests.exceptions.SSLError(certificate)]
        errors += [requests.exceptions.SSLError(message) for message in (
            "hostname 'example' doesn't match 'other'", 'self signed certificate',
            'WRONG_VERSION_NUMBER', 'UNSUPPORTED_PROTOCOL', 'unknown TLS failure')]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                transport = Transport(error)
                client = self.client(transport)
                with self.assertRaises(ModelRequestError) as caught:
                    client.complete('hi', output_tokens=10)
                self.assertFalse(caught.exception.retryable)
                self.assertEqual(client.budget.calls, 1)
                self.assertEqual(client.budget.estimated_calls, 1)
                self.assertFalse(transport.closed)
        self.sleep.assert_not_called()

    def test_request_preparation_errors_are_not_retried(self):
        for error in (ValueError('bad parameter PRIVATE_TEST_KEY'), TypeError('bad parameter'),
                      requests.exceptions.InvalidURL('bad URL'), requests.exceptions.InvalidHeader('bad header'),
                      requests.exceptions.InvalidSchema('bad schema')):
            with self.subTest(error=type(error).__name__):
                client = self.client(Transport(error))
                with self.assertRaises(ModelRequestError) as caught:
                    client.complete('hi', output_tokens=10)
                self.assertFalse(caught.exception.retryable)
                self.assertEqual(client.budget.calls, 1)
        self.sleep.assert_not_called()
        self.assertNotIn('PRIVATE_TEST_KEY', json.dumps(self.events))

    def test_malformed_json_can_retry_but_every_attempt_is_charged(self):
        response = Response()
        def invalid_json():
            raise ValueError('malformed JSON')
        response.json = invalid_json
        client = self.client(Transport(response, Response()))
        client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.calls, 2)
        self.assertEqual(client.budget.estimated_calls, 2)
        self.assertEqual(client.budget.charged_tokens, 2 * (Budget.estimate('hi') + 10))

    def test_connection_and_truncated_response_failures_rebuild_session(self):
        for error in (requests.exceptions.ConnectionError('reset'), requests.exceptions.ConnectTimeout('slow'),
                      requests.exceptions.ReadTimeout('slow'), requests.exceptions.ChunkedEncodingError('truncated')):
            with self.subTest(error=type(error).__name__):
                first, second = Transport(error), Transport(Response())
                client = self.client(first, session_factory=lambda: second)
                client.complete('hi', output_tokens=10)
                self.assertTrue(first.closed)
                self.assertEqual(first.calls, second.calls)
                self.assertEqual(client.budget.calls, 2)

    def test_redirect_cannot_hide_extra_http_attempts(self):
        transport = Transport(Response(307, headers={'Location': 'https://other.invalid'}))
        client = self.client(transport)
        with self.assertRaises(ModelRequestError):
            client.complete('hi', output_tokens=10)
        self.assertFalse(transport.calls[0][1]['allow_redirects'])
        self.assertEqual(client.budget.calls, 1)
        self.sleep.assert_not_called()

    def test_all_completion_purposes_share_budget(self):
        client = self.client(Transport(Response(503), Response(usage={'total_tokens': 12}), Response()),
                             budget=Budget(max_calls=3))
        client.complete('parse task', 'task_spec', 10)
        client.complete('repair', 'recovery_local', 10)
        with self.assertRaises(BudgetExhausted):
            client.complete('act', 'action', 10)
        self.assertEqual(client.budget.calls, 3)
        self.assertEqual(client.budget.estimated_calls, 2)

    def test_invalid_settings_do_not_create_charged_phantom_attempt(self):
        transport = Transport()
        client = self.client(transport)
        with patch.dict(os.environ, {'OPENAI_TEMPERATURE': 'PRIVATE_TEST_KEY'}):
            with self.assertRaises(ValueError) as caught:
                client.complete('hi')
        self.assertEqual(client.budget.calls, 0)
        self.assertNotIn('PRIVATE_TEST_KEY', str(caught.exception))

    def test_retry_policy_rejects_unbounded_configuration(self):
        for kwargs in ({'max_attempts': 0}, {'max_attempts': 9}, {'max_attempts': True},
                       {'initial_delay': float('inf')}, {'max_delay': -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)

    def test_response_cleanup_failure_does_not_lose_usage(self):
        response = Response(usage={'total_tokens': 12})
        def broken_close():
            raise OSError('cleanup failed')
        response.close = broken_close
        client = self.client(Transport(response))
        client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.reported_tokens, 12)
        self.assertEqual(self.events[-1]['budget']['calls'], 1)


if __name__ == '__main__':
    unittest.main()
