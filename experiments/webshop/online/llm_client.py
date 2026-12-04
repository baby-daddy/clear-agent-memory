"""One accounting path for task parsing, actions, and recovery generation."""
from __future__ import annotations

import json
import hashlib
import math
import os
import ssl
import time
from dataclasses import asdict, dataclass
from contextlib import suppress

import requests


RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _transient_connection_error(error):
    """Inspect wrapped TLS errors without exposing their potentially sensitive text."""
    pending, seen, messages, tls_error = [error], set(), [], False
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return False
        tls_error |= isinstance(current, (ssl.SSLError, requests.exceptions.SSLError))
        messages.append(str(current).lower())
        pending.extend(value for value in (
            current.__cause__, current.__context__, getattr(current, 'reason', None), *current.args
        ) if isinstance(value, BaseException))
    detail = ' '.join(messages)
    if any(marker in detail for marker in (
        'certificate', 'hostname', 'doesn\'t match', 'does not match',
        'unknown ca', 'unknown_ca', 'self signed', 'self-signed',
        'wrong_version_number', 'unsupported_protocol', 'no ciphers available',
        'no shared cipher', 'protocol_version',
    )):
        return False
    # Unknown TLS failures may be configuration errors. Retry only transient signals.
    return not tls_error or any(marker in detail for marker in (
        'eof', 'timed out', 'timeout', 'reset', 'closed', 'broken pipe',
    ))


class BudgetExhausted(RuntimeError):
    pass


class PurposeLimitExhausted(BudgetExhausted):
    """An auxiliary request allowance ended; ordinary actions can continue."""


class ModelRequestError(RuntimeError):
    """Sanitized failure metadata; never includes URLs, headers or provider bodies."""
    def __init__(self, kind, *, retryable=False, status_code=None):
        self.kind, self.retryable, self.status_code = kind, retryable, status_code
        super().__init__(f'Model endpoint returned HTTP {status_code}' if status_code else kind)


@dataclass(frozen=True)
class RetryPolicy:
    # A bound on HTTP attempts for one completion, also subject to the episode budget.
    max_attempts: int = 8
    initial_delay: float = 1.0
    max_delay: float = 15.0

    def __post_init__(self):
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 8:
            raise ValueError('Retry attempts must be an integer from 1 to 8')
        if not all(math.isfinite(x) and 0 <= x <= 60 for x in (self.initial_delay, self.max_delay)):
            raise ValueError('Retry delays must be finite and between 0 and 60 seconds')


@dataclass
class Budget:
    max_calls: int = 80
    max_tokens: int = 100000
    calls: int = 0
    charged_tokens: int = 0
    reported_tokens: int = 0
    estimated_calls: int = 0

    @staticmethod
    def estimate(prompt):
        # Deliberately conservative admission estimate; not a provider tokenizer.
        return len(prompt.encode('utf-8')) + 64

    def can_call(self, prompt, output_tokens):
        return self.calls < self.max_calls and self.charged_tokens + self.estimate(prompt) + output_tokens <= self.max_tokens

    def to_dict(self):
        return asdict(self)


class ChatClient:
    def __init__(self, budget=None, on_event=None, transport=None, retry_policy=None,
                 session_factory=None):
        self.budget = budget or Budget()
        self.on_event = on_event or (lambda event: None)
        self.retry_policy = retry_policy or RetryPolicy()
        self._session_factory = session_factory or (requests.Session if transport is None else None)
        self.http = transport if transport is not None else self._session_factory()
        self.model = os.environ.get('OPENAI_MODEL', 'gpt-5-mini')
        base = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
        self.url = base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
        self.purpose_limits = {}
        self.purpose_calls = {}

    def set_purpose_limits(self, **limits):
        if any(type(v) is not int or v < 0 for v in limits.values()):
            raise ValueError('Purpose limits must be nonnegative integers')
        self.purpose_limits = dict(limits)
        self.purpose_calls = {}

    def _check_purpose_limit(self, purpose):
        group = 'recovery' if purpose.startswith('recovery_') else purpose
        limit = self.purpose_limits.get(group, 0)
        if limit and self.purpose_calls.get(group, 0) >= limit:
            raise PurposeLimitExhausted(f'{group} HTTP attempt cap reached ({limit})')
        return group

    def complete(self, prompt, purpose='action', output_tokens=1200):
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('Set OPENAI_API_KEY in the environment or the configured .env file')
        if type(output_tokens) is not int or output_tokens <= 0:
            raise ValueError('Output token limit must be a positive integer')
        if not isinstance(prompt, str):
            raise ValueError('Prompt must be text')
        payload = {'model': self.model, 'messages': [{'role': 'user', 'content': prompt}], 'max_completion_tokens': output_tokens}
        if os.environ.get('OPENAI_TEMPERATURE'):
            try:
                temperature = float(os.environ['OPENAI_TEMPERATURE'])
                if not math.isfinite(temperature):
                    raise ValueError
                payload['temperature'] = temperature
            except ValueError:
                raise ValueError('OPENAI_TEMPERATURE must be finite numeric text') from None
        proxy = os.environ.get('PROXY_URL')
        if os.environ.get('USE_PROXY') == '1' and not proxy:
            raise ValueError('USE_PROXY=1 requires PROXY_URL')
        proxies = {'http': proxy, 'https': proxy} if os.environ.get('USE_PROXY', '0') == '1' else None
        prompt_sha256 = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            group = self._check_purpose_limit(purpose)
            if not self.budget.can_call(prompt, output_tokens):
                raise BudgetExhausted('Model call/token budget exhausted')
            reservation = self.budget.estimate(prompt) + output_tokens
            self.budget.calls += 1
            self.budget.charged_tokens += reservation
            self.purpose_calls[group] = self.purpose_calls.get(group, 0) + 1
            usage, content, failure = {}, '', None
            response, status_code = None, None
            reset_connection = False
            try:
                response = self.http.post(self.url, headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']},
                                          json=payload, timeout=180, proxies=proxies, verify=True,
                                          allow_redirects=False)
                status_code = response.status_code
                if status_code != 200:
                    # Provider response bodies can echo credentials; do not log them.
                    raise ModelRequestError('http_error', status_code=status_code,
                                            retryable=status_code in RETRYABLE_STATUS_CODES)
                data = response.json()
                if not isinstance(data, dict):
                    raise ModelRequestError('invalid_response', retryable=True)
                raw_usage = data.get('usage')
                # Only retain numeric accounting fields; malformed usage is unknown.
                usage = {k: v for k, v in (raw_usage.items() if isinstance(raw_usage, dict) else [])
                         if k in {'prompt_tokens', 'completion_tokens', 'total_tokens'} and type(v) is int and v >= 0}
                content = (data.get('choices') or [{}])[0].get('message', {}).get('content') or ''
                if not isinstance(content, str) or not content.strip():
                    content = ''
                    raise ModelRequestError('empty_or_non_text_response', retryable=True)
            except ModelRequestError as exc:
                failure = exc
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError) as exc:
                reset_connection = _transient_connection_error(exc)
                failure = ModelRequestError(type(exc).__name__, retryable=reset_connection)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                # Errors preparing the request are permanent; malformed responses can recover.
                failure = ModelRequestError('invalid_response' if response is not None else 'invalid_request',
                                            retryable=response is not None)
            except Exception as exc:
                failure = ModelRequestError(type(exc).__name__)
            finally:
                if response is not None and hasattr(response, 'close'):
                    # Cleanup must not hide a request's outcome or skip its accounting.
                    with suppress(Exception):
                        response.close()
            total = usage.get('total_tokens')
            if type(total) is int and total >= 0:
                self.budget.charged_tokens += total - reservation
                self.budget.reported_tokens += total
            else:
                self.budget.estimated_calls += 1
            self.on_event({'event': 'model_call', 'purpose': purpose, 'attempt': attempt, 'usage': usage,
                           'call_index': self.budget.calls, 'prompt_sha256': prompt_sha256,
                           'status_code': status_code, 'error_kind': failure.kind if failure else '',
                           'retryable': bool(failure and failure.retryable),
                           'charged_tokens': total if type(total) is int else reservation,
                           'error': str(failure) if failure else '',
                           'raw_model': content, 'budget': self.budget.to_dict()})
            if failure is None:
                return content.strip()
            if not failure.retryable or attempt == self.retry_policy.max_attempts:
                raise failure
            self._check_purpose_limit(purpose)
            if not self.budget.can_call(prompt, output_tokens):
                raise BudgetExhausted('Model call/token budget exhausted before retry')
            if reset_connection and self._session_factory is not None:
                with suppress(Exception):
                    self.http.close()
                self.http = self._session_factory()
            delay = min(self.retry_policy.max_delay, self.retry_policy.initial_delay * 2 ** (attempt - 1))
            self.on_event({'event': 'model_retry', 'purpose': purpose, 'after_call': self.budget.calls,
                           'next_attempt': attempt + 1, 'error_kind': failure.kind, 'delay_seconds': delay,
                           'connection_rebuilt': reset_connection and self._session_factory is not None,
                           'budget': self.budget.to_dict()})
            time.sleep(delay)


def parse_json(text):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected one JSON object')
    return value
