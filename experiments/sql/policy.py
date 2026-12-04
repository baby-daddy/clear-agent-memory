"""Request accounting for both SQL protocols."""
from datetime import datetime, timezone
import json
import os
import re
import time

import requests


def sampling_temperature(model):
    override = os.getenv('SQL_TEMPERATURE')
    if override and override.lower() != 'default':
        return float(override)
    if override or model == 'gpt-5-mini' or model.startswith('gpt-5-mini-'):
        return None
    return 0.0


class ModelMismatch(RuntimeError):
    pass


class MeasuredPolicy:
    def __init__(self, model, call_log):
        self.model = model
        self.secret = os.environ['OPENAI_API_KEY']
        base_url = (os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1').rstrip('/')
        self.chat_url = base_url + '/chat/completions'
        self.max_tokens = int(os.environ.get('OPENAI_MAX_TOKENS', '8192'))
        self.temperature = sampling_temperature(model)
        self.calls = []
        self.call_log = call_log

    def _payload(self, prompt, turn, token_key):
        payload = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': 'You are an expert SQL agent. Output the next ReAct Thought and Action only.'},
                {'role': 'user', 'content': prompt + f'\nThought {turn}:'},
            ],
            token_key: self.max_tokens,
        }

        if self.temperature is not None:
            payload['temperature'] = self.temperature
        return payload

    def next(self, prompt, turn):
        headers = {'Authorization': 'Bearer ' + self.secret, 'Content-Type': 'application/json'}
        last_error = ''
        for attempt in range(1, 7):
            token_key = 'max_completion_tokens' if attempt <= 3 else 'max_tokens'
            record = {'turn': turn, 'attempt': attempt, 'started_utc': datetime.now(timezone.utc).isoformat(),
                      'token_parameter': token_key, 'http_status': None, 'usage': None}
            started = time.perf_counter()
            text = ''
            try:
                response = requests.post(self.chat_url, headers=headers,
                                         json=self._payload(prompt, turn, token_key),
                                         timeout=240)
                record['http_status'] = response.status_code
                data = response.json()
                record['response_model'] = data.get('model')
                record['usage'] = data.get('usage')
                if response.status_code != 200:
                    raise RuntimeError(f'HTTP {response.status_code}')
                reported = data.get('model') or ''
                if reported != self.model and not re.fullmatch(re.escape(self.model) + r'-\d{4}-\d{2}-\d{2}', reported):
                    record['error'] = 'Incompatible model identifier'
                    raise ModelMismatch(f'Expected {self.model!r}, received {reported!r}')
                text = (data.get('choices', [{}])[0].get('message', {}).get('content') or '').strip()
                if not text:
                    raise RuntimeError('Empty model content')
            except ModelMismatch:
                raise
            except Exception as exc:
                last_error = str(exc).replace(self.secret, '[redacted]')
                record['error'] = last_error
            finally:
                record['elapsed_seconds'] = time.perf_counter() - started
                self.calls.append(record)
                with self.call_log.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
            if text:
                return text if text.lower().startswith('thought') else f'Thought {turn}: {text}'
            # Authentication/model access failures cannot be corrected by agent actions.
            if record['http_status'] in (401, 403, 404):
                break
            time.sleep(min(30, 2 * attempt))
        raise RuntimeError('LLM call failed: ' + last_error)


def usage_totals(calls):
    inputs = outputs = total = 0
    missing = 0
    for call in calls:
        usage = call.get('usage') or {}
        p, c, t = usage.get('prompt_tokens'), usage.get('completion_tokens'), usage.get('total_tokens')
        if p is not None:
            inputs += int(p)
        if c is not None:
            outputs += int(c)
        if t is not None:
            total += int(t)
        elif p is not None and c is not None:
            total += int(p) + int(c)
        elif call.get('http_status') == 200:
            missing += 1
    return {'api_calls': len(calls), 'input_tokens': inputs, 'output_tokens': outputs,
            'total_tokens': total, 'responses_missing_usage': missing,
            'api_retry_calls': sum(c['attempt'] > 1 for c in calls)}
