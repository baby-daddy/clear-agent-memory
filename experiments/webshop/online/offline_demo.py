"""Clearly labelled synthetic fixtures, never a source of research success claims."""
from __future__ import annotations

import ast
import json
from urllib.parse import unquote, urlsplit

from experience_recovery import MemoryStore
from llm_client import Budget, BudgetExhausted
from react_webshop_api_run import webshopEnv

INSTRUCTION = 'I want a cotton shirt, red, size small, and price lower than 30 dollars.'
TASK = {'constraints': [
    {'id': 'product', 'kind': 'product', 'value': 'shirt', 'source_quote': 'cotton shirt'},
    {'id': 'material', 'kind': 'attribute', 'value': 'cotton', 'source_quote': 'cotton'},
    {'id': 'color', 'kind': 'option', 'value': 'red', 'source_quote': 'red', 'group': 'color'},
    {'id': 'size', 'kind': 'option', 'value': 'small', 'source_quote': 'size small', 'group': 'size'},
    {'id': 'price', 'kind': 'price', 'value': '30', 'source_quote': 'price lower than 30 dollars', 'operator': '<'},
]}


class FakeResponse:
    status_code = 200

    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        return None


class DemoTransport:
    def __init__(self):
        self.calls = []

    def get(self, url, timeout=60):
        self.calls.append(url)
        parts = [unquote(x) for x in urlsplit(url).path.strip('/').split('/')]
        header = '<h1>WebShop</h1><h4>Instruction:</h4><p>' + INSTRUCTION + '</p>'
        back = '<button>Back to Search</button><button>&lt; Prev</button>'
        if parts[0] == 'search_results':
            body = '<button>Back to Search</button><a class="product-link">DEMO01</a><p>Cotton shirt</p><p>$20.00</p>'
        elif parts[0] == 'item_page':
            body = back + '<p>Cotton shirt</p><p>Price: $20.00</p><div>color</div>'
            body += '<input id="red" name="color"><label for="red">red</label><input id="blue" name="color"><label for="blue">blue</label>'
            body += '<div>size</div><input id="small" name="size"><label for="small">small</label><input id="large" name="size"><label for="large">large</label>'
            body += '<button>Description</button><button>Features</button><button>Buy Now</button>'
        elif parts[0] == 'item_sub_page':
            body = back + '<p>Soft cotton fabric. Comfortable for daily use.</p>'
        elif parts[0] == 'done':
            options = ast.literal_eval(parts[-1])
            score = 1.0 if options == {'color': 'red', 'size': 'small'} else 0.0
            body = '<p>Your score (min 0.0, max 1.0)</p><p>' + str(score) + '</p>'
        else:
            body = '<button>Search</button>'
        return FakeResponse(header + body)


def demo_repair(wrong=False):
    return {'memory_id': 'synthetic_success_1',
            'alignment': [{'difference': 'missing_precondition', 'success_step': 0,
                           'source_constraint': 'color',
                           'current_constraint': 'color', 'explanation': 'Success selected the desired variant before purchase.'},
                          {'difference': 'missing_precondition', 'success_step': 1,
                           'source_constraint': 'size',
                           'current_constraint': 'size', 'explanation': 'Success selected size before purchase.'}],
            'applicability': {'page': 'item', 'asin': 'DEMO01'},
            'actions': [{'action': 'click[blue]' if wrong else 'click[red]', 'when': {'page': 'item', 'asin': 'DEMO01'}},
                        {'action': 'click[small]', 'when': {'page': 'item', 'asin': 'DEMO01'}}],
            'expected_effects': [{'kind': 'constraint', 'constraint': 'color', 'status': 'satisfied'},
                                 {'kind': 'constraint', 'constraint': 'size', 'status': 'satisfied'}],
            'preserve': ['product', 'material', 'price'], 'evidence_basis': ['Cotton shirt', '[red]', '[small]']}


class ScriptedClient:
    model = 'offline-scripted-fixture'

    def __init__(self, actions=None, repair=None):
        self.budget = Budget()
        # Real option stagnation still exercises recovery after thought loops are blocked.
        self.actions = iter(actions or ['search[cotton shirt]', 'click[DEMO01]',
                                      'click[blue]', 'click[blue]', 'click[blue]', 'click[blue]',
                                      'click[red]', 'click[small]', 'click[Buy Now]'])
        self.repair = repair or demo_repair()
        self.on_event = lambda event: None
        self.prompts = []

    def complete(self, prompt, purpose='action', output_tokens=1800):
        if not self.budget.can_call(prompt, output_tokens):
            raise BudgetExhausted('Synthetic budget exhausted')
        self.prompts.append((purpose, prompt))
        self.budget.calls += 1
        if purpose == 'task_spec':
            text = json.dumps(TASK)
        elif purpose.startswith('recovery_'):
            repair = dict(self.repair)
            if '"successful_segments": []' in prompt:
                repair['memory_id'] = ''
                repair['alignment'] = []
            text = json.dumps(repair)
        else:
            text = next(self.actions, 'think[No further scripted action]')
        estimate = (len(prompt) + len(text)) // 4
        self.budget.charged_tokens += estimate
        self.on_event({'event': 'model_call', 'purpose': purpose, 'attempt': 1, 'usage': {},
                       'charged_tokens': estimate, 'raw_model': text, 'synthetic': True, 'error': ''})
        return text


def demo_memory():
    row = {'id': 'synthetic_success_1', 'source_session': 'fixed_999999', 'source_sha256': 'synthetic-fixture',
           'split': 'train', 'reward': 1.0, 'terminal_verified': True, 'synthetic': True,
           'instruction': INSTRUCTION, 'subgoal': 'verify_candidate', 'start_page': 'item',
           'mechanisms': ['missing_precondition', 'stagnation', 'semantic_cycle'],
           'resolved_kinds': ['option'], 'before': {'color': 'unknown', 'size': 'unknown'},
           'resolved_constraints': ['color', 'size'], 'constraints': TASK['constraints'],
           'after': {'color': 'satisfied', 'size': 'satisfied'},
           'segment': [{'action': 'click[red]', 'observation': 'color [[red]]', 'facts': {'color': 'satisfied'}},
                       {'action': 'click[small]', 'observation': 'size [[small]]', 'facts': {'size': 'satisfied'}}]}
    return MemoryStore([row], 'synthetic-demo', allow_synthetic=True)


def demo_components():
    return {'env': webshopEnv(transport=DemoTransport()), 'client': ScriptedClient(),
            'task_spec': TASK, 'memory': demo_memory(), 'synthetic': True}
