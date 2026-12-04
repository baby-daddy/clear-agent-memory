"""WebShop HTTP environment, derived from the three supplied ReAct files.

Only observed HTML and client navigation state are exposed to the agent.
"""
from __future__ import annotations

import copy
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent


def load_env(path=None):
    path = Path(path or os.environ.get('API_ENV', ROOT.parents[2] / '.env'))
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.removeprefix('export ').split('=', 1)
                os.environ.setdefault(key.strip(), value.strip().strip('\"\''))


class InvalidAction(ValueError):
    pass


class _TextParser(HTMLParser):
    """Collect visible text with ancestry; retain radio/label relationships."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.parts = []
        self.inputs = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'input':
            self.inputs[attrs.get('id', '')] = attrs
        if tag not in {'input', 'br', 'hr', 'img', 'meta', 'link', 'wbr', 'source', 'area', 'embed'}:
            self.stack.append((tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        value = ' '.join(data.split())
        if value and not any(t in {'script', 'style', 'head', 'title'} for t, _ in self.stack):
            self.parts.append((value, list(self.stack)))


def parse_page(html, state, instruction=''):
    parser = _TextParser()
    parser.feed(html)
    observation, content, asins, labels, option_types = [], [], [], [], {}
    products = {}
    pending_product = ''
    previous = ''
    init_text = []
    score = None
    total_results = None
    want_score = False
    in_instruction = False
    for value, ancestry in parser.parts:
        tags = [t for t, _ in ancestry]
        attrs = next((a for t, a in reversed(ancestry) if t == 'label'), {})
        is_product = any('product-link' in a.get('class', '').split() for _, a in ancestry)
        if want_score:
            try:
                score = float(value)
            except ValueError:
                pass
            want_score = False
        if 'Your score (min 0.0, max 1.0)' in value:
            want_score = True
            match = re.search(r'\):\s*([\d.]+)', value)
            if match:
                score = float(match.group(1))
        if 'button' in tags:
            in_instruction = False
            disabled = any('disabled' in a or a.get('aria-disabled', '').lower() == 'true'
                           for t, a in ancestry if t == 'button')
            if not disabled:
                labels.append(value)
            observation.append(f'{value} (disabled)' if disabled else f'[{value}]')
        elif 'label' in tags:
            in_instruction = False
            radio = parser.inputs.get(attrs.get('for', ''), {})
            group = radio.get('name') or previous.rstrip(':')
            option_types[value] = group
            labels.append(value)
            selected = state.get('options', {}).get(group) == value
            observation.append(f'[[{value}]]' if selected else f'[{value}]')
        elif is_product:
            in_instruction = False
            asins.append(value)
            pending_product = value
            labels.append(value)
            observation.append(f'[{value}]')
        else:
            if state['page_type'] == 'search':
                pagination = re.fullmatch(r'Page\s+\d+\s*\(Total results:\s*([\d,]+)\)', value)
                if pagination:
                    total_results = int(pagination[1].replace(',', ''))
            if value.lower().startswith('instruction:'):
                in_instruction = True
            if pending_product and pending_product not in products:
                products[pending_product] = value
                pending_product = ''
            observation.append(value)
            # Option inventories and repeated task instructions are not product evidence.
            if not in_instruction and value != instruction and value.lower() not in {'webshop', 'instruction:'}:
                content.append(value)
            init_text.append(value)
            previous = value
    if state['page_type'] == 'init':
        joined = '\n'.join(init_text)
        instruction = re.split(r'Instruction:\s*', joined, flags=re.I)[-1].strip()
    info = {
        'asins': asins, 'products': products, 'option_types': option_types,
        'clickables': list(dict.fromkeys(labels)),
        'content_text': '\n'.join(content), 'instruction': instruction,
    }
    if state['page_type'] == 'search':
        info['total_results'] = total_results
        # Infer the page size from the first observed page, never from a short last page.
        info['search_page_size'] = len(asins) if state.get('page_num', 1) == 1 else state.get('search_page_size')
    if score is not None:
        if not 0 <= score <= 1:
            raise ValueError('WebShop score outside [0, 1]')
        info['reward'] = score
    return '\n'.join(observation), info


class webshopEnv:
    def __init__(self, url=None, transport=None):
        self.url = (url or os.environ.get('WEBSHOP_URL', 'http://127.0.0.1:3000')).rstrip('/')
        self.http = transport or requests.Session()
        self.sessions = {}

    def allowed_actions(self, session):
        state = self.sessions[session]
        page = state['page_type']
        if page == 'end':
            return []
        if page == 'init':
            return ['search[query]', 'think[reason]']
        supported = {'Back to Search', '< Prev'}
        if page == 'search':
            supported = {'Back to Search'} | set(state.get('asins', []))
            number = state.get('page_num', 1)
            if number > 1:
                supported.add('< Prev')
            total, size = state.get('total_results'), state.get('search_page_size')
            if state.get('asins') and (total is None or not size or number * size < total):
                supported.add('Next >')
        elif page == 'item':
            supported |= {'Description', 'Features', 'Reviews', 'Attributes', 'Buy Now'}
            supported |= set(state.get('option_types', {}))
        return [f'click[{x}]' for x in state.get('clickables', []) if x in supported] + ['think[reason]']

    def _url(self, state):
        def q(value):
            return quote(str(value), safe='')
        session, page = q(state['session']), state['page_type']
        query, number = q(state.get('query_string', '')), state.get('page_num', 1)
        asin, options = q(state.get('asin', '')), q(state.get('options', {}))
        if page == 'init':
            return f'{self.url}/{session}'
        if page == 'search':
            return f'{self.url}/search_results/{session}/{query}/{number}'
        if page == 'item':
            return f'{self.url}/item_page/{session}/{asin}/{query}/{number}/{options}'
        if page == 'item_sub':
            return f'{self.url}/item_sub_page/{session}/{asin}/{query}/{number}/{q(state["subpage"])}/{options}'
        return f'{self.url}/done/{session}/{asin}/{options}'

    def step(self, session, action):
        old = self.sessions.get(session, {})
        state = copy.deepcopy(old)
        if action == 'reset':
            state = {'session': session, 'page_type': 'init'}
        elif not re.fullmatch(r'(think|search|click)\[[^\[\]\n]+\]', action):
            raise InvalidAction(f'Malformed action: {action}')
        elif action.startswith('think['):
            if not old or old['page_type'] == 'end':
                raise InvalidAction('Cannot think before reset or after completion')
            return 'OK.', 0.0, False
        elif action.startswith('search['):
            if old.get('page_type') != 'init':
                raise InvalidAction('Search requires the initial page')
            state = {'session': session, 'page_type': 'search', 'query_string': action[7:-1], 'page_num': 1}
        else:
            if action not in self.allowed_actions(session):
                raise InvalidAction(f'Action is not available on this page: {action}')
            button = action[6:-1]
            if button == 'Buy Now':
                state['page_type'] = 'end'
            elif button == 'Back to Search':
                state = {'session': session, 'page_type': 'init'}
            elif old['page_type'] == 'search' and button in {'Next >', '< Prev'}:
                state['page_num'] += 1 if button == 'Next >' else -1
            elif button == '< Prev':
                state['page_type'] = 'item' if old['page_type'] == 'item_sub' else 'search'
                if state['page_type'] == 'search':
                    state.pop('asin', None)
                    state['options'] = {}
                state.pop('subpage', None)
            elif button in {'Description', 'Features', 'Reviews', 'Attributes'}:
                state.update(page_type='item_sub', subpage=button)
            elif old['page_type'] == 'search':
                state.update(page_type='item', asin=button, options={})
            else:
                group = old['option_types'][button]
                state.setdefault('options', {})[group] = button
        response = self.http.get(self._url(state), timeout=60)
        response.raise_for_status()
        observation, info = parse_page(response.text, state, old.get('instruction', ''))
        if state['page_type'] == 'item_sub' and state.get('asin') == old.get('asin'):
            info['option_types'] = old.get('option_types', {})
        if state['page_type'] == 'end' and 'reward' not in info:
            raise RuntimeError('Terminal page did not contain a WebShop score')
        state.update(info)
        # Commit only after a valid response; failed HTTP must not invent state transitions.
        self.sessions[session] = state
        return observation, info.get('reward', 0.0), state['page_type'] == 'end'


def normalize_action(text):
    match = re.search(r'(?:^|\n)\s*(?:Action:\s*)?((?:think|search|click)\[[^\[\]\n]+\])\s*(?:$|\n)', text or '', re.I)
    return match.group(1) if match else (text or '').strip().split('\n')[0]


# Keep the original example available through the legacy environment entry point.
from react_prompt import prompt1 as prompt1


if __name__ == '__main__':
    from react_webshop_eval_runner import main
    main()
