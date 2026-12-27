"""Offline tests of stage1/score_rubric.py with a mock OpenAI-compatible server: parsing, the recorded configuration, retry
passes and resume."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCORER = Path(__file__).resolve().parents[1] / 'score_rubric.py'
FROZEN = Path(__file__).resolve().parents[1] / 'freeze' / 'scorer_config_Qwen_Qwen3-32B_dev_think_c1.json'
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location('score_rubric_under_test', SCORER)
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)

FAKE_OPENAI = '''
import json, os, re
from types import SimpleNamespace as NS
class OpenAI:
    def __init__(self, **kwargs):
        self.chat = NS(completions=self)
    def create(self, **kwargs):
        ids = re.findall(r'--- resp_id: ([a-f0-9]+) ---', kwargs['messages'][0]['content'])
        with open(os.environ['MOCK_CALLS'], 'a') as f:
            f.write(json.dumps({'ids': ids, 'kwargs': sorted(kwargs), **{k: v for k, v in kwargs.items() if k != 'messages'}}) + '\\n')
        if os.environ.get('MOCK_FAIL'): chosen = []
        elif os.environ.get('MOCK_DROP_LAST'): chosen = ids[:-1] if len(ids) > 1 else ids
        else: chosen = ids
        body = json.dumps({'scored': [{'resp_id': r, 'elements': [{'id': 'E1', 'present': True, 'quote': 'text'}]} for r in chosen]})
        mode = os.environ.get('MOCK_MODE', '')
        if mode == 'think': body = '<think>draft {"scored": []}</think>\\n\\n' + body
        if mode == 'unterminated': body = '<think>still weighing E1. ' + body
        return NS(choices=[NS(message=NS(content=body), finish_reason='stop')],
                  usage=NS(prompt_tokens=10, completion_tokens=10, completion_tokens_details=NS(reasoning_tokens=7)), model=kwargs['model'])
'''
ROW = ['chunk', 'item_id', 'resp_id', 'elements_present', 'quotes', 'raw', 'M_i', 'U', 'first_step_actionable', 'ordering_sensible',
       'out_of_rubric', 'pass', 'scorer', 'backend', 'mode', 'response_model', 'usage', 'config_tag']
USAGE = ['input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens', 'reasoning_tokens']
RUBRIC = {'elements': [{'id': 'E1', 'category': 'essential', 'function': 'f1'}, {'id': 'E2', 'category': 'optional', 'function': 'f2'},
                       {'id': 'E3', 'category': 'error', 'function': 'f3'}, {'id': 'E4', 'category': 'optional', 'function': 'f4'}]}

def chunk(text):
    return {'responses': [{'resp_id': 'r1', 'text': text}], 'elements': RUBRIC['elements'], 'rubric': RUBRIC}

def model_json(elements):
    return json.dumps({'scored': [{'resp_id': 'r1', 'elements': elements, 'first_step_actionable': True, 'ordering_sensible': True, 'out_of_rubric': []}]})

class ParseTests(unittest.TestCase):
    def test_strip_leading_think(self):
        body = model_json([{'id': 'E1', 'present': True, 'quote': 'x'}])
        txt = '\n <think>draft {"scored": []} and more</think>\n' + body
        self.assertEqual(sr.strip_think(txt).strip(), body)
        out, err = sr.parse_scored(sr.strip_think(txt), chunk('x'))
        self.assertIsNone(err)
        self.assertEqual(out['r1']['elements_present'], ['E1'])
        with self.assertRaises(Exception):   # the draft braces break parsing if the block is not stripped
            sr.parse_scored(txt, chunk('x'))
        self.assertEqual(sr.strip_think(body), body)

    def test_unterminated_or_stray_think_raises(self):
        body = model_json([{'id': 'E1', 'present': True, 'quote': 'x'}])
        for txt in ('<think>no end ' + body, '<think>a</think><think>b</think>' + body, 'thinking without opening tag</think>' + body,
                    '<think>a</think>\n<think>still weighing ' + body, 'Okay. <think>weighing ' + body):
            with self.subTest(txt=txt[:30]), self.assertRaises(ValueError):
                sr.strip_think(txt)

    def test_score_fields(self):
        elements = [{'id': 'E1', 'present': True, 'quote': 'a'}, {'id': 'E3', 'present': True, 'quote': 'b'}, {'id': 'E9', 'present': True}]
        out, err = sr.parse_scored(model_json(elements), chunk('text'))
        r = out['r1']
        self.assertIsNone(err)
        self.assertEqual(list(r), ROW[3:11])
        self.assertEqual((r['elements_present'], r['raw'], r['M_i'], r['U']), (['E1', 'E3'], 0, 4, 0.0))

class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copyfile(SCORER, self.root / 'score_rubric.py')
        (self.root / 'openai.py').write_text(FAKE_OPENAI)
        (self.root / 'freeze').mkdir()
        shutil.copyfile(FROZEN, self.root / 'freeze' / FROZEN.name)
        (self.root / 'rubrics').mkdir()
        (self.root / 'rubrics/I.json').write_text(json.dumps({'elements': [{'id': 'E1', 'category': 'essential', 'function': 'text'}]}))
        (self.root / 'items.csv').write_text('item_id,request\nI,request\n')
        rows = [{'generator': 'test', 'item_id': 'I', 'cell': 'msg_none', 'draw': i, 'response': 'some text'} for i in range(12)]
        (self.root / 'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.env = {**os.environ, 'MOCK_CALLS': str(self.root / 'calls.jsonl')}
        self.cmd = [sys.executable, str(self.root / 'score_rubric.py'), '--responses', str(self.root / 'responses.jsonl'),
                    '--rubrics', str(self.root / 'rubrics'), '--items', str(self.root / 'items.csv'), '--out', str(self.root / 'scores.jsonl'),
                    '--workers', '1', '--i_have_approval']

    def run_scorer(self, *extra, **env):
        return subprocess.run(self.cmd + list(extra), cwd=self.root, env={**self.env, **env}, capture_output=True, text=True)

    def rows(self, name):
        p = self.root / name
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    def scored(self, name='scores.jsonl'):
        return [r for r in self.rows(name) if 'resp_id' in r]

    def configs(self):
        return sorted(p.name for p in (self.root / 'freeze').iterdir())

    def test_defaults_are_the_frozen_study_config(self):
        before = (self.root / 'freeze' / FROZEN.name).read_bytes()
        r = self.run_scorer(MOCK_MODE='think')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.root / 'freeze' / FROZEN.name).read_bytes(), before)
        self.assertEqual(self.configs(), [FROZEN.name])
        rows = self.scored()
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertEqual(list(row), ROW)
            self.assertEqual(list(row['usage']), USAGE)
            self.assertEqual((row['pass'], row['scorer'], row['backend'], row['mode'], row['config_tag']),
                             ('first', 'Qwen/Qwen3-32B', 'openai_compat', 'stream', 'dev_think_c1'))
        for call in self.rows('calls.jsonl'):
            self.assertEqual(len(call['ids']), 1)
            self.assertEqual((call['temperature'], call['top_p'], call['max_tokens'], call['extra_body']),
                             (0.6, 0.95, 16000, {'chat_template_kwargs': {'enable_thinking': True}}))

    def test_other_settings_under_a_tag_are_refused(self):
        for extra, key in ((['--temperature', '0.7'], 'temperature'), (['--max_tokens', '400'], 'max_tokens'),
                           (['--request_timeout', '60'], 'request_timeout'), (['--no-enable_thinking'], 'enable_thinking')):
            with self.subTest(key):
                r = self.run_scorer(*extra)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('different configuration', r.stderr)
                self.assertIn(key, r.stderr)
        self.assertEqual(self.rows('calls.jsonl'), [])

    def test_bad_tag_is_refused(self):
        for tag in ('../x', ''):
            with self.subTest(tag=tag):
                r = self.run_scorer('--config_tag', tag)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('REFUSING', r.stderr)
        self.assertEqual(self.configs(), [FROZEN.name])
        self.assertEqual(self.rows('calls.jsonl'), [])

    def test_new_tag_writes_config_and_refuses_rows_of_another_tag(self):
        r = self.run_scorer('--model', 'org/mock', '--config_tag', 't1', MOCK_MODE='think')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        cfg = json.loads((self.root / 'freeze/scorer_config_org_mock_t1.json').read_text())
        self.assertEqual(set(cfg), set(json.loads(FROZEN.read_text())))
        full = (self.root / 'scores.jsonl').read_text()
        ncalls = len(self.rows('calls.jsonl'))
        r = self.run_scorer('--model', 'org/mock', '--config_tag', 't2')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("'t1'", r.stderr)
        self.assertEqual((self.root / 'scores.jsonl').read_text(), full)
        self.assertEqual(len(self.rows('calls.jsonl')), ncalls)

    def test_unterminated_think_is_error_row(self):
        r = self.run_scorer(MOCK_MODE='unterminated')
        self.assertNotEqual(r.returncode, 0)
        rows = self.rows('scores.jsonl')
        self.assertFalse(self.scored())
        self.assertTrue(rows and all('unterminated <think>' in row['error'] and row['config_tag'] == 'dev_think_c1' for row in rows))
        self.assertIn('unscored after 3 passes: 12', r.stdout)

    def test_missing_responses_are_retried_in_smaller_chunks_and_resumed(self):
        tag = ('--model', 'org/mock', '--config_tag', 'c4', '--chunk', '4')
        r = self.run_scorer(*tag, MOCK_DROP_LAST='1')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len({row['resp_id'] for row in self.scored()}), 12)
        self.assertEqual(sorted({len(c['ids']) for c in self.rows('calls.jsonl')}), [1, 2, 4])
        (self.root / 'calls.jsonl').write_text('')
        before = (self.root / 'scores.jsonl').read_bytes()
        self.assertEqual(self.run_scorer(*tag, MOCK_DROP_LAST='1').returncode, 0)   # complete: nothing to do
        self.assertEqual(self.rows('calls.jsonl'), [])
        self.assertEqual((self.root / 'scores.jsonl').read_bytes(), before)

    def test_start_pass_and_unrecovered_responses(self):
        tag = ('--model', 'org/mock', '--config_tag', 'c4', '--chunk', '4')
        r = self.run_scorer(*tag, '--start_pass', '1')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(all(len(c['ids']) <= 2 for c in self.rows('calls.jsonl')))
        for name in ('scores.jsonl', 'calls.jsonl'):
            (self.root / name).write_text('')
        r = self.run_scorer(*tag, MOCK_FAIL='1')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('unscored after 3 passes: 12', r.stdout)

if __name__ == '__main__':
    unittest.main()
