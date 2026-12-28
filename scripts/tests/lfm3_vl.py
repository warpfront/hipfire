#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare LFM3-VL on the two loops. Run with PYTHONPATH=scripts on gfx1151."""
import json
import sys
import tempfile
from pathlib import Path

from engine_loop_ab import Daemon, arm_env, chat_start, greedy, tool_call_checks


def run(daemon, model, image, other, out, loop, tool):
    with tempfile.TemporaryDirectory() as home:
        d = Daemon(daemon, dict(arm_env({}, loop), HIPFIRE_HOME=home), out / loop, 180)
        rows = {}

        def turn(name, question, path=image, abort=None, **kw):
            req = greedy(question, 256, image=path, thinking_enabled=False, repeat_penalty=1.0, **kw)
            row = d.generate(name, req, abort_at_token=abort)
            done = row['done']
            print(loop, name, done, row['sha'], flush=True)
            assert row['type'] == 'done' and done['loop'] == loop and not done.get('fallback')
            if abort:
                assert done['finish_reason'] == 'aborted' and row['abort_send_ms'] is not None
            else:
                assert done['finish_reason'] in ('stop', 'length', 'tool_calls')
                assert len(row['ids']) == done['tokens'] > 0
                rows[name] = row
            return row

        try:
            print(d.load(model, {'max_seq': 4096}), flush=True)
            question = 'Describe the picture in one short English sentence.'
            history = chat_start({'chat_system': True}, 'VL')
            first = turn('first', question, messages=history + [
                {'role': 'user', 'content': '\ufffc' + question}])
            history.extend([{'role': 'user', 'content': question},
                            {'role': 'assistant', 'content': first['text']},
                            {'role': 'user', 'content': '\ufffc' + question}])
            continued = turn('history', question, messages=history)
            if loop == 'engine':
                assert continued['done']['cached_tokens'] >= 256
            long = 'Describe the image. ' + 'Use clear, precise language. ' * 60
            turn('prefix', long)
            reused = turn('extension', long + ' Include the colors.')
            changed = turn('changed', long + ' Include the colors.', other)
            if loop == 'engine':
                assert reused['done']['cached_tokens'] >= 256
                assert changed['done']['cached_tokens'] < 256
            assert changed['ids'] != reused['ids'], 'images must distinguish the two answers'
            turn('cancel', long, abort=2)
            turn('retry', long)
            turn('tool', tool['prompt'], tools=tool['tools'])
            return rows
        finally:
            assert d.close() == 0


def signature(row):
    return row['ids'], row['text'], row['done']['finish_reason'], row.get('calls')


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run with assertions enabled.')
    daemon, model, image, other, directory = sys.argv[1:]
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    route = json.loads((Path(__file__).resolve().parents[2] / 'benchmarks/engine-loop-ab/lfm3.json').read_text())
    arms = {loop: run(daemon, model, image, other, out, loop, route['tool_call'])
            for loop in ('legacy', 'engine')}
    check = tool_call_checks({k: {'tool_call': [v['tool']]} for k, v in arms.items()}, route)
    assert check['ok'], check
    for name, row in arms['legacy'].items():
        assert signature(row) == signature(arms['engine'][name]), name
    assert signature(arms['engine']['prefix']) == signature(arms['engine']['retry'])
