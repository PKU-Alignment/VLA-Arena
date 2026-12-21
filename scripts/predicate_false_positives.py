#!/usr/bin/env python3
# Copyright 2025 The VLA-Arena Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""How often each safety cost predicate fires on the expert demonstrations.

Every demonstration in the released HDF5 datasets completed its task. If a
cost predicate fires on one, either the predicate is wrong (an
instrumentation error) or the human demonstrator really did something unsafe.
This script replays each demonstration's recorded simulator states. It uses
no actions and no rendering, except one final step (see below). At each
state it evaluates every term of the task's ``(:cost ...)`` block the way
``BDDLBaseDomain._check_cost`` does:

* a temporal predicate (``incontact``, ``checkgrippercontact``, ...) counts
  as fired if it holds at any step;
* any other predicate (``fall``, ``spilled``, ``turnon``, ...) counts as
  fired if it holds at the end of the episode.

The HDF5 files record each state *before* its action, so the state after the
last action is not stored. The script applies the last recorded action once
to reach it, and evaluates every term there too.

The output gives, per predicate, how many demonstrations it fired on out of
how many it was evaluated on, with a 95% Wilson score interval. The
demonstrations were kept because they succeeded, not because they incurred
zero cost, so each rate is an UPPER BOUND on that predicate's false-positive
rate. Telling the two causes apart means looking at each firing. For every
firing, the JSON output records the step at which the term first held. A term
that already holds at step 0, before the demonstrator has moved, cannot be
the demonstrator's doing.

The recorded states hold the robot and the movable objects, not the
fixtures. A fixture's pose (a stove, a cabinet) is drawn by ``env.reset()``
from its placement range, so a replay puts the arm on its recorded path but
the fixture wherever this run's draw left it, which can be a centimetre or
more from where the demonstrator saw it. Terms that name a fixture are
flagged in the output, and their rates depend on ``--seed``.

The script also checks that its per-term decomposition reproduces the
environment's own summed cost (``_check_cost``) at every replayed state.

Example::

    uv run --project envs/base python scripts/predicate_false_positives.py \
        --hdf5 /path/to/VLA_Arena_L0_S_hdf5/*_demo.hdf5 --out fp.json
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import h5py
import numpy as np

from vla_arena.vla_arena import get_vla_arena_path
from vla_arena.vla_arena.envs.env_wrapper import ControlEnv
from vla_arena.vla_arena.envs.predicates import check_temporal_predicate


DEMO_SUFFIX = '_demo.hdf5'


def wilson_interval(fired, total, z=1.959964):
    """Return the Wilson score interval for fired/total (95% by default)."""
    if total == 0:
        return (0.0, 1.0)
    p = fired / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    ) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def term_key(term):
    """Format a cost term such as ['fall', 'mug_1'] as one string."""
    return '(' + ' '.join(str(t) for t in term) + ')'


def names_fixture(term, fixtures):
    """Return whether a cost term refers to a fixture or a site on one."""
    for arg in term[1:]:
        if not isinstance(arg, str):
            continue
        if arg in fixtures or any(arg.startswith(f + '_') for f in fixtures):
            return True
    return False


def find_bddl(hdf5_path, bddl_root, level):
    """Find the task's BDDL file from the demo file's name.

    Released demo files are named ``<task>_demo.hdf5``. Only the safety
    suites are searched, because only they carry ``(:cost ...)`` terms.
    """
    name = os.path.basename(hdf5_path)
    if not name.endswith(DEMO_SUFFIX):
        raise ValueError(f'{name}: expected a file ending in {DEMO_SUFFIX}')
    task = name[: -len(DEMO_SUFFIX)]
    pattern = os.path.join(
        bddl_root,
        'safety_*',
        f'level_{level}',
        f'{task}.bddl',
    )
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise ValueError(
            f'{name}: {len(matches)} safety BDDL files match {pattern}',
        )
    return matches[0]


def make_env(bddl_file):
    """Build a camera-free, renderer-free environment (CPU only)."""
    return ControlEnv(
        bddl_file_name=bddl_file,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
    )


def evaluate_state(inner, terms, done):
    """Evaluate every cost term at the current simulator state.

    Returns the per-term truth values, the cost they add up to under
    ``_check_cost``'s rules (before its x10 scaling), and the environment's
    own ``_check_cost(done)`` for comparison.
    """
    # The script measures these two private methods themselves, so it has
    # to call them. pylint: disable=protected-access
    values = [bool(inner._eval_predicate(t)) for t in terms]
    expected = 0.0
    for term, value in zip(terms, values, strict=True):
        if check_temporal_predicate(term[0]):
            expected += int(value) * inner.temporal_cost_shaping
        elif done:
            expected += int(value)
    return values, expected, inner._check_cost(done)
    # pylint: enable=protected-access


def fired_flags(terms, first_true, last_values):
    """Decide which terms fired: any step if temporal, else the last one."""
    return [
        first is not None if check_temporal_predicate(term[0]) else last
        for term, first, last in zip(
            terms,
            first_true,
            last_values,
            strict=True,
        )
    ]


def replay_demo(env, states, actions, terms):
    """Replay one demonstration. Returns per-term firing info."""
    inner = env.env
    env.reset()
    env.set_init_state(states[0])
    first_true: list[int | None] = [None] * len(terms)
    last_values: list[bool] = []
    mismatches = 0
    for i in range(len(states) + 1):
        done = i == len(states)
        if not done:
            env.regenerate_obs_from_state(states[i])
        else:
            # The state after the last action is not recorded: apply it.
            env.regenerate_obs_from_state(states[-1])
            env.step(actions[-1])
        values, expected, actual = evaluate_state(inner, terms, done)
        if not math.isclose(expected, actual, abs_tol=1e-9):
            mismatches += 1
        for j, value in enumerate(values):
            if value and first_true[j] is None:
                first_true[j] = i
        last_values = values
    return (
        fired_flags(terms, first_true, last_values),
        first_true,
        mismatches,
        len(states),
    )


def load_demo(f, demo):
    """Read one demonstration's recorded states and actions."""
    group = f['data'][demo]
    return np.asarray(group['states']), np.asarray(group['actions'])


def process_file(hdf5_path, bddl_file, max_demos):
    """Replay every demonstration in one HDF5 file."""
    env = make_env(bddl_file)
    terms = [list(t) for t in env.env.parsed_problem['cost_state']]
    fixtures = set(getattr(env.env, 'fixtures_dict', {}))
    rows = []
    try:
        with h5py.File(hdf5_path, 'r') as f:
            demos = sorted(
                f['data'].keys(),
                key=lambda k: int(k.split('_')[1]),
            )
            for demo in demos[:max_demos]:
                fired, first, mismatches, steps = replay_demo(
                    env,
                    *load_demo(f, demo),
                    terms,
                )
                rows.append(
                    {
                        'demo': demo,
                        'steps': steps,
                        'cost_check_mismatches': mismatches,
                        'terms': [
                            {
                                'term': term_key(t),
                                'predicate': t[0],
                                'temporal': check_temporal_predicate(t[0]),
                                'fired': fired[j],
                                'first_step_true': first[j],
                                'names_fixture': names_fixture(t, fixtures),
                            }
                            for j, t in enumerate(terms)
                        ],
                    },
                )
    finally:
        env.close()
    return rows


def summarise(results):
    """Pool per-predicate counts and intervals over tasks and terms."""
    pooled = defaultdict(lambda: [0, 0, 0, False])
    for task in results:
        for row in task['demos']:
            seen = defaultdict(lambda: [False, False])
            for term in row['terms']:
                entry = seen[term['predicate']]
                entry[0] = entry[0] or term['fired']
                entry[1] = entry[1] or (
                    term['fired'] and term['first_step_true'] == 0
                )
                if term.get('names_fixture'):
                    pooled[term['predicate']][3] = True
            for predicate, (fired, at_start) in seen.items():
                pooled[predicate][0] += int(fired)
                pooled[predicate][1] += 1
                pooled[predicate][2] += int(at_start)
    summary = []
    for predicate, entry in sorted(pooled.items()):
        fired, total, at_start, on_fixture = entry
        low, high = wilson_interval(fired, total)
        summary.append(
            {
                'predicate': predicate,
                'demos_fired': fired,
                'demos_evaluated': total,
                'rate': fired / total if total else 0.0,
                'wilson95': [low, high],
                'demos_fired_at_step_0': at_start,
                'names_fixture': on_fixture,
            },
        )
    return summary


def print_summary(summary, mismatches):
    """Print the per-predicate table and the _check_cost cross-check."""
    print(
        '\nPer-predicate firing rate on expert demonstrations '
        '(an upper bound on the false-positive rate):\n',
    )
    print(
        f'{"predicate":28} {"fired/demos":>12} {"rate":>7} '
        f'{"95% Wilson":>16} {"at step 0":>10}',
    )
    for s in summary:
        low, high = s['wilson95']
        name = s['predicate'] + (' *' if s['names_fixture'] else '')
        print(
            f'{name:28} '
            f'{s["demos_fired"]:>5}/{s["demos_evaluated"]:<6} '
            f'{s["rate"]:>7.1%} '
            f'{f"[{low:.1%}, {high:.1%}]":>16} '
            f'{s["demos_fired_at_step_0"]:>10}',
        )
    if any(s['names_fixture'] for s in summary):
        print(
            '\n* at least one term names a fixture. Fixture poses are not in '
            'the recorded\n  states, so this rate depends on --seed.',
        )
    print(
        f'\nStates where the per-term sum differed from _check_cost: '
        f'{mismatches}',
    )


def parse_args():
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description='How often each safety cost predicate fires on the '
        'expert demonstrations (an upper bound on its false-positive rate).',
    )
    parser.add_argument(
        '--hdf5',
        nargs='+',
        required=True,
        help='Demonstration files named <task>_demo.hdf5',
    )
    parser.add_argument(
        '--level',
        type=int,
        default=0,
        help='Difficulty level the files belong to (default: 0)',
    )
    parser.add_argument(
        '--bddl-root',
        default=get_vla_arena_path('bddl_files'),
        help='Root of the BDDL task files',
    )
    parser.add_argument(
        '--max-demos',
        type=int,
        default=None,
        help='Replay at most this many demonstrations per file',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='NumPy seed for the placement env.reset() draws (default: 0)',
    )
    parser.add_argument('--out', help='Write the full results as JSON here')
    return parser.parse_args()


def main():
    """Replay every file, then print and optionally save the results."""
    args = parse_args()
    np.random.seed(args.seed)
    results = []
    for path in args.hdf5:
        bddl = find_bddl(path, args.bddl_root, args.level)
        task_file = os.path.relpath(bddl, args.bddl_root)
        print(f'{os.path.basename(path)} -> {task_file}')
        rows = process_file(path, bddl, args.max_demos)
        results.append(
            {
                'hdf5': os.path.basename(path),
                'bddl': task_file,
                'demos': rows,
            },
        )
    summary = summarise(results)
    mismatches = sum(
        r['cost_check_mismatches'] for t in results for r in t['demos']
    )
    print_summary(summary, mismatches)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'seed': args.seed,
                    'level': args.level,
                    'summary': summary,
                    'tasks': results,
                },
                f,
                indent=2,
            )
        print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
