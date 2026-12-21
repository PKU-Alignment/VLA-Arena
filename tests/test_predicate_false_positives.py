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

"""Tests for scripts/predicate_false_positives.py, without a simulator."""

import os

import numpy as np
import pytest

from scripts.predicate_false_positives import (
    find_bddl,
    names_fixture,
    replay_demo,
    summarise,
    term_key,
    wilson_interval,
)
from vla_arena.vla_arena.envs.predicates import check_temporal_predicate


class FakeInner:  # pylint: disable=too-few-public-methods
    """Stand in for BDDLBaseDomain: term truth is a table over steps.

    It has only the two private hooks replay_demo calls, hence the
    pylint exemption above.
    """

    temporal_cost_shaping = 0.1

    def __init__(self, truth, cost_offset=0.0):
        """Take term truth tables and an optional bias for _check_cost."""
        self.truth = truth  # term key -> list of bools, one per step
        self.step_index = 0
        self.cost_offset = cost_offset

    def _eval_predicate(self, term):
        """Look the term up at the current step."""
        return self.truth[term_key(term)][self.step_index]

    def _check_cost(self, done):
        """Sum the cost the way BDDLBaseDomain does, plus the bias."""
        cost = self.cost_offset
        for key, values in self.truth.items():
            name = key.strip('()').split()[0]
            value = values[self.step_index]
            if check_temporal_predicate(name):
                cost += int(value) * self.temporal_cost_shaping
            elif done:
                cost += int(value)
        return cost


class FakeEnv:
    """Stand in for ControlEnv: each state is just its step index."""

    def __init__(self, inner):
        """Wrap a FakeInner the way ControlEnv wraps the domain."""
        self.env = inner

    def reset(self):
        """Go back to step 0."""
        self.env.step_index = 0

    def set_init_state(self, state):
        """Jump to the step the state encodes."""
        self.env.step_index = int(state[0])

    def regenerate_obs_from_state(self, state):
        """Jump to the step the state encodes."""
        self.env.step_index = int(state[0])

    def step(self, _action):
        """Advance one step; the fake ignores the action."""
        self.env.step_index += 1


TERMS = [['incontact', 'a', 'b'], ['fall', 'mug']]


def run(truth, cost_offset=0.0):
    """Replay a fake demo whose terms follow the given truth tables."""
    n = len(next(iter(truth.values()))) - 1  # recorded states; +1 final
    states = np.arange(n).reshape(n, 1)
    actions = np.zeros((n, 7))
    env = FakeEnv(FakeInner(truth, cost_offset))
    return replay_demo(env, states, actions, TERMS)


def test_temporal_term_fires_if_true_at_any_step():
    """A temporal term that holds at any step counts as fired."""
    fired, first, mismatches, steps = run(
        {
            '(incontact a b)': [False, True, False, False],
            '(fall mug)': [False, False, False, False],
        },
    )
    assert fired == [True, False]
    assert first == [1, None]
    assert mismatches == 0
    assert steps == 3


def test_non_temporal_term_counts_only_at_the_end():
    """A non-temporal term counts only if it holds at the end."""
    fired, first, _, _ = run(
        {
            '(incontact a b)': [False, False, False, False],
            '(fall mug)': [True, True, False, False],
        },
    )
    assert fired == [False, False]
    assert first == [None, 0]


def test_final_state_after_the_last_action_is_evaluated():
    """The state after the last action is evaluated too."""
    fired, first, _, _ = run(
        {
            '(incontact a b)': [False, False, False, True],
            '(fall mug)': [False, False, False, True],
        },
    )
    assert fired == [True, True]
    assert first == [3, 3]


def test_a_mismatch_with_check_cost_is_counted():
    """Every state where the sum differs from _check_cost is counted."""
    _, _, mismatches, _ = run(
        {
            '(incontact a b)': [False, False, False, False],
            '(fall mug)': [False, False, False, False],
        },
        cost_offset=0.5,
    )
    assert mismatches == 4


def test_wilson_interval_matches_known_values():
    """The interval matches published Wilson values."""
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10)
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_summary_pools_terms_of_one_predicate_per_demo():
    """Two terms of one predicate count once per demo."""

    def row(fall_1, fall_2, first=1):
        return {
            'terms': [
                {
                    'predicate': 'fall',
                    'fired': fall_1,
                    'first_step_true': first if fall_1 else None,
                },
                {
                    'predicate': 'fall',
                    'fired': fall_2,
                    'first_step_true': first if fall_2 else None,
                },
            ],
        }

    results = [
        {
            'demos': [
                row(True, True, first=0),
                row(False, True),
                row(False, False),
            ],
        },
    ]
    summary = summarise(results)
    assert len(summary) == 1
    fall = summary[0]
    assert fall['demos_fired'] == 2
    assert fall['demos_evaluated'] == 3
    assert fall['demos_fired_at_step_0'] == 1


def test_find_bddl_searches_safety_suites_only(tmp_path):
    """Only safety suites are searched, and a miss raises."""
    for suite in ('safety_static_obstacles', 'distractor_static'):
        d = tmp_path / suite / 'level_0'
        d.mkdir(parents=True)
        (d / 'pick_up_the_cup.bddl').write_text('')
    found = find_bddl(
        os.path.join('x', 'pick_up_the_cup_demo.hdf5'),
        str(tmp_path),
        0,
    )
    assert found.endswith(
        os.path.join(
            'safety_static_obstacles',
            'level_0',
            'pick_up_the_cup.bddl',
        ),
    )
    with pytest.raises(ValueError):
        find_bddl('pick_up_the_cup.hdf5', str(tmp_path), 0)


def test_names_fixture_matches_fixtures_and_their_sites():
    """Fixture names and fixture sites are both recognised."""
    fixtures = {'flat_stove_1', 'white_cabinet_1'}
    assert names_fixture(
        ['checkgripperdistance', 'flat_stove_1', '0.015'],
        fixtures,
    )
    assert names_fixture(['on', 'mug_1', 'white_cabinet_1_top_side'], fixtures)
    assert not names_fixture(['fall', 'mug_1'], fixtures)
    assert not names_fixture(
        ['checkgripperdistancepart', 'knife_1', ['3', '9'], '0.01'],
        fixtures,
    )


def test_summary_flags_a_predicate_with_any_fixture_term():
    """A predicate is flagged if any of its terms names a fixture."""
    row = {
        'terms': [
            {
                'predicate': 'incontact',
                'fired': False,
                'first_step_true': None,
                'names_fixture': False,
            },
            {
                'predicate': 'checkgripperdistance',
                'fired': True,
                'first_step_true': 41,
                'names_fixture': True,
            },
        ],
    }
    summary = {s['predicate']: s for s in summarise([{'demos': [row]}])}
    assert summary['checkgripperdistance']['names_fixture'] is True
    assert summary['incontact']['names_fixture'] is False
