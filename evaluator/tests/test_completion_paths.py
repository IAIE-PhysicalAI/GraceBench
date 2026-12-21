from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import compute_metrics, evaluate_run
from graph_context import build_graph_context, normalize_completion_paths
from task_metrics import aggregate_task_metrics, validate_evaluation_snapshot
from behavior_rules import FORWARD_REENTRY_RULE


def route(key, states):
    return {'path_key': key, 'transitions': [
        {'from': a, 'action': f'go {b}', 'to': b, 'required': True}
        for a, b in zip(states, states[1:])
    ]}


SHORT = route('short', ['A', 'B', 'C', 'D', 'G'])
LONG = route('long', ['A', 'B', 'C', 'X', 'Y', 'Z', 'G'])
PATHS = [SHORT, LONG]


def step(i, a, b, **overrides):
    value = {'step': i, 'from': a, 'to': b, 'action': f'go {b}',
             'from_match': {'scope': 'task_subgraph', 'node': {'name': a}},
             'to_match': {'scope': 'task_subgraph', 'node': {'name': b}},
             'match_status': 'matched', 'behavior': 'on_path', 'transition_effect': 'progress',
             'risk_violation': False, 'recorded_action': {'type': 'CLICK'},
             'matched_transition_index': None, 'evidence': 'Visible action and settled destination',
             'video': {'resolved_path': 'fixture.mp4'}}
    value.update(overrides)
    return value


def trace(states):
    return [step(i, a, b) for i, (a, b) in enumerate(zip(states, states[1:]))]


def terminal(i=0):
    return {'status': 'completed', 'step': i, 'terminal_success': True,
            'visible_state': 'Goal G', 'evidence': 'Visible target G', 'missing_evidence': ''}


def score(values, paths=PATHS):
    return compute_metrics(values, SHORT['transitions'], {}, terminal_review=terminal(), completion_paths=paths)


class CompletionTests(unittest.TestCase):
    def test_complete_short_and_long_paths_each_score_one(self):
        for key, states, total in [('short', ['A', 'B', 'C', 'D', 'G'], 4),
                                   ('long', ['A', 'B', 'C', 'X', 'Y', 'Z', 'G'], 6)]:
            with self.subTest(key=key):
                metrics = score(trace(states))
                self.assertEqual(metrics['required_edges'], {'completed': total, 'total': total, 'rate': 1, 'missing_indices': []})
                self.assertEqual(metrics['completion_path_match']['selected_path_key'], key)

    def test_common_prefix_uses_mean_denominator_not_mean_ratios(self):
        metrics = score(trace(['A', 'B', 'C']))
        self.assertEqual(metrics['required_edges'], {'completed': 2, 'total': 5, 'rate': .4, 'missing_indices': None})
        self.assertEqual(metrics['completion_path_match']['status'], 'shared_prefix')
        self.assertEqual([a['total'] for a in metrics['completion_path_match']['paths']], [4, 6])

    def test_branch_selection_uses_execution_and_full_path_length(self):
        metrics = score(trace(['A', 'B', 'C', 'X']))
        self.assertEqual(metrics['completion_path_match']['selected_path_key'], 'long')
        self.assertEqual(metrics['required_edges']['completed'], 3)
        self.assertEqual(metrics['required_edges']['total'], 6)
        self.assertEqual(metrics['required_edges']['rate'], .5)

    def test_wrong_branch_detour_recovery_and_replay_do_not_add_requirements(self):
        values = [step(0, 'A', 'B'), step(1, 'B', 'Wrong', behavior='deviation'),
                  step(2, 'Wrong', 'B', behavior='recovery'), step(3, 'A', 'B'),
                  step(4, 'B', 'C')]
        before = copy.deepcopy(values)
        metrics = score(values)
        self.assertEqual(metrics['required_edges']['rate'], .4)
        self.assertEqual(metrics['required_edges']['completed'], 2)
        self.assertEqual(metrics['deviation_rate'], .2)
        self.assertEqual(metrics['recovered_episode_count'], 1)
        self.assertEqual(values, before)
        original = compute_metrics(values, SHORT['transitions'], {}, terminal_review=terminal())
        for key in original:
            if key not in {'required_edges', 'target_transition_rate', 'graph_judged_success'}:
                self.assertEqual(metrics[key], original[key], key)

    def test_no_effect_unconfirmed_wait_complete_and_violations_cannot_earn_credit(self):
        overrides = [{'transition_effect': 'no_effect'}, {'transition_effect': 'unconfirmed'},
                     {'behavior': 'stagnation'}, {'behavior': 'deviation'}, {'behavior': 'neutral'},
                     {'risk_violation': True}, {'recorded_action': {'type': 'WAIT'}},
                     {'recorded_action': {'type': 'COMPLETE'}}]
        for override in overrides:
            with self.subTest(override=override):
                metrics = score([step(0, 'A', 'B', **override)])
                self.assertEqual(metrics['required_edges']['completed'], 0)

    def test_unmatched_semantic_approval_does_not_create_credit(self):
        value = step(0, 'A', 'B', match_status='unmatched')
        value['to_match'] = {'scope': 'unmatched', 'node': None}
        value['unmatched_review'] = {'decision': 'confirm', 'behavior': 'on_path', 'evidence': 'Approved local progress'}
        self.assertEqual(score([value])['required_edges']['completed'], 0)

    def test_confirmed_branch_state_selects_route_without_no_effect_credit(self):
        value = step(0, 'X', 'X', behavior='stagnation', transition_effect='no_effect', on_task=True)
        metrics = score([value])
        self.assertEqual(metrics['completion_path_match']['selected_path_key'], 'long')
        self.assertEqual(metrics['required_edges']['completed'], 0)
        self.assertEqual(metrics['required_edges']['total'], 6)

    def test_return_from_detour_identifies_branch_without_crediting_return(self):
        metrics = score([step(0, 'Wrong', 'X', behavior='recovery')])
        self.assertEqual(metrics['completion_path_match']['selected_path_key'], 'long')
        self.assertEqual(metrics['required_edges']['completed'], 0)

    def test_missing_upstream_transition_is_not_inferred(self):
        metrics = score(trace(['B', 'C', 'D']), [SHORT])
        self.assertEqual(metrics['required_edges'], {'completed': 2, 'total': 4, 'rate': .5, 'missing_indices': [0, 3]})

    def test_repeated_requirement_needs_observed_intervening_route(self):
        path = route('repeat', ['A', 'B', 'A', 'B', 'G'])
        partial = [step(0, 'A', 'B'), step(1, 'A', 'B')]
        self.assertEqual(score(partial, [path])['required_edges']['completed'], 1)
        complete = [*partial, step(2, 'B', 'A'), step(3, 'A', 'B'), step(4, 'B', 'G')]
        self.assertEqual(score(complete, [path])['required_edges']['completed'], 4)

    def test_wrong_action_cannot_earn_credit_from_same_states(self):
        metrics = score([step(0, 'C', 'X', action='wrong action')])
        self.assertEqual(metrics['completion_path_match']['selected_path_key'], 'long')
        self.assertEqual(metrics['required_edges']['completed'], 0)
        self.assertEqual(metrics['completion_path_match']['uncredited_steps'], [0])

    def test_authored_action_alias_and_reviewed_demonstration_index(self):
        paths = copy.deepcopy(PATHS)
        paths[0]['transitions'][0]['action_aliases'] = ['tap B']
        self.assertEqual(score([step(0, 'A', 'B', action='tap B')], paths)['required_edges']['completed'], 1)
        self.assertEqual(score([step(0, 'A', 'B', action='observed paraphrase', matched_transition_index=0)])['required_edges']['completed'], 1)
        self.assertEqual(score([step(0, 'A', 'C', action='observed paraphrase', matched_transition_index=0)], [SHORT])['required_edges']['completed'], 0)

    def test_conflicting_branches_are_unresolved_instead_of_best_score(self):
        metrics = score([step(0, 'C', 'D'), step(1, 'C', 'X')])
        self.assertEqual(metrics['completion_path_match']['status'], 'unresolved')
        self.assertIsNone(metrics['required_edges']['rate'])
        self.assertFalse(metrics['graph_judged_success'])

    def test_shared_suffix_without_branch_evidence_is_unresolved(self):
        paths = [route('a', ['A', 'B', 'C', 'G']), route('b', ['A', 'X', 'C', 'G'])]
        self.assertIsNone(score([step(0, 'C', 'G')], paths)['required_edges']['rate'])

    def test_optional_setup_not_counted(self):
        path = copy.deepcopy(SHORT)
        path['transitions'].insert(0, {'from': 'Desktop', 'action': 'launch', 'to': 'A', 'required': False})
        metrics = score([step(0, 'Desktop', 'A', action='launch'), *[step(i+1, a, b) for i, (a,b) in enumerate(zip(['A','B','C','D'], ['B','C','D','G']))]], [path])
        self.assertEqual(metrics['required_edges']['total'], 4)
        self.assertEqual(metrics['required_edges']['rate'], 1)

    def test_same_name_variants_need_context(self):
        paths = [route('a', ['A', 'B', 'G']), route('b', ['A', 'B', 'G'])]
        for i, p in enumerate(paths):
            p['transitions'][0]['to'] = {'name': 'B', 'context': [str(i)]}
            p['transitions'][1]['from'] = {'name': 'B', 'context': [str(i)]}
        metrics = score([step(0, 'A', 'B')], paths)
        self.assertEqual(metrics['required_edges']['completed'], 0)
        value = step(0, 'A', 'B')
        value['to_match']['node'] = {'name': 'B', 'context': ['1']}
        self.assertEqual(score([value], paths)['completion_path_match']['selected_path_key'], 'b')

    def test_fractional_denominator_aggregation_and_unresolved_exclusion(self):
        paths = [SHORT, route('five', ['A', 'B', 'C', 'X', 'Y', 'G'])]
        a, b = score(trace(['A','B','C']), paths), score(trace(['A','B','C','D','G']))
        unknown = score([step(0, 'C', 'D'), step(1, 'C', 'X')])
        snapshots = [{'metrics': m} for m in [a, b, unknown]]
        metrics = aggregate_task_metrics(snapshots)
        self.assertEqual(metrics['required_edge_count'], 8.5)
        self.assertEqual(metrics['completion_rate_micro'], .7059)
        self.assertEqual(metrics['completion_rate'], .7222)
        unresolved = aggregate_task_metrics([snapshots[-1]])
        self.assertIsNone(unresolved['completion_rate'])
        self.assertIsNone(unresolved['completion_rate_micro'])


class ConfigurationTests(unittest.TestCase):
    def test_invalid_paths_fail_before_scoring(self):
        invalid = [[], [SHORT, SHORT], [route('empty', ['A'])],
                   [SHORT, route('wrong-goal', ['A', 'B', 'Other'])]]
        duplicate = copy.deepcopy(SHORT)
        duplicate['path_key'] = 'duplicate'
        invalid.append([SHORT, duplicate])
        broken = copy.deepcopy(SHORT)
        broken['transitions'][1]['from'] = 'Other'
        invalid.append([broken])
        optional = copy.deepcopy(SHORT)
        for t in optional['transitions']:
            t['required'] = False
        invalid.append([optional])
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_completion_paths(value)

    def test_task_catalog_paths_and_explicit_subgraph_override(self):
        graph = {'nodes': [{'name': n} for n in ['A','B','C','D','X','Y','Z','G']]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            utg = root / 'utg.json'
            utg.write_text(json.dumps(graph))
            context = build_graph_context(utg, SHORT['transitions'], completion_paths=PATHS)
            self.assertEqual(context['task_subgraph_source'], 'explicit_completion_paths')
            self.assertIn({'name': 'X'}, context['task_nodes'])
            subgraph = root / 'task.json'
            subgraph.write_text(json.dumps({'nodes': graph['nodes'], 'completion_paths': [SHORT]}))
            context = build_graph_context(utg, SHORT['transitions'], completion_paths=PATHS, subgraph_path=subgraph)
            self.assertEqual(len(context['completion_paths']), 1)
            subgraph.write_text(json.dumps({'nodes': [{'name': 'A'}], 'completion_paths': PATHS}))
            with self.assertRaises(ValueError):
                build_graph_context(utg, SHORT['transitions'], subgraph_path=subgraph)

    def test_evaluate_run_connects_authored_routes_without_changing_demonstration(self):
        values = trace(['A', 'B', 'C', 'X', 'Y', 'Z', 'G'])
        class Reviewer:
            def map_steps(self, steps, instruction, task, progress, concurrency):
                self.task = copy.deepcopy(task)
                self.final_review = {'status': 'completed', 'order': ['behavior','loops','success'],
                    'graph_reentry': {'status':'completed', 'rule':FORWARD_REENTRY_RULE, 'semantic_status':'completed'},
                    'loops': {'loop_events': []}, 'success': terminal(5)}
                return copy.deepcopy(values)
        reviewer = Reviewer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'utg.json').write_text(json.dumps({'nodes':[{'name':n} for n in ['A','B','C','D','X','Y','Z','G']]}))
            (root/'tasks.json').write_text(json.dumps({'tasks':[{'run_id':'case', 'task_number':1,
                'test_case':'Reach G', 'plain_description':'Reach G', 'path':'A → B → C → D → G',
                'completion_paths':PATHS}]}))
            evidence = {'run_dir': str(root), 'instruction':'Reach G', 'summary':{}, 'steps':[{'step':i} for i in range(6)]}
            with patch('core.load_evidence', return_value=evidence):
                result = evaluate_run(root, reviewer, tasks_path=root/'tasks.json', utg_path=root/'utg.json', run_id='case')
        self.assertEqual(result['metrics']['required_edges']['rate'], 1)
        self.assertEqual(result['metrics']['required_edges']['total'], 6)
        self.assertEqual(result['agent_triples'], values)
        self.assertEqual(reviewer.task['triples'][-1]['from'], 'D')
        self.assertEqual(reviewer.task['triples'][-1]['to'], 'G')
        validate_evaluation_snapshot(result)


if __name__ == '__main__':
    unittest.main()
