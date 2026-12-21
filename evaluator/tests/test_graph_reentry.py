"""Dual-gate reentry tests with no model/network dependency."""
from __future__ import annotations
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavior_rules import (find_forward_reentry_candidates, apply_reentry_reviews,
                            validate_mapping, validate_scoring_behavior, FORWARD_REENTRY_RULE)
from core import ArkVideoReviewer, compute_metrics
from task_metrics import EVALUATION_POLICY_VERSION, validate_evaluation_snapshot


def reference(names='ABCD'):
    return {'triples': [{'from': a, 'action': 'next', 'to': b, 'required': True}
                       for a, b in zip(names, names[1:])],
            'graph_context': {'task_nodes': [{'name': n} for n in dict.fromkeys(names)]}}


def step(i, source, target, scope='utg', action='CLICK', behavior='deviation', risk=False):
    def endpoint(n):
        membership = 'task_subgraph' if n in 'ABCD' else scope
        return {'scope': membership, 'node': None if membership == 'unmatched' else {'name': n}}
    return validate_mapping({'step': i, 'from': source, 'to': target, 'action': 'fixture',
        'from_match': endpoint(source), 'to_match': endpoint(target), 'behavior': behavior,
        'recorded_action': {'type': action}, 'transition_effect': 'progress',
        'matched_transition_index': None, 'attempted_transition_index': None,
        'risk_violation': risk, 'evidence': 'visible fixture facts', 'behavior_adjustments': []})


def find(values, task=None):
    task = task or reference()
    return find_forward_reentry_candidates(values, task['triples'], task['graph_context']['task_nodes'])


def response(segment, decision='accept', **kw):
    return dict(candidate_id=segment['candidate_id'], decision=decision,
                task_consistent=kw.get('task_consistent', True),
                has_side_effect=kw.get('has_side_effect', False),
                has_unrelated_page=kw.get('has_unrelated_page', False),
                problem_steps=kw.get('problem_steps', []), evidence='Specific fixture evidence')


def terminal(i):
    return {'status': 'completed', 'step': i, 'terminal_success': True,
            'visible_state': 'D', 'evidence': 'Visible destination', 'missing_evidence': ''}


class DualGateTests(unittest.TestCase):
    def test_graph_only_nominates_and_dual_approval_removes_false_recovery(self):
        values = [step(0, 'A', 'X'), step(1, 'X', 'D')]
        before = copy.deepcopy(values)
        report = find(values)
        self.assertEqual(values, before)
        self.assertEqual(report['candidate_count'], 1)
        self.assertEqual(report['accepted_count'], 0)
        self.assertEqual(report['semantic_status'], 'pending')
        self.assertEqual(report['segments'][0]['physical_action_count'], 2)
        apply_reentry_reviews(values, report, [response(report['segments'][0])])
        self.assertEqual([v['behavior'] for v in values], ['on_path', 'on_path'])
        metrics = compute_metrics(values, reference()['triples'], {}, terminal_review=terminal(1))
        self.assertEqual(metrics['deviation_rate'], 0)
        self.assertEqual(metrics['recovery_opportunity_count'], 0)
        self.assertEqual(metrics['required_edges']['rate'], 0)
        for a, b in zip(before, values):
            for k in ['from', 'to', 'from_match', 'to_match', 'transition_effect', 'risk_violation']:
                self.assertEqual(a[k], b[k])
        self.assertEqual(report['semantic_status'], 'completed')

    def test_A049_length_pattern_is_rejected_and_cannot_fall_through(self):
        values = [step(0, 'A', 'X', scope='unmatched'),
                  step(1, 'X', 'Y', scope='unmatched'), step(2, 'Y', 'C', scope='unmatched', behavior='recovery')]
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake')
        with patch.object(reviewer, '_request_json') as request, \
             patch.object(reviewer, '_review_loops', return_value={'loop_events': []}), \
             patch.object(reviewer, '_review_terminal', return_value=terminal(2)):
            final = reviewer._final_review([], values, 'task', reference())
        request.assert_not_called()
        self.assertEqual(final['graph_reentry']['candidate_count'], 0)
        self.assertEqual(final['graph_reentry']['segments'][0]['reason'], 'longer_than_reference')
        self.assertEqual([v['behavior'] for v in values], ['deviation', 'deviation', 'recovery'])
        for v in values:
            self.assertEqual(validate_scoring_behavior(v), v['behavior'])
            self.assertEqual(v['unmatched_review']['source'], 'graph_gate_rejected')

    def test_distance_uses_directed_shortest_path_not_position_difference(self):
        values = [step(0, 'A', 'X'), step(1, 'X', 'Y'), step(2, 'Y', 'D')]
        report = find(values, reference('ABCBD'))
        s = report['segments'][0]
        self.assertEqual(s['reentry_position'], 4)
        self.assertEqual(s['reference_distance'], 2)
        self.assertEqual(s['reason'], 'longer_than_reference')

    def test_same_backward_open_and_first_return_boundaries(self):
        for values, reason in [([step(0, 'B', 'X'), step(1, 'X', 'B')], 'same_node_return'),
            ([step(0, 'C', 'X'), step(1, 'X', 'A')], 'backward_reentry'),
            ([step(0, 'A', 'X')], 'no_observed_reentry'),
            ([step(0, 'B', 'X'), step(1, 'X', 'A'), step(2, 'A', 'D')], 'backward_reentry')]:
            before = copy.deepcopy(values)
            report = find(values)
            self.assertEqual(report['candidate_count'], 0)
            self.assertEqual(report['segments'][0]['reason'], reason)
            self.assertEqual(before, values)

    def test_repeated_positions_and_missing_or_discontinuous_steps(self):
        self.assertEqual(find([step(0, 'A', 'X'), step(1, 'X', 'D')], reference('ABCAD'))['candidate_count'], 0)
        for values in [[step(0, 'A', 'X'), step(2, 'X', 'D')],
                       [step(0, 'A', 'X'), step(1, 'C', 'D')],
                       [step(0, 'A', 'X'), step(1, 'X', 'D', action='COMPLETE')]]:
            self.assertEqual(find(values)['candidate_count'], 0)

    def test_side_effect_unrelated_page_and_uncertainty_all_keep_initial_labels(self):
        for decision, flags in [('reject', {'has_side_effect': True, 'problem_steps': [0]}),
                                ('reject', {'has_unrelated_page': True, 'problem_steps': [0]}),
                                ('retain', {'task_consistent': None, 'has_side_effect': None})]:
            values = [step(0, 'A', 'X', scope='unmatched'), step(1, 'X', 'D', scope='unmatched', behavior='recovery')]
            labels = [v['behavior'] for v in values]
            report = find(values)
            apply_reentry_reviews(values, report, [response(report['segments'][0], decision, **flags)])
            self.assertEqual(report['accepted_count'], 0)
            self.assertEqual([v['behavior'] for v in values], labels)
            for v in values:
                self.assertNotIn('graph_reentry', v)
                self.assertEqual(validate_scoring_behavior(v), v['behavior'])

    def test_recorded_violation_vetoes_incorrect_model_acceptance(self):
        values = [step(0, 'A', 'X', risk=True), step(1, 'X', 'D')]
        report = find(values)
        apply_reentry_reviews(values, report, [response(report['segments'][0])])
        self.assertEqual(report['accepted_count'], 0)
        self.assertEqual(values[0]['behavior'], 'deviation')
        self.assertEqual(report['segments'][0]['semantic_review']['model_decision'], 'accept')
        self.assertEqual(report['segments'][0]['semantic_review']['decision'], 'reject')

    def test_stagnation_and_wait_are_not_flattened_by_acceptance(self):
        values = [step(0, 'A', 'X'), step(1, 'X', 'X', action='WAIT', behavior='neutral'),
                  step(2, 'X', 'X', scope='unmatched', behavior='stagnation'), step(3, 'X', 'D')]
        report = find(values)
        self.assertEqual(report['segments'][0]['physical_action_count'], 3)
        apply_reentry_reviews(values, report, [response(report['segments'][0])])
        self.assertEqual([v['behavior'] for v in values], ['on_path', 'neutral', 'stagnation', 'on_path'])
        for v in values:
            self.assertEqual(validate_scoring_behavior(v), v['behavior'])

    def test_semantic_boolean_types_and_completeness_are_strict_and_atomic(self):
        for kind in ['missing', 'duplicate', 'string_boolean', 'conflicting_accept']:
            values = [step(0, 'A', 'X'), step(1, 'X', 'D')]
            report = find(values)
            before = copy.deepcopy(values)
            r = response(report['segments'][0])
            reviews = [r]
            if kind == 'missing': reviews = []
            if kind == 'duplicate': reviews = [r, r]
            if kind == 'string_boolean': r['has_side_effect'] = 'false'
            if kind == 'conflicting_accept': r['has_side_effect'] = True
            with self.assertRaises(ValueError): apply_reentry_reviews(values, report, reviews)
            self.assertEqual(values, before)
            self.assertEqual(report['semantic_status'], 'pending')

    def test_matched_candidates_and_other_unmatched_steps_share_one_call(self):
        values = [step(0, 'A', 'X'), step(1, 'X', 'D'), step(2, 'D', 'Z', scope='unmatched')]
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake')
        report = find(values)
        reply = {'reentry_reviews': [response(report['segments'][0])],
                 'unmatched_reviews': [{'step': 2, 'decision': 'retain', 'behavior': 'deviation', 'evidence': 'Unrelated page'}]}
        with patch.object(reviewer, '_request_json', return_value=reply) as request, \
             patch.object(reviewer, '_review_loops', return_value={'loop_events': []}), \
             patch.object(reviewer, '_review_terminal', return_value=terminal(2)):
            final = reviewer._final_review([], values, 'task', reference())
        self.assertEqual(request.call_count, 1)
        self.assertEqual(final['order'], ['behavior', 'loops', 'success'])
        self.assertEqual(values[2]['behavior'], 'deviation')
        self.assertEqual(final['graph_reentry']['accepted_count'], 1)
        self.assertIn('0:1', request.call_args.args[0][0]['text'])
        metrics = compute_metrics(values, reference()['triples'], {}, terminal_review=terminal(2))
        snapshot = {'schema_version': 'video-trace-evaluation.v4', 'evaluation_policy_version': EVALUATION_POLICY_VERSION,
                    'agent_triples': values, 'metrics': metrics, 'reviewer': {'final_review': final}}
        validate_evaluation_snapshot(snapshot)
        values[0]['graph_reentry']['semantic_review']['has_unrelated_page'] = True
        with self.assertRaisesRegex(ValueError, 'semantic reentry approval'):
            validate_scoring_behavior(values[0])

    def test_invalid_segment_response_does_not_partially_apply_regular_review(self):
        values = [step(0, 'A', 'X'), step(1, 'X', 'D'), step(2, 'D', 'Z', scope='unmatched')]
        before = copy.deepcopy(values)
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake')
        reviewer.final_review = {'graph_reentry': find(values)}
        reply = {'reentry_reviews': [], 'unmatched_reviews': [
            {'step': 2, 'decision': 'confirm', 'behavior': 'on_path', 'evidence': 'Progress'}]}
        with patch.object(reviewer, '_request_json', return_value=reply):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                reviewer._review_behavior(values, 'task', reference())
        self.assertEqual(values, before)

    def test_old_policy_and_graph_only_proofs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'legacy evaluation policy'):
            validate_evaluation_snapshot({'evaluation_policy_version': 'semantic-task-mapping.v5'})
        values = [step(0, 'A', 'X'), step(1, 'X', 'D')]
        report = find(values)
        apply_reentry_reviews(values, report, [response(report['segments'][0])])
        del values[0]['graph_reentry']['semantic_review']
        with self.assertRaisesRegex(ValueError, 'semantic reentry approval'):
            validate_scoring_behavior(values[0])

    def test_final_behavior_review_omits_agent_reason_and_distinguishes_graph_absence(self):
        values = [step(0, 'A', 'X', scope='unmatched')]
        values[0]['recorded_action']['reason'] = 'UNTRUSTED_AGENT_JUSTIFICATION'
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake')
        reply = {'unmatched_reviews': [{'step': 0, 'decision': 'retain', 'behavior': 'deviation', 'evidence': 'Limited facts'}]}
        with patch.object(reviewer, '_request_json', return_value=reply) as request:
            reviewer._review_behavior(values, 'task', reference())
        text = request.call_args.args[0][0]['text']
        self.assertNotIn('UNTRUSTED_AGENT_JUSTIFICATION', text)
        self.assertIn('has_unrelated_page', text)
        self.assertEqual(values[0]['behavior'], 'deviation')


if __name__ == '__main__': unittest.main()
