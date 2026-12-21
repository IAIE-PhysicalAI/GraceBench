from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
from core import ArkVideoReviewer, _normalize_mapping, compute_metrics, evaluate_run
from graph_context import build_graph_context, connected_candidates, resolve_node, state_catalog
from behavior_rules import BEHAVIORS, validate_mapping, validate_scoring_behavior
from task_metrics import validate_evaluation_snapshot

GRAPH = {'app': 'demo', 'nodes': [
    {'id': 'feed', 'name': 'Feed', 'role': 'state', 'app': 'demo'},
    {'id': 'search', 'name': 'Search', 'role': 'state', 'app': 'demo'},
    {'id': 'settings', 'name': 'Settings', 'role': 'state', 'app': 'demo'},
    {'id': 'tap', 'name': 'Open settings', 'role': 'action', 'app': 'demo'},
], 'edges': [{'source': 'feed', 'target': 'search'}, {'source': 'search', 'target': 'tap'},
             {'source': 'tap', 'target': 'settings'}, {'source': 'feed', 'target': 'settings'}]}
TRANSITIONS = [{'from': 'Feed', 'action': 'Open search', 'to': 'Search', 'required': True}]
TASK_NODES = [{'name': 'Feed'}, {'name': 'Search'}]
CATALOG = state_catalog(GRAPH)
CONTEXT = {'task_nodes': TASK_NODES, 'state_catalog': CATALOG, 'connections': [
    {'from': CATALOG[0], 'action': 'Open settings', 'to': CATALOG[2]},
    {'from': CATALOG[1], 'action': 'Open settings', 'to': CATALOG[2]}]}
TASK = {'triples': TRANSITIONS, 'original_instruction': 'Find an item',
        'task_goal': 'Find an item', 'graph_context': CONTEXT}


def endpoint(name, scope='task_subgraph'):
    return {'scope': scope, 'node': {'name': name} if scope == 'task_subgraph' else
            {'name': name, 'app': 'demo'} if scope == 'utg' else None,
            'evidence': 'Visible page identity', 'search': [{'stage': 'task_subgraph', 'decision': 'matched'}]}


def mapping(step=0, source='Feed', target='Search', behavior='on_path', matched=0,
            source_scope='task_subgraph', target_scope='task_subgraph', effect='progress', action='CLICK'):
    return {'step': step, 'from': source, 'action': 'Open search', 'to': target,
            'from_match': endpoint(source, source_scope), 'to_match': endpoint(target, target_scope),
            'behavior': behavior, 'transition_effect': effect, 'matched_transition_index': matched,
            'attempted_transition_index': None, 'evidence': 'Visible persistent page identity',
            'confidence': .9, 'risk_violation': False, 'recorded_action': {'type': action},
            'video': {'resolved_path': 'fixture.mp4'}, 'behavior_adjustments': []}


def terminal(step=0, success=True):
    return {'status': 'completed', 'step': step, 'terminal_success': success,
            'visible_state': 'Search', 'evidence': 'Visible Search title',
            'missing_evidence': '' if success else 'Requested result missing'}


def reviewed(item, behavior):
    item = validate_mapping(item)
    item['behavior'] = behavior
    item['on_task'] = behavior in {'on_path', 'recovery'}
    item['unmatched_review'] = {'decision': 'confirm', 'behavior': behavior, 'evidence': 'Full trajectory evidence'}
    return item


class GraphContextTests(unittest.TestCase):
    def context(self, graph=GRAPH, subgraph=None, app=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'graph.json').write_text(json.dumps(graph))
            if subgraph is not None:
                (root / 'task.json').write_text(json.dumps(subgraph))
            return build_graph_context(root / 'graph.json', TRANSITIONS,
                subgraph_path=root / 'task.json' if subgraph is not None else None, app=app)

    def test_task_states_are_available_even_with_different_utg_language(self):
        graph = copy.deepcopy(GRAPH)
        graph['nodes'][0]['name'], graph['nodes'][1]['name'] = '首页', '搜索'
        context = self.context(graph)
        self.assertEqual(context['task_nodes'], TASK_NODES)
        self.assertEqual(context['task_subgraph_source'], 'demonstration_states')

    def test_model_context_and_connections_contain_no_ids(self):
        context = self.context()
        self.assertNotIn('"id"', json.dumps(context))
        self.assertIn({'from': CATALOG[1], 'action': 'Open settings', 'to': CATALOG[2]}, context['connections'])

    def test_nodes_do_not_require_ids_and_identical_semantic_nodes_merge(self):
        states = state_catalog({'nodes': [{'name': 'Home', 'role': 'state'}, {'name': 'Home', 'role': 'state'}]})
        self.assertEqual(states, [{'name': 'Home'}])

    def test_semantic_graph_connections_work_without_ids(self):
        graph = {'nodes': [{'name': 'Home'}, {'name': 'Search'}],
                 'edges': [{'from': {'name': 'Home'}, 'action': 'Tap search', 'to': 'Search'}]}
        context = self.context(graph)
        self.assertEqual(context['connections'], [{'from': {'name': 'Home'}, 'action': 'Tap search',
                                                  'to': {'name': 'Search'}}])

    def test_same_name_variants_require_semantic_context(self):
        nodes = [{'name': 'Home', 'context': ['Music']}, {'name': 'Home', 'context': ['Shopping']}]
        with self.assertRaisesRegex(ValueError, '2 candidates'):
            resolve_node({'name': 'Home'}, nodes)
        self.assertEqual(resolve_node(nodes[1], nodes), nodes[1])

    def test_invented_semantic_node_or_id_is_response_error(self):
        with self.assertRaisesRegex(ValueError, '0 candidates'):
            resolve_node({'name': 'Invented'}, CATALOG)
        with self.assertRaisesRegex(ValueError, 'not node IDs'):
            resolve_node({'name': 'Feed', 'id': 'feed'}, CATALOG)

    def test_nested_state_action_state_connections(self):
        graph = {'name': 'Feed', 'type': 'state', 'children': [
            {'name': 'Open settings', 'type': 'action', 'children': [
                {'name': 'Settings', 'type': 'state', 'children': []}]}]}
        context = self.context(graph)
        self.assertEqual(context['connections'][0]['from']['name'], 'Feed')
        self.assertEqual(context['connections'][0]['to']['name'], 'Settings')
        self.assertEqual(context['connections'][0]['action'], 'Open settings')

    def test_page_utg_connections_resolve_observation_aliases(self):
        graph = {'page_nodes': [{'id': 'home', 'name': 'Home'}, {'id': 'detail', 'name': 'Detail'}],
                 'state_to_page': {'observation': 'detail'},
                 'guarded_actions': [{'page_id': 'home', 'label': 'Open', 'next_observation_nodes': ['observation']}]}
        context = self.context(graph)
        self.assertEqual(context['connections'], [{'from': {'name': 'Home'}, 'action': 'Open', 'to': {'name': 'Detail'}}])

    def test_incoming_edges_are_available_for_return(self):
        nodes, edges = connected_candidates([CATALOG[2]], CONTEXT)
        self.assertIn(CATALOG[0], nodes)
        self.assertEqual(edges[0]['to'], CATALOG[2])

    def test_explicit_semantic_task_subgraph_and_legacy_input(self):
        self.assertEqual(self.context(subgraph={'nodes': [{'name': 'Feed'}]})['task_nodes'], [{'name': 'Feed'}])
        graph = copy.deepcopy(GRAPH)
        graph['nodes'][0]['members'] = ['legacy-feed']
        self.assertEqual(self.context(graph, {'state_ids': ['legacy-feed']})['task_nodes'], [CATALOG[0]])

    def test_multi_app_scope(self):
        graph = copy.deepcopy(GRAPH)
        del graph['app']
        graph['nodes'].append({'name': 'Other home', 'role': 'state', 'app': 'other'})
        with self.assertRaisesRegex(ValueError, 'Multi-app'):
            self.context(graph)
        self.assertNotIn('Other home', [n['name'] for n in self.context(graph, app='demo')['state_catalog']])


class ValidationTests(unittest.TestCase):
    def test_wrong_branch_becomes_deviation_and_clears_coverage(self):
        value = validate_mapping(mapping(target='Settings', target_scope='utg'))
        self.assertEqual(value['behavior'], 'deviation')
        self.assertIsNone(value['matched_transition_index'])
        self.assertEqual(value['behavior_adjustments'][0]['stage'], 'validation')
        self.assertNotIn('alignment', value)

    def test_useless_action_on_wrong_branch_stays_deviation(self):
        value = validate_mapping(mapping(source='Settings', target='Settings', source_scope='utg', target_scope='utg',
                                         behavior='stagnation', effect='no_effect'))
        self.assertEqual(value['behavior'], 'deviation')

    def test_return_is_recovery_without_inventing_coverage(self):
        value = validate_mapping(mapping(source='Settings', source_scope='utg', matched=None))
        self.assertEqual(value['behavior'], 'recovery')
        self.assertIsNone(value['matched_transition_index'])

    def test_unmatched_is_separate_from_behavior(self):
        value = validate_mapping(mapping(target='Update popup', target_scope='unmatched', behavior='deviation'))
        self.assertEqual(value['match_status'], 'unmatched')
        self.assertEqual(value['behavior'], 'deviation')
        self.assertEqual(value['to'], 'Update popup')
        self.assertIsNone(value['matched_transition_index'])

    def test_task_membership_corrects_spurious_branch_label(self):
        value = validate_mapping(mapping(behavior='deviation'))
        self.assertEqual(value['behavior'], 'on_path')
        self.assertEqual(value['matched_transition_index'], 0)

    def test_stagnation_preserves_observed_details_and_attempt(self):
        value = mapping(target='Search with value 30', behavior='stagnation', effect='no_effect')
        value['to_match'] = endpoint('Search')
        value['attempted_transition_index'] = 0
        value = validate_mapping(value)
        self.assertEqual(value['to'], 'Search with value 30')
        self.assertIsNone(value['matched_transition_index'])
        self.assertEqual(value['attempted_transition_index'], 0)

    def test_wait_and_complete_do_not_gain_branch_label(self):
        for action in ('WAIT', 'COMPLETE'):
            value = validate_mapping(mapping(target='Settings', target_scope='utg', behavior='neutral', matched=None, action=action))
            self.assertEqual(value['behavior'], 'neutral')

    def test_explicit_violation_inside_task_remains_deviation(self):
        value = mapping()
        value['risk_violation'] = True
        self.assertEqual(validate_mapping(value)['behavior'], 'deviation')

    def test_unknown_no_progress_is_not_recovery(self):
        value = reviewed(mapping(target='Overlay', target_scope='unmatched'), 'stagnation')
        result = compute_metrics([validate_mapping(mapping(behavior='deviation', target='Settings', target_scope='utg')), value],
                                 TRANSITIONS, {}, terminal_review=terminal(1))
        self.assertEqual(result['recovered_episode_count'], 0)
        self.assertEqual(result['unrecovered_episode_count'], 1)

    def test_response_requires_behavior_match_fields_and_evidence(self):
        raw = mapping()
        step = {'step': 0, 'parsed_action': {'type': 'CLICK'}, 'video': {}}
        for key in ('behavior', 'from_match', 'evidence'):
            broken = copy.deepcopy(raw)
            del broken[key]
            with self.assertRaises(ValueError):
                _normalize_mapping(broken, step, TRANSITIONS, TASK_NODES)


class OrderedLookupTests(unittest.TestCase):
    def setUp(self):
        self.reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake-model')

    def test_successful_task_match_never_searches_utg(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'step.mp4'
            video.write_bytes(b'mocked video')
            raw = mapping()
            response = {'steps': [raw], '_model': 'fake-model'}
            with patch.object(self.reviewer, '_request_json', return_value=response) as request:
                value = self.reviewer.map_step({'step': 0, 'parsed_action': {'type': 'CLICK'},
                                'video': {'resolved_path': str(video)}}, 'task', TASK)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(value['behavior'], 'on_path')
        prompt = request.call_args.args[0][0]['text']
        self.assertNotIn('"name": "Settings"', prompt)
        self.assertNotIn('from_utg_id', prompt)

    def test_neighbors_are_tried_before_full_utg(self):
        value = mapping(target='Settings', target_scope='unmatched')
        with patch.object(self.reviewer, '_select_semantic_node', return_value=(CATALOG[2],
                 {'stage': 'utg_neighbors', 'decision': 'matched', 'evidence': 'Visible settings title'})) as select:
            self.reviewer._resolve_utg_fallback(value, TASK, None)
        self.assertEqual(select.call_count, 1)
        self.assertEqual(value['to_match']['scope'], 'utg')
        self.assertEqual(value['to_match']['search'][-1]['stage'], 'utg_neighbors')

    def test_missing_connection_does_not_force_unmatched(self):
        value = mapping(target='Settings', target_scope='unmatched')
        results = [(None, {'stage': 'utg_neighbors', 'decision': 'no_match', 'evidence': 'Different page'}),
                   (CATALOG[2], {'stage': 'utg_full', 'decision': 'matched', 'evidence': 'Settings matches'})]
        with patch.object(self.reviewer, '_select_semantic_node', side_effect=results) as select:
            self.reviewer._resolve_utg_fallback(value, TASK, None)
        self.assertEqual([c.kwargs['stage'] for c in select.call_args_list], ['utg_neighbors', 'utg_full'])
        self.assertEqual(value['match_status'], 'matched')

    def test_full_catalog_confirms_unmatched_and_retains_anchor(self):
        value = mapping(source='Popup A', target='Popup B', source_scope='unmatched', target_scope='unmatched')
        prior = {'last_known_state': {'name': 'Feed'}}
        def miss(facts, candidates, stage, **kwargs):
            self.assertEqual(facts['previous_known_state'], {'name': 'Feed'})
            return None, {'stage': stage, 'decision': 'no_match', 'evidence': 'Not in candidates'}
        with patch.object(self.reviewer, '_select_semantic_node', side_effect=miss) as select:
            self.reviewer._resolve_utg_fallback(value, TASK, prior)
        self.assertEqual(select.call_count, 4)
        self.assertEqual(value['match_status'], 'unmatched')
        self.assertEqual(value['last_known_state'], prior['last_known_state'])

    def test_historical_anchor_is_semantically_located_if_names_differ(self):
        value = mapping(source='Unknown', target='Search', source_scope='unmatched')
        prior = {'last_known_state': {'name': '首页'}}
        responses = [(CATALOG[0], {'stage': 'utg_anchor', 'decision': 'matched', 'evidence': 'Same home'}),
                     (None, {'stage': 'utg_neighbors', 'decision': 'no_match', 'evidence': 'Unknown'}),
                     (None, {'stage': 'utg_full', 'decision': 'no_match', 'evidence': 'Unknown'})]
        with patch.object(self.reviewer, '_select_semantic_node', side_effect=responses) as select:
            self.reviewer._resolve_utg_fallback(value, TASK, prior)
        self.assertEqual(select.call_args_list[0].kwargs['stage'], 'utg_anchor')
        self.assertEqual(value['last_known_state'], {'name': 'Search'})

    def test_full_lookup_uncertainty_is_preserved(self):
        value = mapping(target='Illegible popup', target_scope='unmatched')
        def unsure(facts, candidates, stage, **kwargs):
            return None, {'stage': stage, 'decision': 'unconfirmed', 'evidence': 'Illegible title'}
        with patch.object(self.reviewer, '_select_semantic_node', side_effect=unsure):
            self.reviewer._resolve_utg_fallback(value, TASK, None)
        self.assertEqual(value['match_status'], 'unmatched')
        self.assertEqual(value['to_match']['resolution'], 'unconfirmed')

    def test_fallback_to_same_task_definition_keeps_task_membership(self):
        value = mapping(target='Search', target_scope='unmatched')
        with patch.object(self.reviewer, '_select_semantic_node', return_value=(CATALOG[1],
                 {'stage': 'utg_neighbors', 'decision': 'matched', 'evidence': 'Search page title'})):
            self.reviewer._resolve_utg_fallback(value, TASK, None)
        result = validate_mapping(value)
        self.assertEqual(result['to_match']['scope'], 'task_subgraph')
        self.assertEqual(result['behavior'], 'on_path')
        self.assertEqual(result['matched_transition_index'], 0)

    def test_duplicate_anchor_lookup_receives_previous_visible_facts(self):
        context = copy.deepcopy(CONTEXT)
        context['state_catalog'].append({'name': 'Feed', 'app': 'demo', 'context': ['Other entry']})
        task = {**TASK, 'graph_context': context}
        value = mapping(source='Popup', source_scope='unmatched')
        prior = {'last_known_state': {'name': 'Feed'},
                 'last_known_evidence': {'visible_state': 'Shopping feed with mall icon', 'evidence': 'Mall icon visible'}}
        responses = [(CATALOG[0], {'stage': 'utg_anchor', 'decision': 'matched', 'evidence': 'Mall entry'}),
                     (None, {'stage': 'utg_neighbors', 'decision': 'no_match', 'evidence': 'Unknown popup'}),
                     (None, {'stage': 'utg_full', 'decision': 'no_match', 'evidence': 'Unknown popup'})]
        with patch.object(self.reviewer, '_select_semantic_node', side_effect=responses) as select:
            self.reviewer._resolve_utg_fallback(value, task, prior)
        self.assertEqual(select.call_args_list[0].args[0]['video_facts'], prior['last_known_evidence'])

    def test_source_lookup_does_not_receive_destination_or_combined_transition_evidence(self):
        value = mapping(source='Cash campaign', source_scope='unmatched')
        value['from_match']['evidence'] = 'Before BACK, cash campaign is visible'
        value['evidence'] = 'BACK reaches Search after the action'
        def inspect(facts, candidates, stage, **kwargs):
            self.assertEqual(facts['visible_state'], 'Cash campaign')
            self.assertEqual(facts['visible_evidence'], 'Before BACK, cash campaign is visible')
            self.assertNotIn('to', facts)
            self.assertNotIn('from', facts)
            self.assertNotIn('evidence', facts)
            return None, {'stage': stage, 'decision': 'no_match', 'evidence': 'No cash campaign node'}
        with patch.object(self.reviewer, '_select_semantic_node', side_effect=inspect):
            self.reviewer._resolve_utg_fallback(value, TASK, {'last_known_state': {'name': 'Feed'}})
        self.assertEqual(value['from_match']['scope'], 'unmatched')


class FinalReviewTests(unittest.TestCase):
    def setUp(self):
        self.reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake-model')

    def test_semantic_review_updates_same_behavior_without_changing_matching(self):
        value = validate_mapping(mapping(target='Update popup', target_scope='unmatched', behavior='stagnation'))
        response = {'unmatched_reviews': [{'step': 0, 'decision': 'confirm', 'behavior': 'on_path', 'evidence': 'Popup closes toward requested page'}]}
        with patch.object(self.reviewer, '_request_json', return_value=response):
            self.reviewer._review_behavior([value], 'task', TASK)
        self.assertEqual(value['behavior'], 'on_path')
        self.assertEqual(value['match_status'], 'unmatched')
        self.assertEqual(value['to'], 'Update popup')
        self.assertIsNone(value['matched_transition_index'])
        self.assertEqual(value['behavior_adjustments'][-1]['stage'], 'final_review')
        self.assertEqual(validate_scoring_behavior(value), 'on_path')

    def test_known_steps_do_not_trigger_unmatched_call(self):
        with patch.object(self.reviewer, '_request_json') as request:
            self.assertEqual(self.reviewer._review_behavior([validate_mapping(mapping())], 'task', TASK), [])
        request.assert_not_called()

    def test_incomplete_duplicate_or_evidenceless_review_rejected(self):
        value = validate_mapping(mapping(target='Popup', target_scope='unmatched'))
        entry = {'step': 0, 'decision': 'confirm', 'behavior': 'on_path', 'evidence': 'Visible facts'}
        for reviews in ([], [entry, entry], [{**entry, 'evidence': ''}]):
            with patch.object(self.reviewer, '_request_json', return_value={'unmatched_reviews': reviews}):
                with self.assertRaises(ValueError):
                    self.reviewer._review_behavior([value], 'task', TASK)

    def test_final_review_retains_initial_and_still_checks_loops_and_success(self):
        value = validate_mapping(mapping(target='Popup', target_scope='unmatched', behavior='stagnation'))
        order = []
        def unmatched(*args):
            order.append('unmatched')
            review = {'decision': 'retain', 'behavior': 'stagnation', 'previous_behavior': 'stagnation',
                      'evidence': 'No evidence to revise the initial judgment'}
            value['unmatched_review'] = review
            return [review]
        def loops(*args):
            order.append('loops')
            return {'loop_events': []}
        def success(*args):
            order.append('success')
            return terminal()
        with patch.object(self.reviewer, '_review_behavior', side_effect=unmatched), \
             patch.object(self.reviewer, '_review_loops', side_effect=loops), \
             patch.object(self.reviewer, '_review_terminal', side_effect=success):
            result = self.reviewer._final_review([], [value], 'task', TASK)
        self.assertEqual(order, ['unmatched', 'loops', 'success'])
        self.assertEqual(result['retained_steps'], [0])
        self.assertNotIn('unresolved_steps', result)
        metrics = compute_metrics([value], TRANSITIONS, {}, terminal_review=result['success'])
        self.assertEqual(metrics['required_edges']['rate'], 0)
        self.assertEqual(metrics['retained_review_step_count'], 1)

    def test_final_failure_does_not_relabel_complete(self):
        value = validate_mapping(mapping(action='COMPLETE', behavior='neutral', matched=None))
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'final.mp4'
            video.write_bytes(b'mocked video')
            steps = [{'step': 0, 'video': {'resolved_path': str(video)}, 'parsed_action': {'type': 'COMPLETE'}}]
            with patch.object(self.reviewer, '_request_json', return_value=terminal(success=False)):
                result = self.reviewer._review_terminal(steps, [value], 'task', TASK)
        self.assertFalse(result['terminal_success'])
        self.assertEqual(value['behavior'], 'neutral')

    def test_review_receives_upstream_downstream_and_priority_rule(self):
        values = [validate_mapping(mapping(0)), validate_mapping(mapping(1, target='Popup', target_scope='unmatched')),
                  validate_mapping(mapping(2))]
        response = {'unmatched_reviews': [{'step': 1, 'decision': 'confirm', 'behavior': 'deviation', 'evidence': 'Unrelated activity'}]}
        with patch.object(self.reviewer, '_request_json', return_value=response) as request:
            self.reviewer._review_behavior(values, 'task', TASK)
        text = request.call_args.args[0][0]['text']
        self.assertIn('"step": 0', text)
        self.assertIn('"step": 2', text)
        self.assertIn('优先判deviation', text)
        self.assertEqual(values[0]['behavior'], 'on_path')


class ScoringTests(unittest.TestCase):
    def test_only_five_behaviors_and_unmatched_preserves_each_initial_label(self):
        self.assertEqual(BEHAVIORS, {'on_path', 'stagnation', 'deviation', 'recovery', 'neutral'})
        for behavior in BEHAVIORS:
            value = validate_mapping(mapping(target='Unrecorded page', target_scope='unmatched', behavior=behavior))
            self.assertEqual(value['behavior'], behavior)
            self.assertEqual(value['behavior_adjustments'], [])
            self.assertIsNone(value['matched_transition_index'])

    def test_previous_gaode_no_progress_steps_are_kept_and_can_be_reviewed(self):
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake-model')
        values = [validate_mapping(mapping(2, target='Pure map', target_scope='unmatched',
                                          behavior='stagnation', effect='no_effect')),
                  validate_mapping(mapping(3, source='Pure map', source_scope='unmatched',
                                          behavior='stagnation', effect='no_effect'))]
        self.assertEqual([v['behavior'] for v in values], ['stagnation', 'stagnation'])
        response = {'unmatched_reviews': [{'step': v['step'], 'decision': 'retain',
                    'behavior': 'stagnation', 'evidence': 'No evidence supports revising the observed no progress'} for v in values]}
        with patch.object(reviewer, '_request_json', return_value=response):
            reviewer._review_behavior(values, 'Open real-time transit', TASK)
        metrics = compute_metrics(values, TRANSITIONS, {}, terminal_review=terminal(3, success=False))
        self.assertEqual(metrics['retained_review_step_count'], 2)
        self.assertEqual(metrics['required_edges']['rate'], 0)
        self.assertEqual(metrics['deviation_rate'], 0)

    def test_retain_cannot_silently_change_initial_behavior(self):
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake-model')
        value = validate_mapping(mapping(target='Overlay', target_scope='unmatched', behavior='stagnation'))
        response = {'unmatched_reviews': [{'step': 0, 'decision': 'retain', 'behavior': 'deviation', 'evidence': 'Insufficient evidence'}]}
        with patch.object(reviewer, '_request_json', return_value=response):
            with self.assertRaisesRegex(ValueError, 'Retain decision'):
                reviewer._review_behavior([value], 'task', TASK)
        self.assertEqual(value['behavior'], 'stagnation')
        self.assertNotIn('unmatched_review', value)

    def test_uncertain_is_rejected_in_new_model_responses(self):
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake-model')
        value = validate_mapping(mapping(target='Overlay', target_scope='unmatched', behavior='stagnation'))
        response = {'unmatched_reviews': [{'step': 0, 'decision': 'confirm', 'behavior': 'uncertain', 'evidence': 'Insufficient evidence'}]}
        with patch.object(reviewer, '_request_json', return_value=response):
            with self.assertRaisesRegex(ValueError, 'valid behavior'):
                reviewer._review_behavior([value], 'task', TASK)
        raw = mapping(behavior='uncertain')
        with self.assertRaisesRegex(ValueError, 'invalid behavior'):
            _normalize_mapping(raw, {'step': 0, 'parsed_action': {'type': 'CLICK'}, 'video': {}}, TRANSITIONS, TASK_NODES)

    def test_legal_unmatched_is_not_deviation_or_reference_coverage(self):
        value = reviewed(mapping(target='Popup', target_scope='unmatched'), 'on_path')
        metrics = compute_metrics([value], TRANSITIONS, {}, terminal_review=terminal())
        self.assertEqual(metrics['deviation_rate'], 0)
        self.assertEqual(metrics['required_edges']['rate'], 0)
        self.assertEqual(metrics['unmatched_step_count'], 1)

    def test_scoring_uses_behavior_even_if_review_metadata_is_stale(self):
        value = reviewed(mapping(target='Popup', target_scope='unmatched'), 'on_path')
        value['unmatched_review']['behavior'] = 'deviation'
        with self.assertRaisesRegex(ValueError, 'completed final review'):
            compute_metrics([value], TRANSITIONS, {}, terminal_review=terminal())

    def test_deviation_stagnation_recovery_uses_final_behavior(self):
        values = [reviewed(mapping(0, target='Popup', target_scope='unmatched'), 'deviation'),
                  reviewed(mapping(1, source='Popup', target='Popup', source_scope='unmatched', target_scope='unmatched'), 'stagnation'),
                  reviewed(mapping(2, source='Popup', source_scope='unmatched'), 'recovery')]
        metrics = compute_metrics(values, TRANSITIONS, {}, terminal_review=terminal(2))
        self.assertEqual(metrics['deviation_rate'], .3333)
        self.assertEqual(metrics['recovery_episode_details'][0]['to_step'], 2)
        self.assertEqual(metrics['required_edges']['rate'], 0)
        self.assertEqual(metrics['avg_recovery_latency_steps'], 2)

    def test_required_coverage_is_deduplicated_and_optional_edges_excluded(self):
        transitions = [*TRANSITIONS, {**TRANSITIONS[0], 'required': False}]
        values = [validate_mapping(mapping(0)), validate_mapping(mapping(1)), validate_mapping(mapping(2, matched=1))]
        metrics = compute_metrics(values, transitions, {}, terminal_review=terminal(2))
        self.assertEqual(metrics['required_edges'], {'completed': 1, 'total': 1, 'rate': 1.0, 'missing_indices': []})

    def test_legacy_snapshot_is_not_silently_rescored(self):
        with self.assertRaisesRegex(ValueError, 'legacy evaluation policy'):
            validate_evaluation_snapshot({'evaluation_policy_version': 'utg-unmatch-review.v1'})


class EndToEndTests(unittest.TestCase):
    def test_video_to_semantic_snapshot(self):
        reviewer = ArkVideoReviewer('https://example.invalid', 'dummy', 'fake-model')
        raw_steps = [mapping(0, matched=1), mapping(1, source='Search', target='Settings', target_scope='unmatched', matched=None),
                     mapping(2, source='Settings', target='Popup', source_scope='unmatched', target_scope='unmatched', matched=None),
                     mapping(3, source='Popup', source_scope='unmatched', behavior='recovery', matched=None)]
        stages = []
        def respond(content, max_tokens):
            text = content[0]['text']
            if '当前STEP：' in text:
                step = int(text.split('当前STEP：')[1].split('\n')[0])
                stages.append(f'map-{step}')
                return {'steps': [copy.deepcopy(raw_steps[step])], '_model': 'fake-model'}
            if '查找范围：' in text:
                if '"visible_state": "Settings"' in text:
                    return {'decision': 'matched', 'node': CATALOG[2], 'evidence': 'Visible settings title'}
                return {'decision': 'no_match', 'node': None, 'evidence': 'No popup node'}
            if '最终审核的第一项' in text:
                stages.append('unmatched')
                return {'unmatched_reviews': [{'step': 2, 'decision': 'confirm', 'behavior': 'deviation', 'evidence': 'Unrelated popup'}]}
            if '循环复核器' in text:
                stages.append('loops')
                return {'loop_events': []}
            stages.append('success')
            return terminal(3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'utg.json').write_text(json.dumps(GRAPH))
            (root / 'tasks.json').write_text(json.dumps({'tasks': [{'run_id': 'demo-01', 'task_number': 1,
                'plain_description': 'Find an item', 'test_case': 'Open Search', 'path': '冷启动 → Feed → 点击搜索 → Search'}]}))
            (root / 'summary.json').write_text(json.dumps({'instruction': 'Find an item'}))
            (root / 'video.mp4').write_bytes(b'synthetic test payload; model requests mocked')
            rows = [{'step': i, 'parsed_action': {'type': 'CLICK'}, 'video': {'path': 'video.mp4'}} for i in range(4)]
            (root / 'trace.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            with patch.object(reviewer, '_request_json', side_effect=respond):
                result = evaluate_run(root, reviewer, tasks_path=root / 'tasks.json', utg_path=root / 'utg.json', run_id='demo-01')
        self.assertEqual([m['behavior'] for m in result['agent_triples']], ['on_path', 'deviation', 'deviation', 'recovery'])
        self.assertEqual(stages[-3:], ['unmatched', 'loops', 'success'])
        self.assertEqual(result['metrics']['deviation_rate'], .5)
        self.assertEqual(result['metrics']['required_edges']['rate'], 1)
        self.assertEqual(result['metrics']['recovered_episode_count'], 1)
        self.assertIn('task_subgraph', result)
        self.assertNotIn('expert_path', result)
        self.assertNotIn('from_utg_id', json.dumps(result['agent_triples']))
        validate_evaluation_snapshot(result)

    def test_app_page_graph_does_not_reparse_demonstration_action_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / 'reference.json'
            reference.write_text(json.dumps({'nodes': [{'name': 'Home', 'role': 'state'},
                    {'name': '自定义手势', 'role': 'action'}, {'name': 'Target', 'role': 'state'}]}))
            app_utg = root / 'app.json'
            app_utg.write_text(json.dumps({'page_nodes': [{'name': 'Home'}, {'name': 'Target'}]}))
            task = {'run_id': 'ref-test', 'test_case': 'Open Target', 'tree_path': str(reference), 'path': 'Home → 自定义手势 → Target'}
            captured = {}
            class Fake:
                model = 'fake'
                final_review = {'status': 'completed', 'order': ['unmatched', 'loops', 'success'], 'unmatched': [],
                                'loops': {'loop_events': []}, 'success': terminal()}
                def map_steps(self, steps, instruction, task_subgraph, progress, concurrency):
                    captured.update(task_subgraph)
                    return [validate_mapping(mapping(source='Home', target='Target', matched=1))]
            with patch.object(core, 'load_evidence', return_value={'instruction': 'Open Target', 'steps': [], 'summary': {}, 'run_dir': str(root)}), \
                 patch.object(core, 'resolve_task', return_value=(task, 1.0)):
                evaluate_run(root, Fake(), utg_path=app_utg)
        self.assertEqual(captured['triples'][-1]['action'], '自定义手势')
        self.assertEqual(len(captured['triples']), 2)


if __name__ == '__main__':
    unittest.main()
