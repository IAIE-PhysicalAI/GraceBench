from __future__ import annotations
import copy
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ArkVideoReviewer, _validate_loop_events
from state_continuity import normalize_continuity, reference_scope, compact_match
from test_unmatch import mapping, TASK, CONTEXT, CATALOG


def proof(same=True,new=False):
    return {'same_state':same,'new_evidence':new,'evidence':'Same visible title, layout, controls and object identity; no new identity evidence'}


def relations(a=None,b=None):
    return {'from_previous_to':a or proof(False,True),'to_from':b or proof(False,True)}


def previous(scope='utg',resolution=None):
    value=mapping(0,source='Settings',target='Settings',source_scope=scope,target_scope=scope,
                  behavior='deviation',matched=None)
    value['reference_scope']=reference_scope(CONTEXT,TASK)
    value['last_known_state']={'name':'Feed'}
    if resolution:
        value['to_match'].update(resolution=resolution,no_match_confirmed=resolution=='no_match')
    return value


class StateContinuityTests(unittest.TestCase):
    def setUp(self):
        self.reviewer=ArkVideoReviewer('https://example.invalid','dummy','fake')

    def test_video_supported_known_source_is_reused_without_query(self):
        prior=previous()
        value=mapping(1,source='Settings',source_scope='unmatched',matched=None)
        value['state_continuity']=relations(a=proof())
        with patch.object(self.reviewer,'_select_semantic_node') as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        request.assert_not_called()
        self.assertEqual(value['from_match']['node'],prior['to_match']['node'])
        self.assertEqual(value['from_match']['reuse']['source_step'],0)
        self.assertEqual(value['behavior'],'on_path')
        self.assertIsNone(value['matched_transition_index'])

    def test_same_state_negative_match_is_reused_across_and_within_step(self):
        prior=previous('unmatched','no_match')
        value=mapping(1,source='Unrecorded campaign',target='Unrecorded campaign',
                      source_scope='unmatched',target_scope='unmatched',behavior='stagnation',matched=None)
        value['state_continuity']=relations(proof(),proof())
        with patch.object(self.reviewer,'_select_semantic_node') as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        request.assert_not_called()
        self.assertEqual(len(value['match_reuse']),2)
        self.assertEqual(value['match_status'],'unmatched')
        self.assertEqual(value['last_known_state'],prior['last_known_state'])
        self.assertEqual(value['behavior'],'stagnation')
        self.assertTrue(value['to_match']['no_match_confirmed'])

    def test_new_evidence_invalidates_same_state_cache(self):
        prior=previous()
        value=mapping(1,source='Settings',source_scope='unmatched')
        value['state_continuity']=relations(a=proof(True,True))
        with patch.object(self.reviewer,'_select_semantic_node',return_value=(CATALOG[2],
                {'stage':'utg_neighbors','decision':'matched','evidence':'New visible controls confirm settings'})) as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        self.assertEqual(request.call_count,1)
        self.assertEqual(value['match_reuse'],[])

    def test_no_effect_does_not_reuse_a_new_destination(self):
        prior=previous('unmatched','no_match')
        value=mapping(1,source='Campaign',target='Settings',source_scope='unmatched',target_scope='unmatched',effect='no_effect')
        value['state_continuity']=relations(proof(),proof(False,True))
        with patch.object(self.reviewer,'_select_semantic_node',return_value=(CATALOG[2],
                {'stage':'utg_neighbors','decision':'matched','evidence':'Destination is a new page'})) as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        self.assertEqual(request.call_count,1)
        self.assertEqual(value['from_match']['scope'],'unmatched')
        self.assertEqual(value['to_match']['scope'],'utg')
        self.assertEqual([r['endpoint'] for r in value['match_reuse']],['from'])

    def test_popup_change_forces_lookup_even_on_same_background_page(self):
        value=mapping(target='Home with update modal',target_scope='unmatched')
        value['state_continuity']=relations(b=proof(True,True))
        def miss(facts,candidates,stage,**kwargs):
            return None,{'stage':stage,'decision':'no_match','evidence':'New overlay lacks reference'}
        with patch.object(self.reviewer,'_select_semantic_node',side_effect=miss) as request:
            self.reviewer._resolve_utg_fallback(value,TASK,None)
        self.assertEqual(request.call_count,2)
        self.assertEqual(value['match_reuse'],[])

    def test_fresh_task_match_wins_over_cached_miss(self):
        prior=previous('unmatched','no_match')
        value=mapping(1)
        value['state_continuity']=relations(proof(),proof())
        with patch.object(self.reviewer,'_select_semantic_node') as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        request.assert_not_called()
        self.assertEqual(value['from_match']['scope'],'task_subgraph')
        self.assertEqual(value['match_reuse'],[])

    def test_graph_or_task_change_prevents_cross_reference_reuse(self):
        for key in ('utg_sha256','app','task_sha256','task_nodes_sha256'):
            prior=previous();prior['reference_scope'][key]='different'
            value=mapping(1,source='Settings',source_scope='unmatched')
            value['state_continuity']=relations(a=proof())
            with patch.object(self.reviewer,'_select_semantic_node',return_value=(CATALOG[2],
                     {'stage':'utg_neighbors','decision':'matched','evidence':'Current reference lookup'})) as request:
                self.reviewer._resolve_utg_fallback(value,TASK,prior)
            self.assertEqual(request.call_count,1)
            self.assertEqual(value['match_reuse'],[])

    def test_insufficient_previous_match_is_not_reused(self):
        prior=previous('unmatched','unconfirmed')
        value=mapping(1,source='Settings',source_scope='unmatched')
        value['state_continuity']=relations(a=proof())
        with patch.object(self.reviewer,'_select_semantic_node',return_value=(CATALOG[2],
                 {'stage':'utg_neighbors','decision':'matched','evidence':'Resolved this time'})) as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        self.assertEqual(request.call_count,1)
        self.assertEqual(value['match_reuse'],[])

    def test_no_continuity_assessment_does_not_enable_reuse(self):
        self.assertFalse(normalize_continuity(None)['from_previous_to']['same_state'])
        prior=previous();value=mapping(1,source='Settings',source_scope='unmatched')
        with patch.object(self.reviewer,'_select_semantic_node',return_value=(CATALOG[2],
                 {'stage':'utg_neighbors','decision':'matched','evidence':'Fresh lookup'})) as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        self.assertEqual(request.call_count,1)

    def test_same_state_claim_needs_boolean_fields_and_visible_evidence(self):
        for relation in ({'same_state':'yes','new_evidence':False,'evidence':'proof'},
                         {'same_state':True,'new_evidence':False,'evidence':''},
                         {'same_state':True,'evidence':'proof'}):
            with self.assertRaises(ValueError):normalize_continuity({'to_from':relation})

    def test_reuse_does_not_mutate_prior_match_or_feed_recursive_history(self):
        prior=previous();saved=copy.deepcopy(prior)
        value=mapping(1,source='Settings',source_scope='unmatched')
        value['state_continuity']=relations(a=proof())
        self.reviewer._resolve_utg_fallback(value,TASK,prior)
        self.assertEqual(prior,saved)
        compact=compact_match(value['from_match'])
        self.assertNotIn('search',compact)
        self.assertNotIn('reuse',compact)
        self.assertIn('node',compact)

    def test_video_mapping_response_drives_reuse_without_extra_model_calls(self):
        prior=previous()
        raw=mapping(1,source='Settings',target='Settings',source_scope='unmatched',target_scope='unmatched',
                    behavior='stagnation',effect='no_effect',matched=None)
        raw['state_continuity']=relations(proof(),proof())
        with tempfile.TemporaryDirectory() as tmp:
            video=Path(tmp)/'step.mp4';video.write_bytes(b'video requests are mocked')
            with patch.object(self.reviewer,'_request_json',return_value={'steps':[raw],'_model':'fake'}) as request:
                result=self.reviewer.map_step({'step':1,'parsed_action':{'type':'CLICK'},
                    'video':{'resolved_path':str(video)}},'task',TASK,previous_mapping=prior)
        self.assertEqual(request.call_count,1)
        self.assertEqual(len(result['match_reuse']),2)
        self.assertEqual(result['behavior'],'deviation')
        self.assertIsNone(result['matched_transition_index'])

    def test_disable_switch_forces_fresh_lookup_despite_continuity_proof(self):
        self.reviewer.reuse_state_continuity=False
        prior=previous()
        value=mapping(1,source='Settings',target='Settings',source_scope='unmatched',target_scope='unmatched')
        value['state_continuity']=relations(proof(),proof())
        with patch.object(self.reviewer,'_select_semantic_node',return_value=(CATALOG[2],
                 {'stage':'utg_neighbors','decision':'matched','evidence':'Fresh lookup'})) as request:
            self.reviewer._resolve_utg_fallback(value,TASK,prior)
        self.assertEqual(request.call_count,2)
        self.assertEqual(value['match_reuse'],[])

    def test_loop_guard_uses_proven_identity_despite_countdown_description_changes(self):
        prior=previous('unmatched','no_match')
        first=mapping(1,source='Campaign',target='Campaign countdown 12:01',
                      source_scope='unmatched',target_scope='unmatched')
        first['state_continuity']=relations(proof(),proof())
        self.reviewer._resolve_utg_fallback(first,TASK,prior)
        second=mapping(2,source='Campaign countdown 12:00',target='Campaign countdown 11:59',
                       source_scope='unmatched',target_scope='unmatched')
        second['state_continuity']=relations(proof(),proof())
        self.reviewer._resolve_utg_fallback(second,TASK,first)
        events,rejected=_validate_loop_events([{'steps':[1,2],'repeat_count':2}], [prior,first,second])
        self.assertEqual(len(events),1)
        self.assertEqual(rejected,[])

    def test_new_items_are_not_merged_by_shared_generic_node(self):
        first=mapping(1,target='Feed with room A')
        second=mapping(2,target='Feed with room B')
        first['to_match']['node']=second['to_match']['node']={'name':'Feed'}
        events,rejected=_validate_loop_events([{'steps':[1,2],'repeat_count':2}], [first,second])
        self.assertEqual(events,[])
        self.assertEqual(len(rejected),1)


if __name__=='__main__':unittest.main()
