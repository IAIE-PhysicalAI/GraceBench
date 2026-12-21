import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_batches import read_batch, agreement


class ComparisonTests(unittest.TestCase):
    def test_finalized_but_unscored_labels_are_not_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'samples/case';directory.mkdir(parents=True)
            (root/'batch_summary.json').write_text(json.dumps({'results':[{'sample_id':'case','status':'failed'}]}))
            (directory/'failed.json').write_text(json.dumps({'error':'uncertain blocks scoring',
                'partial_mappings':[{'step':0,'behavior':'uncertain','match_status':'unmatched'}],
                'final_review':{'status':'completed'}}))
            _,outputs=read_batch(root)
            self.assertEqual(outputs['case']['agent_triples'][0]['behavior'],'uncertain')
            self.assertFalse(outputs['case']['_scored'])
            self.assertNotIn('metrics',outputs['case'])

    def test_uncertain_predictions_count_as_disagreement_and_ambiguous_references_are_separate(self):
        rows=[{'prediction':'uncertain','strict':True,'action':'CLICK','exact_match':False,'acceptable_match':False},
              {'prediction':'on_path','strict':False,'action':'WAIT','exact_match':False,'acceptable_match':True}]
        result=agreement(rows)
        self.assertEqual(result['covered_steps'],2)
        self.assertEqual(result['strict_covered_steps'],1)
        self.assertEqual(result['strict_matches'],0)
        self.assertEqual(result['ambiguous_covered_steps'],1)
        self.assertEqual(result['strict_agreement'],0)


if __name__=='__main__':unittest.main()
