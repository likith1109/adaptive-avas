"""Validate gallery claims against actual annotations and saved held-out outputs."""
import copy
import json
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from src.crossing.lab_data import scene_outcome
from src.data.load_pie_annotations import load_config


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load_config()
        cls.root=Path(cls.cfg['crossing']['output_dir'])/'replays'
        cls.side=json.loads((cls.root/'lab_sidewalk_pass.json').read_text())
        cls.miss=json.loads((cls.root/'lab_crossing_missed.json').read_text())

    def test_substitutes_confirm_intended_outcomes(self):
        self.assertTrue(all(r['observed_crossing']==0 and r['warnings']['B_crossing_aware'] is False for r in self.side['rows']))
        self.assertEqual(scene_outcome(self.side,1)['kind'],'non_crossing_no_warning')
        result=scene_outcome(self.miss,1)
        self.assertEqual(result['kind'],'missed_advance_warning')
        self.assertTrue(result['fully_scored_horizon'])
        self.assertEqual(result['onset_frame'],5921)
        self.assertAlmostEqual(result['late_s'],5/30)
        rows={r['frame']:r for r in self.miss['rows']}
        self.assertTrue(all(rows[f]['warnings']['B_crossing_aware'] is False for f in range(5891,5921)))
        self.assertTrue(rows[5926]['warnings']['B_crossing_aware'])

    def test_unknown_horizon_cannot_be_labeled_a_miss(self):
        changed=copy.deepcopy(self.miss)
        changed['rows'][160]['warnings']['B_crossing_aware']=None
        changed['rows'][160]['probability']=None
        self.assertEqual(scene_outcome(changed,1)['kind'],'unconfirmed')

    def test_probabilities_match_saved_held_out_predictions(self):
        stored=pd.read_csv(Path(self.cfg['crossing']['report_dir'])/'test_predictions.csv')
        for bundle in [self.side,self.miss]:
            self.assertEqual(bundle['recording'],'set03/video_0002')
            self.assertEqual(bundle['threshold'],.6)
            rows={r['frame']:r for r in bundle['rows']}
            subset=stored[(stored.ped_id==bundle['ped_id'])&stored.frame.isin(rows)]
            self.assertGreater(len(subset),20)
            np.testing.assert_allclose([rows[int(row.frame)]['probability'] for row in subset.itertuples()],subset.lstm,atol=1e-6)

    def test_sample_exact_audio_and_sidewalk_silence(self):
        for bundle in [self.side,self.miss]:
            self.assertTrue(all(r['prediction_available'] for r in bundle['rows']))
            for mode,name in bundle['audio'].items():
                with wave.open(str(self.root/name)) as audio:
                    self.assertEqual(audio.getnframes(),round(len(bundle['rows'])*audio.getframerate()/bundle['fps']))
                    samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2')
                    if bundle is self.side and mode=='B_crossing_aware':
                        self.assertTrue((samples==0).all())


if __name__=='__main__':
    unittest.main()
