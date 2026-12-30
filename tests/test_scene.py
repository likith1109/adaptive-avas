"""Long-scene checks: causal overlap, missing data, and exact media frame clock."""
import copy
import json
import pickle
import unittest
import wave
from pathlib import Path

import numpy as np
import torch
from src.crossing.scene import scene_rows, warning_episodes
from src.data.load_pie_annotations import load_config, parse_vehicle_obd_xml


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        torch.set_num_threads(cls.cfg['crossing']['cpu_threads'])
        cls.root = Path(cls.cfg['crossing']['output_dir']) / 'replays'
        cls.bundle = json.loads((cls.root/'crossing_scene.json').read_text())
        tracks = pickle.loads((cls.root.parent/'tracks.pkl').read_bytes())['test']
        cls.track = next(t for t in tracks if t['ped_id'] == cls.bundle['ped_id'])
        cls.obd = parse_vehicle_obd_xml(Path(cls.cfg['data']['pie_annotations_dir'])/'set03/video_0002_obd.xml')

    def test_long_scene_matches_original_predictions_and_media_clock(self):
        b = self.bundle
        self.assertEqual([r['frame'] for r in b['rows']], list(range(11763, 12183)))
        self.assertEqual(b['onset_time_s'], 6.0)
        short = json.loads((self.root/'crossing.json').read_text())
        lookup = {r['frame']: r for r in b['rows']}
        for row in short['rows']:
            new = lookup[row['frame']]
            self.assertEqual(row['warnings'], new['warnings'])
            self.assertAlmostEqual(row['probability'], new['probability'], places=6)
            np.testing.assert_allclose(row['avas_parameters'], new['avas_parameters'], atol=1e-6)
            self.assertEqual(row['boxes'], new['boxes'])
        for path in b['audio'].values():
            with wave.open(str(self.root/path)) as audio:
                self.assertEqual(audio.getnframes(), 14*audio.getframerate())
        episodes = warning_episodes(b['rows'], 'B_crossing_aware', b['fps'])
        continuous = next(e for e in episodes if e['start_s'] < 6 < e['end_s'])
        self.assertEqual(continuous['start_frame'], 11924)
        self.assertEqual(continuous['end_frame'], 12003)
        self.assertAlmostEqual(6-continuous['start_s'], 19/30)

    def test_missing_track_and_warmup_are_unavailable_not_extrapolated(self):
        start = int(self.track['frames'][0])
        rows, _ = scene_rows(self.track, [self.track], self.cfg, start-2, start+36, self.obd)
        for row in rows[:2]:
            self.assertFalse(row['track_available'])
            self.assertIsNone(row['probability'])
            self.assertIsNone(row['observed_crossing'])
            self.assertIsNone(row['avas_parameters'])
            self.assertIsNone(row['warnings']['B_crossing_aware'])
            self.assertEqual(row['boxes'], [])
            self.assertTrue(row['warnings']['A_constant'])
            self.assertIsNotNone(row['ego_speed_kmh'])
        self.assertTrue(rows[2]['track_available'])
        self.assertIsNone(rows[2]['warnings']['B_crossing_aware'])
        self.assertTrue(rows[-1]['prediction_available'])

    def test_scene_inference_does_not_use_future_track_features(self):
        start = self.bundle['start_frame']
        stop = start+30
        changed = copy.deepcopy(self.track)
        future = changed['frames'] >= stop
        changed['x'][future] *= 2
        changed['ttc_raw'][future] += 5
        first, _ = scene_rows(self.track, [self.track], self.cfg, start, stop, self.obd)
        second, _ = scene_rows(changed, [changed], self.cfg, start, stop, self.obd)
        for a, b in zip(first, second):
            self.assertAlmostEqual(a['probability'], b['probability'], places=6)
            np.testing.assert_allclose(a['avas_parameters'], b['avas_parameters'], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
