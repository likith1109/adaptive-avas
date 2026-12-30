"""Meaningful regression checks for time leakage, censoring, and replay alignment."""
import copy
import io
import json
import pickle
from pathlib import Path
import unittest
import wave
import numpy as np
import pandas as pd
from src.crossing.data import windows, read_recording
from src.crossing.train import score, event_metrics, probability
from src.crossing.replay import load_crossing, component_html
from src.data.load_pie_annotations import load_config


class CrossingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load_config()
        cls.tracks=pickle.loads((Path(cls.cfg['crossing']['output_dir'])/'tracks.pkl').read_bytes())

    def synthetic(self,n=140):
        return dict(frames=np.arange(n),cross=np.zeros(n,dtype=int),x=np.ones((n,12),dtype='float32'),
                    onsets=np.array([],dtype=int),recording='fixture',ped_id='fixture')

    def test_observed_transition_and_right_censoring(self):
        t=self.synthetic();t['cross'][100:]=1;t['onsets']=np.array([100])
        x,y,meta=windows([t],self.cfg)
        f=meta[:,1]
        self.assertTrue(np.array_equal(y,((100-f)>0)&((100-f)<=30)))
        self.assertTrue((f<100).all())
        t=self.synthetic();_,y,meta=windows([t],self.cfg)
        self.assertEqual(int(y.sum()),0)
        self.assertTrue((meta[:,1]+30<140).all())

    def test_no_future_inputs_and_no_gap_bridging(self):
        t=self.synthetic();a,_,m=windows([t],self.cfg)
        changed=copy.deepcopy(t);changed['x'][80:]*=99
        b,_,n=windows([changed],self.cfg)
        np.testing.assert_array_equal(a[m[:,1]<80],b[n[:,1]<80])
        changed=copy.deepcopy(t);changed['frames'][70:]+=10
        _,_,meta=windows([changed],self.cfg)
        self.assertFalse(any(i-33<70<=i+30 for i in meta[:,1]))
        irrelevant=self.synthetic();irrelevant['cross'][:]=-1
        with self.assertRaises(ValueError):windows([irrelevant],self.cfg)

    def test_actual_xml_features_are_causal(self):
        """Future boxes and speed changes must not affect any earlier feature."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'set_fixture';root.mkdir()
            path=root/'video_0001_annt.xml';obd=root/'video_0001_obd.xml'
            def write(future):
                boxes=[];speeds=[]
                for f in range(100):
                    shift=20 if future and f>=70 else 0
                    boxes.append(f'<box frame="{f}" xtl="{100+shift}" ytl="100" xbr="{150+shift}" ybr="{250+shift}"><attribute name="id">fixture</attribute><attribute name="cross">not-crossing</attribute></box>')
                    speeds.append(f'<frame id="{f}" OBD_speed="{10+shift}"/>')
                path.write_text('<annotations><track label="pedestrian">'+''.join(boxes)+'</track></annotations>')
                obd.write_text('<annotations>'+''.join(speeds)+'</annotations>')
            write(False);a=read_recording(path,self.cfg)[0]
            write(True);b=read_recording(path,self.cfg)[0]
            np.testing.assert_array_equal(a['x'][:70],b['x'][:70])
            self.assertFalse(np.array_equal(a['x'][70:],b['x'][70:]))

    def test_recording_splits_are_disjoint(self):
        seen=set()
        for split,tracks in self.tracks.items():
            recordings={t['recording'] for t in tracks}
            self.assertFalse(recordings&seen);seen|=recordings
            self.assertTrue(all(t['recording'].split('/')[0] in self.cfg['data']['splits'][split] for t in tracks))

    def test_saved_predictions_and_metrics_recompute(self):
        x,y,meta=windows(self.tracks['test'],self.cfg)
        rows=pd.read_csv(Path(self.cfg['crossing']['report_dir'])/'metrics.csv').set_index('model')
        stored=pd.read_csv(Path(self.cfg['crossing']['report_dir'])/'test_predictions.csv')
        for kind in ('lstm','mlp'):
            model,ck=load_crossing(self.cfg,kind)
            z=((x-np.array(ck['mean']))/np.array(ck['scale'])).astype('float32')
            p=probability(model,z)
            np.testing.assert_allclose(p,stored[kind],atol=1e-6)
            pred=p>=ck['threshold']
            for metric,value in {**score(y,pred),**event_metrics(y,pred,meta,self.tracks['test'],self.cfg)}.items():
                self.assertAlmostEqual(value,rows.loc[kind,metric],places=6)

    def test_replay_audio_and_frame_alignment(self):
        directory=Path(self.cfg['crossing']['output_dir'])/'replays'
        for name in ('crossing','sidewalk_pass'):
            bundle=json.loads((directory/f'{name}.json').read_text())
            frames=[r['frame'] for r in bundle['rows']]
            self.assertEqual(frames,list(range(frames[0],frames[-1]+1)))
            durations=[]
            for mode,file in bundle['audio'].items():
                with wave.open(str(directory/file)) as audio:
                    self.assertEqual(audio.getframerate(),self.cfg['demo']['tone']['sample_rate'])
                    duration=audio.getnframes()/audio.getframerate();durations.append(duration)
                    self.assertAlmostEqual(duration,len(frames)/bundle['fps'],places=4)
                    samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2')
                    if mode!='A_constant':
                        for i,row in enumerate(bundle['rows']):
                            # Interior silence must match warning-off frames, excluding fade boundaries.
                            if not row['warnings'][mode]:
                                lo=round((i+0.3)/bundle['fps']*audio.getframerate())
                                hi=round((i+0.7)/bundle['fps']*audio.getframerate())
                                self.assertTrue((samples[lo:hi]==0).all())
            self.assertEqual(len(set(durations)),1)
            html=component_html(bundle,directory)
            self.assertNotIn('__PAYLOAD__',html)
            if bundle['video'] is None:self.assertIn('PIE VIDEO UNAVAILABLE',html)
        self.assertTrue(any(r['observed_crossing']==1 for r in json.loads((directory/'crossing.json').read_text())['rows']))
        self.assertTrue(all(r['observed_crossing']==0 for r in json.loads((directory/'sidewalk_pass.json').read_text())['rows']))

if __name__=='__main__':unittest.main()
