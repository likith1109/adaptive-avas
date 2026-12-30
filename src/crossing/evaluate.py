"""Recompute held-out controller metrics from saved predictions, with recording tables."""
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.load_pie_annotations import load_config
from src.crossing.data import windows
from src.crossing.train import score,event_metrics


def main():
    cfg=load_config(); c=cfg['crossing']; out=Path(c['report_dir'])
    tracks=pickle.loads((Path(c['output_dir'])/'tracks.pkl').read_bytes())['test']
    _,y,meta=windows(tracks,cfg)
    saved=pd.read_csv(out/'test_predictions.csv')
    training=json.loads((out/'training.json').read_text())
    recordings=np.array([tracks[ti]['recording'] for ti,i in meta])
    assert np.array_equal(y,saved.label)
    assert np.array_equal(recordings,saved.recording)
    assert np.array_equal(np.array([tracks[ti]['frames'][i] for ti,i in meta]),saved.frame)
    predictions={}
    for model in ('mlp','lstm'):
        predictions[model]=saved[model].to_numpy()>=training['selected'][model]['validation']['threshold']
    for method,key in [('raw_ttc','ttc_raw'),('smoothed_ttc','ttc_smooth')]:
        ttc=np.array([tracks[ti][key][i] for ti,i in meta])
        predictions[method]=ttc<=training['selected'][method]['validation']['threshold']
        np.testing.assert_array_equal(predictions[method],saved[method].astype(bool))
    predictions['crossing_aware']=predictions['lstm']
    rows=[]
    for recording in sorted(set(recordings)):
        take=recordings==recording
        for method,p in predictions.items():
            rows.append(dict(recording=recording,model=method,windows=int(take.sum()),
                             **score(y[take],p[take]),**event_metrics(y[take],p[take],meta[take],tracks,cfg)))
    pd.DataFrame(rows).to_csv(out/'per_recording_metrics.csv',index=False)
    aggregate=pd.read_csv(out/'metrics.csv').set_index('model')
    for method,p in predictions.items():
        for key,value in {**score(y,p),**event_metrics(y,p,meta,tracks,cfg)}.items():
            np.testing.assert_allclose(value,aggregate.loc[method,key],atol=1e-8)
    print(f'Verified aggregate metrics for {len(predictions)} methods on {len(y)} windows / {len(set(recordings))} held-out recordings.')

if __name__=='__main__':main()
