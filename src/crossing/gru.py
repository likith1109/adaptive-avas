"""Train the optional GRU challenger and score it on the existing held-out windows."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.crossing.data import windows
from src.crossing.train import event_metrics, fit_on_validation, probability, score
from src.data.load_pie_annotations import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true',
                        help='Use the smallest configured model and stop after at most three epochs')
    args = parser.parse_args()
    cfg = load_config()
    settings = cfg['crossing']
    seed = cfg['seed']
    output = Path(settings['output_dir'])
    track_path = output/'tracks.pkl'
    saved_path = Path(settings['report_dir'])/'test_predictions.csv'
    if not track_path.is_file() or not saved_path.is_file():
        parser.exit(1, 'GRU needs the baseline tracks.pkl and test_predictions.csv. Run the original crossing training setup first.\n')

    fit_settings = dict(settings)
    if args.quick:
        fit_settings['epochs'] = min(settings['epochs'], 3)
        fit_settings['hidden_dims'] = [min(settings['hidden_dims'])]
    torch.set_num_threads(settings['cpu_threads'])
    torch.use_deterministic_algorithms(True)

    print('Preparing shared crossing windows…', flush=True)
    tracks = pickle.loads(track_path.read_bytes())
    test_x, test_y, meta = windows(tracks['test'], cfg)
    baseline = pd.read_csv(saved_path)
    test_keys = pd.DataFrame([
        dict(recording=tracks['test'][ti]['recording'], ped_id=str(tracks['test'][ti]['ped_id']),
             frame=int(tracks['test'][ti]['frames'][i]), label=int(test_y[k]))
        for k,(ti,i) in enumerate(meta)
    ])
    if not test_keys.equals(baseline[test_keys.columns].astype(test_keys.dtypes)):
        parser.exit(1, 'GRU test windows differ from the saved LSTM run. Rebuild the crossing data before comparing.\n')
    train_x, train_y, _ = windows(tracks['train'], cfg)
    val_x, val_y, _ = windows(tracks['val'], cfg)
    flat = train_x.reshape(-1, train_x.shape[-1])
    mean, scale = flat.mean(0), flat.std(0).clip(min=1e-6)

    def normalize(x):
        return ((x-mean)/scale).astype('float32')

    model, chosen, trials = fit_on_validation('gru',normalize(train_x),train_y,
                                             normalize(val_x),val_y,fit_settings,seed)
    threshold = chosen['validation']['threshold']
    p = probability(model,normalize(test_x))
    pred = p>=threshold
    metrics = dict(threshold=threshold,**score(test_y,pred),
                   average_precision=float(average_precision_score(test_y,p)),
                   **event_metrics(test_y,pred,meta,tracks['test'],cfg))
    modeldir = Path(settings['models_dir'])
    modeldir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(),kind='gru',hidden=chosen['hidden'],
                    mean=mean.tolist(),scale=scale.tolist(),features=settings['features'],
                    threshold=threshold,config=fit_settings,seed=seed),modeldir/'gru.pt')
    destination = output/'gru'
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination/'scores.npy',p,allow_pickle=False)
    artifact = dict(metrics=metrics, chosen=chosen, trials=trials, quick=args.quick,
                    parameters=sum(v.numel() for v in model.parameters()),
                    baseline_sha256=hashlib.sha256(saved_path.read_bytes()).hexdigest(),
                    scores_sha256=hashlib.sha256((destination/'scores.npy').read_bytes()).hexdigest())
    (destination/'result.json').write_text(json.dumps(artifact,indent=2,allow_nan=False))
    print(pd.DataFrame([metrics]).to_string(index=False),flush=True)
    print('Restart the Dashcam Lab to see the GRU comparison.',flush=True)


if __name__ == '__main__':
    main()
