"""Summarize alternative thresholds on saved held-out predictions for the local demo."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def threshold_sweep(saved, stride, thresholds):
    """Count eligible tracks, forecast hits, and runs of false-positive windows."""
    ordered = saved.sort_values(['recording', 'ped_id', 'frame'])
    if ordered.empty or ordered.duplicated(['recording', 'ped_id', 'frame']).any():
        raise ValueError('Expected unique prediction windows.')
    scores = ordered['lstm'].to_numpy(dtype=float)
    labels = ordered['label'].to_numpy()
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Expected LSTM scores between zero and one.')
    if not np.isin(labels, (0, 1)).all() or stride < 1:
        raise ValueError('Expected binary window labels and a positive frame stride.')
    positive = labels == 1
    if not positive.any():
        raise ValueError('Expected crossing events in the saved test set.')

    groups = ordered.groupby(['recording', 'ped_id'], sort=False).ngroup().to_numpy()
    frames = ordered['frame'].to_numpy()
    continues = (groups[1:] == groups[:-1]) & (np.diff(frames) <= stride)
    eligible = len(np.unique(groups[positive]))
    points = []
    for threshold in thresholds:
        predicted = scores >= threshold
        hit = positive & predicted
        false = predicted & ~positive
        events = len(np.unique(groups[hit]))
        true_windows, predicted_windows = int(hit.sum()), int(predicted.sum())
        points.append(dict(
            threshold=threshold, detected=events, missed=eligible-events,
            false_alerts=int(false.sum())-int((false[1:] & false[:-1] & continues).sum()),
            f1=2*true_windows/(int(positive.sum())+predicted_windows),
            precision=true_windows/predicted_windows if predicted_windows else 0.0,
        ))
    return dict(eligible=eligible, windows=len(ordered), recordings=ordered['recording'].nunique(), points=points)


def add_gru(payload, saved, prediction_path, crossing):
    """Publish the challenger only when its scores match this exact split."""
    directory = Path(crossing['output_dir'])/'gru'
    artifact = directory/'result.json'
    if not artifact.exists():
        return
    try:
        result = json.loads(artifact.read_text())
        if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != result['baseline_sha256']:
            raise ValueError('GRU was evaluated on a different saved test run.')
        score_path = directory/'scores.npy'
        if hashlib.sha256(score_path.read_bytes()).hexdigest() != result['scores_sha256']:
            raise ValueError('GRU scores differ from the evaluated artifact.')
        scores = np.load(score_path,allow_pickle=False)
        if scores.shape != (len(saved),):
            raise ValueError('GRU score count differs from the saved test windows.')
        metrics = result['metrics']
        reference = float(metrics['threshold'])
        thresholds = sorted({i/100 for i in range(101)} | {reference})
        # The sweep consumes a single score column. Supply the GRU values in the
        # same chronological rows used for the LSTM.
        sweep = threshold_sweep(saved.assign(lstm=scores),
                                int(crossing['endpoint_stride_frames']),thresholds)
        calibrated = next(p for p in sweep['points'] if p['threshold'] == reference)
        baseline = dict(name='GRU challenger',threshold=reference,
                        detected=metrics['detected_crossings'],missed=metrics['missed_crossings'],
                        false_alerts=metrics['false_escalations'],f1=metrics['f1'])
        if any(calibrated[k]!=baseline[k] for k in ('detected','missed','false_alerts')) or not np.isclose(calibrated['f1'],baseline['f1'],atol=1e-8,rtol=0):
            raise ValueError('GRU scores do not reproduce the saved evaluation.')
        payload['gru'] = dict(**sweep,baseline=baseline,quick=result['quick'],
                              parameters=result['parameters'],hidden=result['chosen']['hidden'],
                              epoch=result['chosen']['best_epoch'])
        payload['methods'].insert(1,baseline)
    except (OSError, KeyError, ValueError) as exc:
        payload['gru_detail'] = f'GRU comparison unavailable: {exc}'


def build_benchmark(config, output):
    """Write aggregate-only JSON and an offline HTML page. Full scores stay local."""
    crossing = config['crossing']
    report = Path(crossing['report_dir'])
    payload = dict(points=[], methods=[], detail='', gru_detail='Train the GRU locally and restart the lab to enable comparison.')
    try:
        metrics = pd.read_csv(report/'metrics.csv').set_index('model')
        names = {'lstm':'Temporal LSTM', 'mlp':'Single-frame MLP',
                 'raw_ttc':'Raw TTC', 'smoothed_ttc':'Smoothed TTC'}
        for method, name in names.items():
            row = metrics.loc[method]
            payload['methods'].append(dict(
                name=name, detected=int(row['detected_crossings']),
                missed=int(row['missed_crossings']), false_alerts=int(row['false_escalations']),
                f1=float(row['f1'])))
        lstm = payload['methods'][0]
        payload['baseline'] = dict(**lstm, threshold=float(metrics.loc['lstm', 'threshold']))
        payload['eligible'] = lstm['detected']+lstm['missed']
        prediction_path = report/'test_predictions.csv'
        if prediction_path.exists():
            saved = pd.read_csv(prediction_path, usecols=['recording','ped_id','frame','label','lstm'])
            reference = payload['baseline']['threshold']
            thresholds = sorted({i/100 for i in range(101)} | {reference})
            sweep = threshold_sweep(saved, int(crossing['endpoint_stride_frames']), thresholds)
            baseline = next(p for p in sweep['points'] if p['threshold'] == reference)
            if any(baseline[k] != lstm[k] for k in ('detected','missed','false_alerts')) or not np.isclose(baseline['f1'], lstm['f1'], atol=1e-8, rtol=0):
                raise ValueError('Saved prediction windows do not match the recorded baseline.')
            payload.update(sweep)
            add_gru(payload,saved,prediction_path,crossing)
        else:
            payload['detail'] = 'Interactive sweep needs the local test_predictions.csv. The recorded baseline comparison is available below.'
    except (OSError, KeyError, ValueError) as exc:
        payload['detail'] = f'Interactive results unavailable: {exc}'
    (output/'benchmark.json').write_text(json.dumps(payload, allow_nan=False))
    html = Path(__file__).with_name('benchmark.html').read_text()
    (output/'benchmark.html').write_text(html)
