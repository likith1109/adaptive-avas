"""Summarize alternative thresholds on saved held-out predictions for the local demo."""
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


def build_benchmark(config, output):
    """Write aggregate-only JSON and an offline HTML page. Full scores stay local."""
    crossing = config['crossing']
    report = Path(crossing['report_dir'])
    payload = dict(points=[], methods=[], detail='')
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
        else:
            payload['detail'] = 'Interactive sweep needs the local test_predictions.csv. The recorded baseline comparison is available below.'
    except (OSError, KeyError, ValueError) as exc:
        payload['detail'] = f'Interactive results unavailable: {exc}'
    (output/'benchmark.json').write_text(json.dumps(payload, allow_nan=False))
    html = Path(__file__).with_name('benchmark.html').read_text()
    (output/'benchmark.html').write_text(html)
