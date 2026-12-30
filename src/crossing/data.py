"""Parse original PIE observations and create recording-isolated causal windows."""
from pathlib import Path
import json
import pickle
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from src.data.load_pie_annotations import parse_vehicle_obd_xml


def read_recording(path, cfg):
    """Only frame observations are features; track-level intention is never read."""
    root = ET.parse(path).getroot()
    obd = parse_vehicle_obd_xml(path.with_name(path.name.replace('_annt', '_obd')))
    fps = cfg['data']['fps']
    w, h = cfg['data']['image_width'], cfg['data']['image_height']
    calibration = json.loads(Path(cfg['data']['camera_params_path']).read_text())
    focal = calibration['K'][1][1]
    tracks = []
    for element in root.findall('track'):
        if element.get('label') != 'pedestrian':
            continue
        rows = []
        for box in element.findall('box'):
            if box.get('outside', '0') == '1':
                continue
            a = {v.get('name'): v.text for v in box.findall('attribute')}
            f = int(box.get('frame'))
            speed = obd.get(f, {}).get('OBD_speed', np.nan)
            rows.append([f, *[float(box.get(k)) for k in ('xtl','ytl','xbr','ybr')],
                         speed, {'not-crossing':0,'crossing':1}.get(a.get('cross'),-1),
                         int(a.get('action') == 'walking'), int(a.get('look') == 'looking'),
                         {'none':0,'part':1,'full':2}.get(a.get('occlusion'),2), a.get('id')])
        if not rows:
            continue
        d = pd.DataFrame(rows, columns=['frame','x1','y1','x2','y2','speed','cross','action','look','occlusion','ped_id'])
        d = d.sort_values('frame').drop_duplicates('frame').reset_index(drop=True)
        # Never interpolate telemetry or geometry backwards from future frames.
        d['speed'] = d.speed.where(d.speed.between(0, cfg['data']['max_valid_speed_kmh'])).ffill()
        bw, bh = d.x2-d.x1, d.y2-d.y1
        cx, cy = (d.x1+d.x2)/2/w, (d.y1+d.y2)/2/h
        dt = d.frame.diff()/fps
        distance = (focal*cfg['data']['assumed_pedestrian_height_m']/bh.clip(lower=1)).clip(upper=cfg['crossing']['max_distance_m'])
        sm = distance.rolling(cfg['crossing']['smooth_frames'], min_periods=1).mean()
        lo, hi = cfg['crossing']['geometry_closing_clip_ms']
        alpha = cfg['crossing']['ego_closing_weight']
        def ttc(dist):
            closing = (alpha*d.speed/3.6+(1-alpha)*(-dist.diff()/dt).fillna(d.speed/3.6).clip(lo,hi)).clip(lower=0)
            return np.where(closing >= cfg['data']['min_closing_speed_ms'],
                            dist/closing.clip(lower=cfg['data']['min_closing_speed_ms']), cfg['data']['max_ttc_s']).clip(0,cfg['data']['max_ttc_s'])
        raw, smooth = ttc(distance), ttc(sm)
        x = np.column_stack([cx,cy,bw/w,bh/h,(cx.diff()/dt).fillna(0),(cy.diff()/dt).fillna(0),
                             d.speed,distance,raw,d.action,d.look,d.occlusion]).astype('float32')
        cross, frames = d.cross.to_numpy(), d.frame.to_numpy()
        onset = frames[1:][(cross[1:]==1)&(cross[:-1]==0)&(np.diff(frames)==1)]
        tracks.append(dict(recording=f'{path.parent.name}/{path.stem.replace("_annt", "")}',
                           ped_id=str(d.ped_id.iloc[0]), frames=frames, cross=cross,
                           boxes=d[['x1','y1','x2','y2']].to_numpy(), x=x,
                           ttc_raw=raw, ttc_smooth=smooth, onsets=onset))
    return tracks


def prepare(cfg):
    c = cfg['crossing']
    out = Path(c['output_dir']); out.mkdir(parents=True, exist_ok=True)
    all_tracks, manifest = {}, {}
    assigned = set()
    # Split source recordings BEFORE any window construction or scaler fitting.
    for split, sets in cfg['data']['splits'].items():
        tracks, recordings = [], []
        for set_id in sets:
            for path in sorted((Path(cfg['data']['pie_annotations_dir'])/set_id).glob('*_annt.xml')):
                recording = f'{set_id}/{path.stem.replace("_annt", "")}'
                if recording in assigned:
                    raise ValueError(f'Recording overlaps splits: {recording}')
                assigned.add(recording); recordings.append(recording)
                tracks.extend(read_recording(path,cfg))
        all_tracks[split] = tracks
        manifest[split] = dict(recordings=recordings, tracks=len(tracks))
        print(f'{split}: {len(recordings)} recordings, {len(tracks)} tracks', flush=True)
    with (out/'tracks.pkl').open('wb') as f:
        pickle.dump(all_tracks,f)
    (out/'split_manifest.json').write_text(json.dumps(manifest,indent=2))
    return all_tracks


def windows(tracks, cfg):
    """Complete past windows; negatives require a completely observed future horizon.

    First observed 0->1 onset ends a track's prediction period. Already-crossing
    tracks and irrelevant/gapped observations cannot provide negative examples.
    """
    c = cfg['crossing']; horizon = round(c['horizon_s']*cfg['data']['fps'])
    seq, step, stride = c['sequence_length'], c['sample_step_frames'], c['endpoint_stride_frames']
    xs, ys, metadata = [], [], []
    for ti,t in enumerate(tracks):
        f, cross = t['frames'],t['cross']; lookup = {v:i for i,v in enumerate(f)}
        first_cross = f[cross==1][0] if np.any(cross==1) else np.inf
        onset = t['onsets'][0] if len(t['onsets']) else np.inf
        for i in range((seq-1)*step,len(f),stride):
            now = f[i]
            if cross[i]!=0 or now>=first_cross:
                continue
            left = i-(seq-1)*step
            if f[i]-f[left] != i-left or np.any(cross[left:i+1]<0):
                continue
            positive = 0 < onset-now <= horizon
            end_frame = int(onset) if positive else now+horizon
            j = lookup.get(end_frame)
            if j is None or f[j]-now != j-i or np.any(cross[i:j+1]<0):
                continue
            arr = t['x'][np.arange(left,i+1,step)]
            if not np.isfinite(arr).all():
                continue
            xs.append(arr); ys.append(int(positive)); metadata.append((ti,i))
    if not xs:
        raise ValueError('No eligible observed windows')
    return np.stack(xs),np.array(ys,dtype='float32'),np.array(metadata)
