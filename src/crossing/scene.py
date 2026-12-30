"""Build an explicitly selected qualitative scene without training or evaluation.

Infer on the complete causal track first, then select display frames. Footage may
extend beyond a track: missing annotations and predictions remain null, never
interpolated, and unavailable adaptive audio is silent (not a predicted OFF).
"""
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.crossing.replay import audio_samples, component_html, find_video, predict_track, wav_bytes
from src.data.load_pie_annotations import load_config, parse_vehicle_obd_xml
from src.demo.runtime import load_lstm_artifact, load_mlp_artifact, run_models


SELECTION = ('Qualitative demo only, selected after inspecting all six crossing-labeled '
             'tracks in set03/video_0002, including the four with consecutive observed onsets. Pedestrian 3_2_303 is clearly visible waiting '
             'on the right and crossing in front of the vehicle, with ample annotated '
             'context and contrasting warning episodes. Not a random evaluation example.')


def scene_rows(track, others, cfg, start, stop, obd):
    """Return every source frame in [start, stop), including unannotated footage."""
    modeldir = Path(cfg['models']['models_dir'])
    mlp = load_mlp_artifact(modeldir, cfg['models']['feature_columns'], cfg['models']['regression_target_columns'])
    lstm = load_lstm_artifact(modeldir, len(cfg['models']['feature_columns']), len(cfg['models']['regression_target_columns']))
    # Both networks receive precisely the same preceding history as the short replay.
    p, threshold = predict_track(track, cfg)
    distance, speed = track['x'][:, 7], track['x'][:, 6]
    relative = np.where(track['ttc_raw'] < cfg['data']['max_ttc_s'],
                        distance / np.maximum(track['ttc_raw'], 0.01), 0)
    history = np.nan_to_num(np.column_stack([speed, distance, relative, track['ttc_raw']]), nan=0)
    parameters = run_models(list(history), mlp, lstm)['lstm_reg']
    training = json.loads((Path(cfg['crossing']['report_dir']) / 'training.json').read_text())
    limits = {key: training['selected'][key]['validation']['threshold'] for key in ('raw_ttc', 'smoothed_ttc')}
    boxes = {}
    for other in others:
        for frame, box in zip(other['frames'], other['boxes']):
            if start <= frame < stop:
                boxes.setdefault(int(frame), []).append(dict(ped_id=other['ped_id'], box=box.tolist()))
    lookup = {int(frame): i for i, frame in enumerate(track['frames'])}
    def finite(value):
        return float(value) if value is not None and np.isfinite(value) else None
    rows = []
    for frame in range(start, stop):
        i = lookup.get(frame)
        available = i is not None
        probability = finite(p[i]) if available else None
        par = parameters[i].tolist() if available and np.isfinite(parameters[i]).all() else None
        raw = finite(track['ttc_raw'][i]) if available else None
        smooth = finite(track['ttc_smooth'][i]) if available else None
        rows.append(dict(frame=frame, time_s=(frame-start)/cfg['data']['fps'],
                         track_available=available, prediction_available=probability is not None and par is not None,
                         ego_speed_kmh=finite(obd.get(frame, {}).get('OBD_speed')),
                         distance_m=finite(distance[i]) if available else None,
                         ttc_raw_s=raw, ttc_smooth_s=smooth, probability=probability,
                         observed_crossing=int(track['cross'][i]) if available and track['cross'][i] >= 0 else None,
                         boxes=boxes.get(frame, []), avas_parameters=par,
                         warnings=dict(A_constant=True,
                                       B_crossing_aware=bool(probability >= threshold) if probability is not None and par is not None else None,
                                       raw_ttc=bool(raw <= limits['raw_ttc']) if raw is not None and par is not None else None,
                                       smoothed_ttc=bool(smooth <= limits['smoothed_ttc']) if smooth is not None and par is not None else None)))
    return rows, threshold


def warning_episodes(rows, mode, fps):
    """End times are exclusive; retain every one-frame OFF or unavailable gap."""
    episodes, start = [], None
    for i in range(len(rows) + 1):
        active = i < len(rows) and rows[i]['warnings'][mode] is True
        if active and start is None:
            start = i
        if not active and start is not None:
            episodes.append(dict(start_s=start/fps, end_s=i/fps,
                                 start_frame=rows[start]['frame'], end_frame=rows[i-1]['frame']))
            start = None
    return episodes


def build_scene(cfg):
    c, fps = cfg['crossing'], cfg['data']['fps']
    settings = c['replay_scene']
    torch.set_num_threads(c['cpu_threads'])
    tracks = pickle.loads((Path(c['output_dir']) / 'tracks.pkl').read_bytes())['test']
    others = [t for t in tracks if t['recording'] == settings['recording']]
    track = next(t for t in others if t['ped_id'] == settings['ped_id'])
    onset = settings['onset_frame']
    if onset not in track['onsets']:
        raise ValueError('Configured frame is not an observed consecutive 0→1 transition')
    source = find_video(settings['recording'], cfg)
    if source is None:
        raise FileNotFoundError(f"Missing scene source: {settings['recording']}")
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                               '-show_entries', 'stream=nb_frames,avg_frame_rate', '-of', 'json', str(source)]))['streams'][0]
    numerator, denominator = map(int, probe['avg_frame_rate'].split('/'))
    if numerator / denominator != fps:
        raise ValueError('Source fps must match the annotation clock')
    start = max(0, onset-round(settings['context_s']*fps))
    stop = min(int(probe['nb_frames']), onset+round(settings['after_s']*fps))
    set_id, video_id = settings['recording'].split('/')
    obd = parse_vehicle_obd_xml(Path(cfg['data']['pie_annotations_dir'])/set_id/f'{video_id}_obd.xml')
    rows, threshold = scene_rows(track, others, cfg, start, stop, obd)
    out = Path(c['output_dir']) / 'replays'
    out.mkdir(parents=True, exist_ok=True)
    name = settings['name']
    video = f'{name}.mp4'
    # Accurate input seeking decodes from the preceding keyframe. Count output frames
    # explicitly so the inclusive last display frame is stop - 1.
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-threads', str(c['cpu_threads']),
                    '-ss', str(start/fps), '-i', str(source), '-frames:v', str(len(rows)),
                    '-an', '-vf', 'scale=960:-2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(out/video)], check=True)
    audio = {}
    for mode in rows[0]['warnings']:
        active = np.array([r['warnings'][mode] is True for r in rows])
        pars = np.array([c['constant_audio'] if mode == 'A_constant' or r['avas_parameters'] is None
                         else r['avas_parameters'] for r in rows])
        path = out / f'{name}_{mode}.wav'
        path.write_bytes(wav_bytes(audio_samples(pars, active, cfg), cfg['demo']['tone']['sample_rate']))
        audio[mode] = path.name
    bundle = dict(name=name, display_label=f'Crossing scene · {len(rows)/fps:g} s', selection=SELECTION,
                  recording=settings['recording'], ped_id=track['ped_id'], fps=fps, start_frame=start, end_frame=stop-1,
                  onset_frame=onset, onset_time_s=(onset-start)/fps,
                  source_width=cfg['data']['image_width'], source_height=cfg['data']['image_height'],
                  threshold=threshold, video=video, video_source=str(source), status='real_video', audio=audio, rows=rows,
                  playback_rates=settings['playback_rates'], jump_before_s=settings['jump_before_s'],
                  unavailable_policy='Outside the annotated track or causal warm-up: scores/warnings unavailable, no target box extrapolation. Adaptive/diagnostic audio is silent there, not a predicted OFF.')
    (out / f'{name}.json').write_text(json.dumps(bundle, allow_nan=False))
    (out / f'{name}.html').write_text(component_html(bundle, out))
    manifest = json.loads((out / 'manifest.json').read_text())
    entry = {key: bundle[key] for key in ('name', 'display_label', 'recording', 'ped_id', 'start_frame', 'status', 'video_source')}
    manifest = [entry] + [m for m in manifest if m['name'] != name]
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (Path('reports/checkpoints') / '03-replay.json').write_text(json.dumps(manifest, indent=2))
    timing = dict(recording=track['recording'], ped_id=track['ped_id'], source_frames_inclusive=[start, stop-1],
                  duration_s=len(rows)/fps, onset_frame=onset, onset_s=(onset-start)/fps, threshold=threshold,
                  track_frames_inclusive=[int(track['frames'][0]), int(track['frames'][-1])],
                  unavailable_frames=sum(not r['prediction_available'] for r in rows),
                  warning_episodes={mode: warning_episodes(rows, mode, fps) for mode in audio}, selection=SELECTION)
    (Path('reports/checkpoints') / 'crossing-scene-timing.json').write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))
    return bundle


if __name__ == '__main__':
    build_scene(load_config())
