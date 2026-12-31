"""Verify qualitative substitutes and package the existing player for a local lab.

These selections do not enter model fitting, threshold selection or evaluation.
We require real source identity, contiguous observed annotations and full causal
scores in the forecast horizon before giving a scene an outcome label.
"""
import hashlib
import json
import pickle
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from src.crossing.benchmark import build_benchmark
from src.crossing.data import read_recording
from src.crossing.replay import audio_samples, component_html, find_video, wav_bytes
from src.crossing.scene import scene_rows, warning_episodes
from src.data.load_pie_annotations import parse_vehicle_obd_xml


def scene_outcome(bundle, horizon_s):
    """Measure the adaptive outcome independently of which audio is selected."""
    rows, fps = bundle['rows'], bundle['fps']
    onsets = [i for i in range(1, len(rows)) if rows[i-1]['observed_crossing'] == 0
              and rows[i]['observed_crossing'] == 1 and rows[i]['frame']-rows[i-1]['frame'] == 1]
    episodes = warning_episodes(rows, 'B_crossing_aware', fps)
    if not onsets:
        known = all(r['observed_crossing'] == 0 for r in rows)
        scored = all(r['probability'] is not None and r['warnings']['B_crossing_aware'] is not None for r in rows)
        off = all(r['warnings']['B_crossing_aware'] is False for r in rows)
        return dict(kind='non_crossing_no_warning' if known and scored and off else 'unconfirmed',
                    short='No crossing · adaptive warning OFF' if known and scored and off else 'Outcome unavailable',
                    detail='No crossing observed during this annotated track; adaptive warning stays OFF in this fully scored interval. This is not proof of safety.',
                    onset_s=None, adaptive_episodes=episodes)
    i = onsets[0]
    horizon = round(horizon_s*fps)
    before = rows[max(0, i-horizon):i]
    complete = len(before) == horizon and all(r['probability'] is not None and r['warnings']['B_crossing_aware'] is not None for r in before)
    hits = [j for j in range(max(0, i-horizon), i) if rows[j]['warnings']['B_crossing_aware'] is True]
    after = next((j for j in range(i, len(rows)) if rows[j]['warnings']['B_crossing_aware'] is True), None)
    continuous = next((e for e in episodes if e['start_s'] <= i/fps < e['end_s']), None)
    if not complete:
        kind, short = 'unconfirmed', 'Forecast horizon unavailable'
    elif hits:
        kind = 'advance_warning'
        lead = i/fps-continuous['start_s'] if continuous else (i-hits[-1])/fps
        short = f'{lead:.2f} s warning lead into crossing' if continuous else 'Advance warning · OFF at onset'
    else:
        kind = 'missed_advance_warning'
        short = f'Missed advance warning · {(after-i)/fps:.2f} s late' if after is not None else 'Crossing missed · no warning in clip'
    return dict(kind=kind, short=short, onset_s=i/fps, onset_frame=rows[i]['frame'],
                fully_scored_horizon=complete, first_post_warning_s=after/fps if after is not None else None,
                late_s=(after-i)/fps if after is not None and not hits else None,
                detail='Advance-warning outcome uses the saved threshold in the last forecast-horizon second before observed onset. Earlier bursts and post-onset output are shown without smoothing.',
                adaptive_episodes=episodes)


def verify_source(cfg, recording):
    """Match the source to the official file already verified locally and its XML."""
    source = find_video(recording, cfg)
    if source is None:
        raise FileNotFoundError(recording)
    set_id, video_id = recording.split('/')
    xml = Path(cfg['data']['pie_annotations_dir'])/set_id/f'{video_id}_annt.xml'
    task = ET.parse(xml).getroot().find('meta/task')
    if task.findtext('name') != f'{set_id}_{video_id}':
        raise ValueError('Annotation source ID mismatch')
    stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                                '-show_entries', 'stream=width,height,nb_frames,avg_frame_rate',
                                                '-of', 'json', str(source)]))['streams'][0]
    if int(stream['nb_frames']) != int(task.findtext('size')):
        raise ValueError('Source/annotation frame count mismatch')
    a, b = map(int, stream['avg_frame_rate'].split('/'))
    if a/b != cfg['data']['fps'] or stream['width'] != cfg['data']['image_width'] or stream['height'] != cfg['data']['image_height']:
        raise ValueError('Source frame clock or geometry mismatch')
    with source.open('rb') as video_file:
        digest = hashlib.file_digest(video_file, 'sha256').hexdigest()
    # The complete downloaded official set03/video_0002 was verified in the earlier
    # replay task. A filename or a playable MP4 header alone is not identity proof.
    evidence = Path('reports/checkpoints/crossing-video-verification.json')
    previous = json.loads(evidence.read_text())
    if recording != 'set03/video_0002' or digest != previous['source_sha256']:
        raise ValueError('Source does not match the previously verified official download')
    return dict(recording=recording, path=str(source), sha256=digest,
                bytes=source.stat().st_size, annotation_task=task.findtext('name'), stream=stream)


def build_substitute(settings, cfg, tracks, source_evidence):
    out = Path(cfg['crossing']['output_dir'])/'replays'
    selected = next(t for t in tracks if t['recording'] == settings['recording'] and t['ped_id'] == settings['ped_id'])
    others = [t for t in tracks if t['recording'] == settings['recording']]
    set_id, video_id = settings['recording'].split('/')
    xml = Path(cfg['data']['pie_annotations_dir'])/set_id/f'{video_id}_annt.xml'
    # Re-read raw observations to ensure the cached track still belongs to these XMLs.
    original = next(t for t in read_recording(xml, cfg) if t['ped_id'] == selected['ped_id'])
    for field in ('frames', 'cross', 'boxes', 'x', 'onsets'):
        np.testing.assert_array_equal(original[field], selected[field])
    obd = parse_vehicle_obd_xml(xml.with_name(f'{video_id}_obd.xml'))
    start, stop = settings['start_frame'], settings['stop_frame']
    rows, threshold = scene_rows(selected, others, cfg, start, stop, obd)
    if not all(r['track_available'] and r['prediction_available'] for r in rows):
        raise ValueError('Substitute interval must be fully observed and scored')
    bundle = dict(name=settings['bundle'], recording=selected['recording'], ped_id=selected['ped_id'],
                  fps=cfg['data']['fps'], start_frame=start, end_frame=stop-1,
                  source_width=cfg['data']['image_width'], source_height=cfg['data']['image_height'],
                  threshold=threshold, status='real_video', video_source=source_evidence['path'], rows=rows,
                  playback_rates=cfg['crossing']['replay_scene']['playback_rates'],
                  jump_before_s=cfg['crossing']['replay_scene']['jump_before_s'],
                  selection=f"Qualitative substitute for {settings['scene']}, selected only after inspecting the verified set03/video_0002 footage, annotations and unchanged model outputs. Not an evaluation sample.")
    outcome = scene_outcome(bundle, cfg['crossing']['horizon_s'])
    if outcome['kind'] != settings['expected']:
        raise ValueError(f"Refusing mislabeled substitute: {outcome}")
    if settings['expected'] == 'non_crossing_no_warning' and not np.all(selected['cross'] == 0):
        raise ValueError('Sidewalk substitute crosses elsewhere in the annotated track')
    bundle['lab_outcome'] = outcome
    if outcome['onset_s'] is not None:
        bundle['onset_time_s'], bundle['onset_frame'] = outcome['onset_s'], outcome['onset_frame']
    bundle['video'] = f"{settings['bundle']}.mp4"
    target = out/bundle['video']
    metadata = out/f"{bundle['name']}.json"
    previous = json.loads(metadata.read_text()) if metadata.exists() else {}
    same_interval = all(previous.get(key) == bundle[key] for key in
                        ('recording', 'ped_id', 'start_frame', 'end_frame', 'fps'))
    clip_hash = None
    if target.exists():
        with target.open('rb') as clip_file:
            clip_hash = hashlib.file_digest(clip_file, 'sha256').hexdigest()
    # Never overwrite the already tested Crossing or close-up media.
    if not (same_interval and clip_hash == previous.get('video_sha256') and clip_hash is not None):
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-threads', str(cfg['crossing']['cpu_threads']),
                        '-ss', str(start/bundle['fps']), '-i', source_evidence['path'],
                        '-frames:v', str(len(rows)), '-an', '-vf', 'scale=960:-2', '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)], check=True)
    with target.open('rb') as clip_file:
        bundle['video_sha256'] = hashlib.file_digest(clip_file, 'sha256').hexdigest()
    stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                                '-show_entries', 'stream=nb_frames,avg_frame_rate',
                                                '-of', 'json', str(target)]))['streams'][0]
    if int(stream['nb_frames']) != len(rows):
        raise ValueError('Exported substitute does not match the annotation clock')
    audio = {}
    for mode in rows[0]['warnings']:
        active = np.array([r['warnings'][mode] is True for r in rows])
        pars = np.array([cfg['crossing']['constant_audio'] if mode == 'A_constant' else r['avas_parameters'] for r in rows])
        path = out/f"{settings['bundle']}_{mode}.wav"
        path.write_bytes(wav_bytes(audio_samples(pars, active, cfg), cfg['demo']['tone']['sample_rate']))
        audio[mode] = path.name
    bundle['audio'] = audio
    (out/f"{bundle['name']}.json").write_text(json.dumps(bundle, allow_nan=False))
    return bundle


def build_lab(cfg):
    c, settings = cfg['crossing'], cfg['crossing']['dashcam_lab']
    torch.set_num_threads(c['cpu_threads'])
    output = Path(settings['output_dir'])
    (output/'players').mkdir(parents=True, exist_ok=True)
    (output/'thumbnails').mkdir(exist_ok=True)
    replays = Path(c['output_dir'])/'replays'
    tracks = pickle.loads((Path(c['output_dir'])/'tracks.pkl').read_bytes())['test']
    evidence = verify_source(cfg, c['replay_scene']['recording'])
    crossing = json.loads((replays/'crossing_scene.json').read_text())
    closeup = json.loads((replays/'crossing.json').read_text())
    crossing['lab_outcome'] = scene_outcome(crossing, c['horizon_s'])
    closeup['lab_outcome'] = scene_outcome(closeup, c['horizon_s'])
    bundles = {'crossing': crossing}
    thumbnails = {'crossing': crossing['onset_time_s']+1}
    for selection in settings['substitutes']:
        bundles[selection['scene']] = build_substitute(selection, cfg, tracks, evidence)
        thumbnails[selection['scene']] = selection['thumbnail_s']
    catalog = []
    names = {'crossing': 'Crossing', 'sidewalk_pass': 'Sidewalk Pass', 'crossing_missed': 'Crossing Missed'}
    for scene in names:
        bundle = bundles[scene]
        player = output/'players'/f'{scene}.html'
        presentation_bundle = {**bundle, 'forecast_horizon_s': c['horizon_s']}
        player.write_text(component_html(presentation_bundle, replays, presentation=True))
        thumb = output/'thumbnails'/f'{scene}.jpg'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-threads', str(c['cpu_threads']),
                        '-ss', str(thumbnails[scene]), '-i', str(replays/bundle['video']),
                        '-frames:v', '1', '-vf', 'scale=640:-2', str(thumb)], check=True)
        catalog.append(dict(id=scene, title=names[scene], player=f'players/{scene}.html',
                            thumbnail=f'thumbnails/{scene}.jpg', duration_s=len(bundle['rows'])/bundle['fps'],
                            recording=bundle['recording'], ped_id=bundle['ped_id'],
                            frames=[bundle['rows'][0]['frame'], bundle['rows'][-1]['frame']],
                            substitute=scene != 'crossing', outcome=bundle['lab_outcome']))
    closeup_bundle = {**closeup, 'forecast_horizon_s': c['horizon_s']}
    (output/'players'/'crossing_closeup.html').write_text(component_html(closeup_bundle, replays, presentation=True))
    catalog[0]['closeup'] = 'players/crossing_closeup.html'
    unavailable = []
    downloads = []
    for name, recording in [('sidewalk_pass', 'set03/video_0010'), ('crossing_missed', 'set03/video_0001')]:
        video_id = recording.split('/')[1]
        download = Path.home()/'Downloads'/f'{video_id}.mp4'
        parts = [dict(name=p.name, bytes=p.stat().st_size) for p in sorted(download.parent.glob(f'{video_id}*.part'))]
        info = dict(recording=recording, download=str(download), bytes=download.stat().st_size if download.exists() else None, partial_files=parts)
        downloads.append(info)
        unavailable.append(dict(title=f'Original {names[name]}', recording=recording,
                                reason=f"Matching original footage has not been verified locally. Downloads file: {info['bytes']} bytes; {len(parts)} partial file(s). Verified video_0002 substitute is playable above."))
    data = dict(scenes=catalog, unavailable=unavailable,
                streamlit=f"http://{settings['host']}:{settings['streamlit_port']}")
    (output/'catalog.json').write_text(json.dumps(data, indent=2))
    (output/'index.html').write_text(Path('src/crossing/lab.html').read_text())
    build_benchmark(cfg, output)
    report = dict(source_identity=evidence, scenes=catalog, downloads=downloads,
                  qualitative_only=True, thresholds_and_evaluation_unchanged=True)
    Path('reports/checkpoints/dashcam-lab-data.json').write_text(json.dumps(report, indent=2))
    return output
