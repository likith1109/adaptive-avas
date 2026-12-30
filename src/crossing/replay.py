"""Build audited replay bundles using one frame clock for telemetry and warning audio."""
import base64
import io
import json
import pickle
import subprocess
import wave
from pathlib import Path
import numpy as np
import torch
from src.crossing.train import CrossingNet, probability
from src.demo.runtime import load_lstm_artifact, load_mlp_artifact, run_models
from src.demo.audio import volume_db_to_amplitude
from src.data.load_pie_annotations import load_config


def load_crossing(cfg,kind='lstm'):
    ck=torch.load(Path(cfg['crossing']['models_dir'])/f'{kind}.pt',map_location='cpu',weights_only=False)
    net=CrossingNet(kind,len(ck['features']),ck['hidden']); net.load_state_dict(ck['state_dict']); net.eval()
    return net,ck


def predict_track(t,cfg):
    c=cfg['crossing']; model,ck=load_crossing(cfg)
    x=((t['x']-np.array(ck['mean']))/np.array(ck['scale'])).astype('float32')
    seq,step=c['sequence_length'],c['sample_step_frames']
    result=np.full(len(x),np.nan); arr=[]; indices=[]
    for i in range((seq-1)*step,len(x)):
        left=i-(seq-1)*step
        if t['frames'][i]-t['frames'][left]!=i-left or not np.isfinite(x[left:i+1]).all():
            continue
        arr.append(x[np.arange(left,i+1,step)]); indices.append(i)
    if arr:
        result[indices]=probability(model,np.stack(arr))
    return result,ck['threshold']


def audio_samples(parameters,active,cfg):
    """Continuous phase and sample-exact frame boundaries prevent per-frame tone resets."""
    tone=cfg['demo']['tone']; sr=tone['sample_rate']; fps=cfg['data']['fps']
    n=round(len(active)*sr/fps); frame=np.minimum((np.arange(n)*fps//sr).astype(int),len(active)-1)
    par=np.array(parameters)[frame]
    pitch=np.clip(par[:,1],*tone['pitch_clip_hz'])
    phase=np.cumsum(pitch/sr)
    beep_phase=np.cumsum(np.maximum(par[:,2],1)/sr)
    wave_data=np.zeros(n); weights=tone['harmonic_weights']
    for k,weight in enumerate(weights,1):
        wave_data+=weight*np.sin(2*np.pi*k*phase)*(k*pitch<sr/2)
    wave_data/=sum(weights)
    amplitude=np.array([volume_db_to_amplitude(v,tone) for v in parameters[:,0]])[frame]
    gate=(beep_phase%1<tone['beep_duty_cycle'])*np.asarray(active)[frame]
    fade=max(1,round(sr*tone['fade_ms']/1000))
    gate=np.convolve(gate.astype(float),np.ones(fade)/fade,mode='same')
    return np.clip(wave_data*amplitude*gate,-1,1).astype('float32')


def wav_bytes(samples,sr):
    buf=io.BytesIO()
    with wave.open(buf,'wb') as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(sr)
        out.writeframes((samples*32767).astype('<i2').tobytes())
    return buf.getvalue()


def find_video(recording,cfg):
    root=Path(cfg['crossing']['video_dir']); set_id,video=recording.split('/')
    for suffix in ('.mp4','.avi','.mov','.webm'):
        for p in (root/set_id/(video+suffix),root/(set_id+'_'+video+suffix)):
            if p.exists():
                return p
    return None


def build(cfg):
    c=cfg['crossing']; torch.set_num_threads(c['cpu_threads'])
    tracks=pickle.loads((Path(c['output_dir'])/'tracks.pkl').read_bytes())['test']
    fps=cfg['data']['fps']; context=round(c['replay_context_s']*fps); after=round(c['replay_after_s']*fps)
    crossing=[t for t in tracks if len(t['onsets']) and t['onsets'][0]-t['frames'][0]>=context and t['frames'][-1]-t['onsets'][0]>=after]
    sidewalk=[t for t in tracks if np.all(t['cross']==0) and len(t['frames'])>=context+after]
    if not crossing or not sidewalk:
        raise ValueError('No fully observed crossing and sidewalk examples')
    # Demonstration examples are illustrative, never used for tuning.
    hit=None; miss=None
    for candidate in crossing:
        probabilities,cutoff=predict_track(candidate,cfg)
        onset=candidate['onsets'][0]
        before=(candidate['frames']<onset)&(candidate['frames']>=onset-round(c['horizon_s']*fps))
        if np.any(probabilities[before]>=cutoff):
            if hit is None: hit=candidate
        elif miss is None:
            miss=candidate
        if hit is not None and miss is not None: break
    if hit is None: raise ValueError('No detected crossing example for demonstration')
    chosen=[('crossing',hit),('sidewalk_pass',min(sidewalk,key=lambda t:float(np.nanmin(t['ttc_smooth']))))]
    if miss is not None: chosen.append(('crossing_missed',miss))
    modeldir=Path(cfg['models']['models_dir'])
    mlp=load_mlp_artifact(modeldir,cfg['models']['feature_columns'],cfg['models']['regression_target_columns'])
    lstm=load_lstm_artifact(modeldir,len(cfg['models']['feature_columns']),len(cfg['models']['regression_target_columns']))
    training=json.loads((Path(c['report_dir'])/'training.json').read_text())
    out=Path(c['output_dir'])/'replays'; out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,t in chosen:
        anchor=int(t['onsets'][0]) if name.startswith('crossing') else int(t['frames'][min(context,len(t['frames'])//2)])
        start=max(int(t['frames'][0]),anchor-context); end=min(int(t['frames'][-1]),anchor+after)
        # Use full preceding track context for both LSTMs before slicing to displayed clip.
        p,threshold=predict_track(t,cfg)
        distance=t['x'][:,7]; speed=t['x'][:,6]
        relative=np.where(t['ttc_raw']<cfg['data']['max_ttc_s'],distance/np.maximum(t['ttc_raw'],0.01),0)
        history=np.column_stack([speed,distance,relative,t['ttc_raw']])
        history=np.nan_to_num(history,nan=0)
        existing=run_models(list(history),mlp,lstm)['lstm_reg']
        indices=np.flatnonzero((t['frames']>=start)&(t['frames']<=end))
        if len(indices)!=end-start+1:
            raise ValueError('Replay requires contiguous source frames')
        raw=t['ttc_raw'][indices]<=training['selected']['raw_ttc']['validation']['threshold']
        smooth=t['ttc_smooth'][indices]<=training['selected']['smoothed_ttc']['validation']['threshold']
        aware=(p[indices]>=threshold)
        modes={'A_constant':np.ones(len(indices),dtype=bool),'B_crossing_aware':aware,'raw_ttc':raw,'smoothed_ttc':smooth}
        audio={}
        for mode,active in modes.items():
            parameters=np.tile(c['constant_audio'],(len(indices),1)) if mode=='A_constant' else existing[indices]
            samples=audio_samples(parameters,active,cfg)
            path=out/f'{name}_{mode}.wav'; path.write_bytes(wav_bytes(samples,cfg['demo']['tone']['sample_rate']))
            audio[mode]=path.name
        source=find_video(t['recording'],cfg); video=None
        if source:
            video=f'{name}.mp4'
            subprocess.run(['ffmpeg','-y','-v','error','-i',str(source),'-ss',str(start/fps),'-t',str(len(indices)/fps),
                            '-an','-vf','scale=960:-2','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/video)],check=True)
        rows=[]
        others=[o for o in tracks if o['recording']==t['recording']]
        box_index={}
        for other in others:
            for j,f in enumerate(other['frames']):
                if start<=f<=end:
                    box_index.setdefault(int(f),[]).append(dict(ped_id=other['ped_id'],box=other['boxes'][j].tolist()))
        for k,i in enumerate(indices):
            rows.append(dict(frame=int(t['frames'][i]),time_s=k/fps,ego_speed_kmh=float(speed[i]),
                             distance_m=float(distance[i]),ttc_raw_s=float(t['ttc_raw'][i]),ttc_smooth_s=float(t['ttc_smooth'][i]),
                             probability=float(p[i]) if np.isfinite(p[i]) else None,observed_crossing=int(t['cross'][i]),
                             boxes=box_index.get(int(t['frames'][i]),[]),
                             warnings={mode:bool(active[k]) for mode,active in modes.items()},
                             avas_parameters=existing[i].tolist()))
        bundle=dict(name=name,selection='First detected/missed observed crossing with full context; sidewalk uses minimum smoothed TTC. Illustrative selection only.',recording=t['recording'],ped_id=t['ped_id'],fps=fps,start_frame=start,
                    source_width=cfg['data']['image_width'],source_height=cfg['data']['image_height'],
                    threshold=threshold,video=video,video_source=str(source) if source else None,
                    status='real_video' if source else 'annotation_only_missing_video',audio=audio,rows=rows)
        (out/f'{name}.json').write_text(json.dumps(bundle,allow_nan=False))
        manifest.append({key:bundle[key] for key in ('name','recording','ped_id','start_frame','status','video_source')})
    for entry in manifest:
        bundle=json.loads((out/f"{entry['name']}.json").read_text())
        (out/f"{entry['name']}.html").write_text(component_html(bundle,out))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    Path('reports/checkpoints/03-replay.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    # Preserve the qualitative long-scene entry when rebuilding the replay collection.
    settings=c.get('replay_scene')
    if settings and find_video(settings['recording'],cfg):
        from src.crossing.scene import build_scene
        build_scene(cfg)


def component_html(bundle,directory,presentation=False):
    """Single HTMLAudioElement is master clock; seek/pause/A-B share one cursor."""
    payload={**bundle,'presentation':presentation,'audio_data':{mode:'data:audio/wav;base64,'+base64.b64encode((directory/file).read_bytes()).decode()
                                  for mode,file in bundle['audio'].items()}}
    if bundle['video']:
        payload['video_data']='data:video/mp4;base64,'+base64.b64encode((directory/bundle['video']).read_bytes()).decode()
    template=Path('src/crossing/player.html').read_text()
    if presentation:
        template=template.replace('</style>',Path('src/crossing/lab_player.css').read_text()+'\n</style>')
        template=template.replace('title="Restart replay">↺</button>', 'title="Restart replay">Restart</button>')
    return template.replace('__PAYLOAD__',json.dumps(payload).replace('</','<\\/'))

if __name__=='__main__':
    build(load_config())
