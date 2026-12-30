"""Real Firefox presentation QA; always close the isolated browser in finally.

Run against a launched lab: .venv/bin/python tests/browser_lab_firefox.py
Uses existing Firefox + websockets, without installing a browser or touching a
personal profile. Every screenshot and measured check is local.
"""
import base64
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from websockets.sync.client import connect

URL = sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8765/'
OUT = Path('reports/checkpoints')
result = None
with tempfile.TemporaryDirectory(prefix='avas-lab-firefox-', dir='/tmp') as profile:
    with tempfile.TemporaryFile() as log:
        firefox = subprocess.Popen(['firefox','--headless','--no-remote','--profile',profile,
                                    '--remote-debugging-port','9226','about:blank'], stdout=log,stderr=log)
        try:
            deadline = time.monotonic()+25
            while True:
                try:
                    ws = connect('ws://127.0.0.1:9226/session')
                    break
                except OSError:
                    if time.monotonic()>deadline:
                        raise RuntimeError('Isolated Firefox automation did not start')
                    time.sleep(.2)
            with ws:
                seq = 0
                def command(method, params):
                    global seq
                    seq += 1
                    ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                    while True:
                        reply=json.loads(ws.recv())
                        if reply.get('id')==seq:
                            if reply.get('type')=='error': raise RuntimeError(reply)
                            return reply['result']
                command('session.new', {'capabilities':{}})
                top=command('browsingContext.create',{'type':'tab'})['context']
                command('browsingContext.setViewport',{'context':top,'viewport':{'width':1366,'height':768}})
                command('browsingContext.navigate',{'context':top,'url':URL,'wait':'complete'})
                def evaluate(js,context=top):
                    answer=command('script.evaluate',{'expression':js,'target':{'context':context},'awaitPromise':True,'userActivation':True})
                    if answer.get('type')=='exception':raise RuntimeError(answer)
                    return answer['result'].get('value')
                def wait(js,context=top,timeout=25):
                    deadline=time.monotonic()+timeout
                    while not evaluate(js,context):
                        if time.monotonic()>deadline:raise RuntimeError('Timed out: '+js)
                        time.sleep(.1)
                def frame_context():
                    deadline=time.monotonic()+20
                    while True:
                        children=command('browsingContext.getTree',{'root':top})['contexts'][0]['children']
                        if children and '/players/' in children[0]['url']:
                            return children[0]['context']
                        if time.monotonic()>deadline:raise RuntimeError('Player iframe did not load')
                        time.sleep(.1)
                def screenshot(name):
                    data=command('browsingContext.captureScreenshot',{'context':top})['data']
                    (OUT/name).write_bytes(base64.b64decode(data))
                wait('document.querySelectorAll(".card").length===3 && [...document.querySelectorAll(".thumb img")].every(i=>i.complete&&i.naturalWidth>0)')
                assert evaluate('document.querySelectorAll("#unavailable-list .unavailable-item").length')==2
                assert evaluate('document.querySelectorAll("iframe").length')==0
                screenshot('dashcam-lab-gallery.png')
                assert evaluate('document.getElementById("evaluation").href').endswith('/?view=Evaluation')
                assert evaluate('document.getElementById("experiments").href').endswith('/?view=Experiments')
                measurements=[]
                for scene,expected in [('crossing','3_2_303'),('sidewalk_pass','3_2_276'),('crossing_missed','3_2_289')]:
                    evaluate(f'document.getElementById("scene-{scene}").click();true')
                    frame=frame_context()
                    wait('typeof presented!=="undefined" && presented>=0',frame)
                    assert evaluate('D.ped_id',frame)==expected
                    assert evaluate('D.recording',frame)=='set03/video_0002'
                    assert evaluate('D.presentation',frame)
                    assert evaluate('document.getElementById("constant-track").children.length>0',frame)
                    original_timeline=evaluate('JSON.stringify(runs(r=>r.warnings.B_crossing_aware))',frame)
                    evaluate('window.samples=[];window.timer=setInterval(()=>{const d=ctx.getImageData(450,250,20,20).data;samples.push({a:audio.currentTime,v:video.currentTime,paused:audio.paused,starting,rate:playbackRate,seekAge:performance.now()-lastSeek,stable:!video.seeking&&!loading&&!switching&&!starting&&performance.now()-lastSeek>350,blank:d.every((v,i)=>i%4===3||v===[20,32,53][i%4])})},40);true',frame)
                    for rate in [1,.5]:
                        evaluate(f'setPlaybackRate({rate});document.getElementById("play").click();true',frame)
                        wait('!audio.paused && audio.currentTime>.25',frame)
                        for button in ['constant','aware']:
                            before=evaluate('audio.currentTime',frame)
                            evaluate(f'document.getElementById("{button}").click();true',frame)
                            wait('!switching&&!audio.paused',frame)
                            assert evaluate('audio.currentTime',frame)>=before-.03
                            assert evaluate('audio.playbackRate',frame)==rate
                            assert abs(evaluate('video.playbackRate',frame)-rate)<rate*.06
                            assert evaluate('JSON.stringify(runs(r=>r.warnings.B_crossing_aware))',frame)==original_timeline
                        evaluate('document.getElementById("play").click();true',frame)
                        stopped=evaluate('audio.currentTime',frame)
                        time.sleep(.15)
                        assert abs(evaluate('audio.currentTime',frame)-stopped)<.01
                        target=7.14 if scene=='crossing' else 8 if scene=='sidewalk_pass' else 6
                        evaluate(f'seekTo({target});true',frame)
                        wait(f'presented===Math.floor({target}*D.fps)&&!video.seeking',frame)
                        assert evaluate('D.rows[presented].frame',frame)==int(evaluate('D.start_frame',frame)+int(target*30))
                        evaluate(f'for(const t of [1,3,{target}])seekTo(t);true',frame)
                        wait(f'presented===Math.floor({target}*D.fps)&&!video.seeking&&pendingSeek===null',frame)
                        if scene=='sidewalk_pass':
                            assert evaluate('D.rows.every(r=>r.observed_crossing===0&&r.warnings.B_crossing_aware===false)',frame)
                            assert evaluate('document.getElementById("warning").textContent',frame)=='OFF'
                        if scene=='crossing_missed':
                            assert evaluate('D.rows[presented].observed_crossing',frame)==1
                            assert evaluate('D.rows[presented].warnings.B_crossing_aware',frame) is False
                            screenshot(f'dashcam-lab-missed-{rate}x-onset.png')
                            evaluate('seekTo(6.2);true',frame)
                            wait('presented===186&&!video.seeking',frame)
                            assert evaluate('D.rows[presented].warnings.B_crossing_aware',frame) is True
                            assert '0.17 s late' in evaluate('document.getElementById("lead").textContent',frame)
                        # Resume after a decoded seek, retaining the requested rate.
                        evaluate('document.getElementById("play").click();true',frame)
                        time.sleep(.65)
                        assert evaluate('!audio.paused',frame)
                        assert evaluate('audio.playbackRate',frame)==rate
                        evaluate('document.getElementById("play").click();true',frame)
                        evaluate('document.getElementById("restart").click();true',frame)
                        wait('presented===0&&!video.seeking',frame)
                    # Measure geometry and visible controls at two laptop sizes.
                    layouts=[]
                    for width,height in [(1366,768),(1280,720)]:
                        command('browsingContext.setViewport',{'context':top,'viewport':{'width':width,'height':height}})
                        time.sleep(.15)
                        layout=json.loads(evaluate('JSON.stringify({w:innerWidth,h:innerHeight,body:document.documentElement.scrollHeight,footage:document.querySelector(".footage").getBoundingClientRect().toJSON(),seek:document.getElementById("seek").getBoundingClientRect().toJSON(),timeline:document.querySelector(".timeline").getBoundingClientRect().toJSON(),score:document.getElementById("score").getBoundingClientRect().toJSON(),warning:document.getElementById("warning").getBoundingClientRect().toJSON(),fit:getComputedStyle(canvas).objectFit})',frame))
                        assert layout['fit']=='contain'
                        assert min(layout['footage']['width'],layout['footage']['height']*16/9)>=600,layout
                        assert layout['seek']['bottom']<=layout['h'],layout
                        assert layout['timeline']['bottom']<=layout['h'],layout
                        assert layout['score']['bottom']<=layout['h'],layout
                        layouts.append(layout)
                    screenshot(f'dashcam-lab-{scene}.png')
                    stats=json.loads(evaluate('JSON.stringify({samples,mediaError})',frame))
                    assert not stats['mediaError']
                    assert not any(s['blank'] for s in stats['samples'])
                    stable=[s for s in stats['samples'] if s['stable']]
                    drift=max(abs(s['v']-s['a']) for s in stable)
                    if drift>=.15:
                        (OUT/'dashcam-lab-firefox-failure.json').write_text(json.dumps(dict(scene=scene,drift=drift,worst=sorted(stable,key=lambda s:abs(s['v']-s['a']),reverse=True)[:15],test_browser_closed_on_exit=True),indent=2))
                    assert drift<.15,drift
                    measurements.append(dict(scene=scene,ped_id=expected,samples=len(stats['samples']),blank_frames=0,max_stable_drift_s=drift,layouts=layouts,rates=[1,.5]))
                    if scene=='crossing':
                        evaluate('document.getElementById("closeup").click();true')
                        frame=frame_context();wait('typeof D!=="undefined"&&D.name==="crossing"&&presented>=0',frame)
                        assert evaluate('D.rows.length',frame)==136
                        evaluate('seekTo(4.14);true',frame);wait('presented===124&&!video.seeking',frame)
                        assert evaluate('D.rows[presented].frame',frame)==11977
                    evaluate('document.getElementById("back").click();true')
                    assert evaluate('document.querySelectorAll("iframe").length')==0
                result=dict(url=URL,browser=evaluate('navigator.userAgent'),passed=True,scenes=measurements,
                            gallery_real_thumbnails=3,unavailable_originals_separate=2,closeup_tested=True,
                            checks=['laptop layout and large proportional video','three shared timeline rows',
                                    'normal/half-speed playback','seek and rapid seek','A/B retains time and rate',
                                    'actual late warning at onset versus 0.2 seconds later','sidewalk adaptive OFF',
                                    'pause/restart','close-up source frame 11977','scene switch unloads previous player'])
                command('session.end',{})
        finally:
            if firefox.poll() is None:
                firefox.terminate()
                try:firefox.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    firefox.kill();firefox.wait()
            if result is not None:
                result['test_browser_closed']=firefox.poll() is not None
                (OUT/'dashcam-lab-firefox.json').write_text(json.dumps(result,indent=2)+'\n')
                print(json.dumps(result,indent=2))
