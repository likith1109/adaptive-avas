"""Firefox BiDi check of the long scene at both speeds (local browser only).

Create /tmp/avas-scene-firefox-profile, then start:
firefox --headless --no-remote --profile /tmp/avas-scene-firefox-profile --remote-debugging-port 9224 about:blank
Use a fresh isolated browser/session. Requires the existing websockets package.
Run: .venv/bin/python tests/browser_firefox.py http://127.0.0.1:8503
"""
import json
import sys
import time
from pathlib import Path
from websockets.sync.client import connect

url = sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8503'
with connect('ws://127.0.0.1:9224/session') as ws:
    seq = 0
    def command(method, params):
        global seq
        seq += 1
        ws.send(json.dumps(dict(id=seq,method=method,params=params)))
        while True:
            result = json.loads(ws.recv())
            if result.get('id') == seq:
                if result.get('type') == 'error':
                    raise RuntimeError(result)
                return result['result']
    command('session.new', {'capabilities':{}})
    top = command('browsingContext.create', {'type':'tab'})['context']
    command('browsingContext.setViewport', {'context':top,'viewport':{'width':1366,'height':768}})
    command('browsingContext.navigate', {'context':top,'url':url,'wait':'complete'})
    deadline = time.monotonic()+45
    while True:
        children = command('browsingContext.getTree', {'root':top})['contexts'][0]['children']
        if children:
            frame = children[0]['context']
            break
        if time.monotonic()>deadline:
            raise RuntimeError('App iframe unavailable')
        time.sleep(.2)
    def evaluate(js):
        result = command('script.evaluate', {'expression':js,'target':{'context':frame},
                                            'awaitPromise':True,'userActivation':True})
        if result.get('type') == 'exception':
            raise RuntimeError(result)
        return result['result'].get('value')
    def wait(js, timeout=30):
        deadline = time.monotonic()+timeout
        while not evaluate(js):
            if time.monotonic()>deadline:
                raise RuntimeError('Timed out: '+js)
            time.sleep(.1)
    wait('typeof presented!=="undefined" && presented>=0')
    assert evaluate('D.name') == 'crossing_scene'
    assert evaluate('duration') == 14
    evaluate('''window.samples=[];window.timer=setInterval(()=>{
      const d=ctx.getImageData(450,250,20,20).data;
      samples.push({rate:playbackRate,time:audio.currentTime,presented,
        drift:video.currentTime-audio.currentTime,
        stable:!video.seeking&&!loading&&!switching&&performance.now()-lastSeek>350,
        blank:d.every((v,i)=>i%4===3||v===[20,32,53][i%4])})},40);true''')
    checks = []
    for rate in [1, .5]:
        evaluate(f"setPlaybackRate({rate});document.getElementById('play').click();true")
        time.sleep(1.4)
        assert evaluate('!audio.paused && audio.currentTime>0.4')
        for button in ['constant','aware']:
            before = evaluate('audio.currentTime')
            evaluate(f"document.getElementById('{button}').click();true")
            wait('!switching && !audio.paused')
            assert evaluate('audio.currentTime') >= before-.03
            assert evaluate('audio.playbackRate') == rate
            assert abs(evaluate('video.playbackRate')-rate) < rate*.06
        evaluate("document.getElementById('play').click();true")
        paused = evaluate('audio.currentTime')
        time.sleep(.15)
        assert abs(evaluate('audio.currentTime')-paused)<.01
        evaluate('seekTo(7.14);true')
        wait('presented===214 && !video.seeking')
        assert evaluate('D.rows[presented].frame') == 11977
        evaluate('for(const t of [1,13,2,7.14])seekTo(t);true')
        wait('presented===214 && !video.seeking && pendingSeek===null')
        evaluate("document.getElementById('jump').click();true")
        wait('presented===120 && !video.seeking')
        assert abs(evaluate('audio.currentTime')-4)<.001
        evaluate("document.getElementById('play').click();true")
        wait('audio.ended && video.paused')
        evaluate("document.getElementById('restart').click();true")
        wait('presented===0 && !video.seeking')
        checks.append({'rate':rate,'pause':True,'seek_source_frame':11977,'jump_scene_time_s':4,
                       'A_B_retains_time_and_rate':True,'played_through_onset_to_end':True,'restart':True})
    stats = json.loads(evaluate('JSON.stringify({samples,mediaError})'))
    assert not stats['mediaError']
    assert not any(sample['blank'] for sample in stats['samples'])
    drift = max(abs(s['drift']) for s in stats['samples'] if s['stable'])
    assert drift<.15, drift
    result = dict(browser=evaluate('navigator.userAgent'),url=url,passed=True,rates=checks,
                  samples=len(stats['samples']),blank_frames=0,max_stable_media_drift_s=drift)
    Path('reports/checkpoints/crossing-scene-firefox.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    # End the isolated automation session; no personal browser is touched.
    command('session.end', {})
