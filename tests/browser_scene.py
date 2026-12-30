"""Exercise the qualitative long scene with real Chrome media at both speeds."""
import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8503'
out = Path('reports/checkpoints')
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True, args=['--no-sandbox'])
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(url)
    page.frame_locator('iframe').locator('#scene').wait_for(timeout=45000)
    f = next(f for f in page.frames if f.locator('#scene').count())
    f.wait_for_function('presented >= 0')
    assert f.evaluate('D.name') == 'crossing_scene'
    assert f.evaluate('duration') == 14
    assert f.evaluate('onset') == 6
    assert '0.63' in f.locator('#lead').inner_text()
    f.evaluate('''() => {
      window.samples=[];
      window.timer=setInterval(()=>{
        const d=ctx.getImageData(450,250,20,20).data;
        samples.push({time:audio.currentTime,presented,rate:playbackRate,
          drift:video.currentTime-audio.currentTime,
          imageDrift:presented/D.fps-audio.currentTime,
          stable:!video.seeking&&!loading&&!switching&&performance.now()-lastSeek>350,
          blank:d.every((v,i)=>i%4===3||v===[20,32,53][i%4])});
      },30);
    }''')
    measurements = []
    for rate in ['1', '0.5']:
        if f.evaluate('!audio.paused'):
            f.locator('#play').click()
        f.locator('#restart').click()
        f.wait_for_function('presented===0 && !video.seeking')
        f.locator('#rate').select_option(rate)
        assert f.evaluate('audio.playbackRate') == float(rate)
        f.locator('#play').click()
        start = f.evaluate('({time:audio.currentTime,wall:performance.now()})')
        page.wait_for_timeout(1400)
        end = f.evaluate('({time:audio.currentTime,wall:performance.now()})')
        slope = (end['time']-start['time'])/((end['wall']-start['wall'])/1000)
        assert abs(slope-float(rate)) < 0.12, slope
        for mode in ['constant', 'aware']:
            before = f.evaluate('audio.currentTime')
            f.locator('#'+mode).click()
            f.wait_for_function('!switching && !audio.paused')
            assert f.evaluate('audio.currentTime') >= before-0.03
            assert f.evaluate('audio.playbackRate') == float(rate)
            assert abs(f.evaluate('video.playbackRate')-float(rate)) < float(rate)*0.06
            page.wait_for_timeout(250)
        f.locator('#play').click()
        paused = f.evaluate('audio.currentTime')
        page.wait_for_timeout(150)
        assert abs(f.evaluate('audio.currentTime')-paused) < .01
        # This is exactly the source frame implicated in the original disappearing-image bug.
        f.locator('#seek').evaluate("e=>{e.value=7.14;e.dispatchEvent(new Event('input'))}")
        f.wait_for_function('presented===214 && !video.seeking')
        assert f.evaluate('D.rows[presented].frame') == 11977
        page.screenshot(path=str(out/f'crossing-scene-{rate}x-714.png'))
        f.evaluate('for(const t of [13,1,6,7.14])seekTo(t)')
        f.wait_for_function('presented===214 && pendingSeek===null && !video.seeking')
        f.locator('#jump').click()
        f.wait_for_function('presented===120 && !video.seeking')
        assert abs(f.evaluate('audio.currentTime')-4) < .001
        assert f.evaluate('audio.playbackRate') == float(rate)
        f.locator('#play').click()
        # Play through the crossing and the full eight seconds of post-onset footage.
        f.wait_for_function('audio.ended && video.paused', timeout=30000)
        measurements.append({'rate': float(rate), 'measured_scene_seconds_per_wall_second': slope,
                             'seek_source_frame': 11977, 'jump_scene_time_s': 4,
                             'played_to_end': True})

    f.locator('#restart').click()
    f.wait_for_function('presented===0 && !video.seeking')
    f.locator('#rate').select_option('1')
    layouts = []
    for width,height in [(1366,768),(1280,720)]:
        page.set_viewport_size({'width':width,'height':height})
        page.wait_for_timeout(150)
        rect = f.frame_element().bounding_box()
        assert rect['y']+rect['height'] <= height
        assert f.evaluate('document.querySelector("details").getBoundingClientRect().bottom <= innerHeight')
        layouts.append({'width':width,'height':height,'iframe_bottom':rect['y']+rect['height']})
    stats = f.evaluate('({samples,mediaError})')
    assert not stats['mediaError']
    assert not any(s['blank'] for s in stats['samples'])
    stable = [s for s in stats['samples'] if s['stable']]
    max_media_drift = max(abs(s['drift']) for s in stable)
    max_image_drift = max(abs(s['imageDrift']) for s in stable)
    assert max_media_drift < .15, max_media_drift
    assert max_image_drift < .25, max_image_drift
    assert not errors, errors
    # The original short bundle must still be selectable, without replacing its media.
    page.get_by_role('combobox').first.click()
    page.get_by_role('option', name='Crossing close-up · 4.53 s', exact=True).click()
    page.frame_locator('iframe').locator('#scene').wait_for()
    closeup = next(fr for fr in page.frames if fr.locator('#scene').count())
    closeup.wait_for_function('D.name==="crossing" && presented>=0')
    assert closeup.evaluate('D.rows.length') == 136
    assert closeup.evaluate('D.start_frame') == 11853
    result = dict(browser=browser.version, url=url, passed=True, rates=measurements,
                  sample_count=len(stats['samples']), blank_frames=0,
                  max_stable_media_drift_s=max_media_drift, max_stable_image_drift_s=max_image_drift,
                  layouts=layouts, original_closeup_selectable=True, page_errors=errors,
                  checks=['default 14-second scene', 'normal and half-speed playback',
                          'audio rate and video rate persist across A/B', 'pause', 'restart',
                          'seek to source 11977 at both speeds', 'rapid seeking',
                          'jump two seconds before crossing', 'play through crossing to end',
                          'decoded image/audio clock alignment', 'original close-up preserved'])
    (out/'crossing-scene-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    browser.close()
