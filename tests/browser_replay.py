"""Real Chromium media regression against a running app (no mock media clock).

Run: .venv/bin/python tests/browser_replay.py http://127.0.0.1:8502
Requires local Playwright and Chrome; it never installs or downloads a browser.
"""
import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8502'
out = Path('reports/checkpoints')
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True,
                                args=['--no-sandbox'])
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(url)
    page.frame_locator('iframe').locator('#scene').wait_for(timeout=45000)
    assert not page.locator('[data-testid="stException"]').count()
    page.get_by_role('combobox').first.click()
    page.get_by_role('option', name='Crossing close-up · 4.53 s', exact=True).click()
    page.frame_locator('iframe').locator('#scene').wait_for()
    frame = next(f for f in page.frames if f.locator('#scene').count())
    frame.wait_for_function('D.name==="crossing"')
    frame.wait_for_function('presented >= 0')
    assert '0.63 s continuous lead' in frame.locator('#lead').inner_text()
    assert frame.locator('#warning-track .segment').count() == 4  # Real OFF gaps must survive.
    assert '1.80 s' in frame.locator('#episodes').inner_text()
    assert '3.00 s' in frame.locator('#onset-label').inner_text()
    assert not frame.locator('details').evaluate('e=>e.open')
    frame.evaluate('''() => {
      window.samples=[];window.seekEvents=0;
      video.addEventListener('seeking',()=>seekEvents++);
      window.sampleTimer=setInterval(()=>{
        const d=ctx.getImageData(450,250,20,20).data;
        samples.push({time:audio.currentTime,presented,ready:video.readyState,seeking:video.seeking,
          blank:d.every((v,i)=>i%4===3||v===[20,32,53][i%4])});
      },20);
    }''')
    frame.locator('#play').click()
    page.wait_for_timeout(2100)
    assert frame.evaluate('audio.currentTime > 1.5 && !audio.paused')
    frame.locator('#play').click()
    paused = frame.evaluate('audio.currentTime')
    page.wait_for_timeout(200)
    assert abs(frame.evaluate('audio.currentTime') - paused) < 0.01

    frame.locator('#seek').evaluate("e=>{e.value=4.14;e.dispatchEvent(new Event('input'))}")
    frame.wait_for_function('presented===124 && !video.seeking')
    assert '11977' in frame.locator('#image-frame').inner_text()
    page.screenshot(path=str(out / 'replay-console-414.png'))

    # Force a temporary unready frame: the image AND its boxes must remain unchanged
    # while the audio clock points elsewhere. This supplements real-media playback.
    frame.evaluate('''() => {
      window.heldImage=canvas.toDataURL();window.heldIndex=presented;
      Object.defineProperty(video,'readyState',{configurable:true,value:1});
      video.dispatchEvent(new Event('waiting'));audio.currentTime=0.4;draw();
    }''')
    assert frame.evaluate('canvas.toDataURL()===heldImage && presented===heldIndex')
    assert 'holding image + annotations' in frame.locator('#status').inner_text()
    assert '11977' in frame.locator('#image-frame').inner_text()
    frame.evaluate("delete video.readyState;video.dispatchEvent(new Event('loadeddata'))")

    # Many slider inputs before a decode finishes must collapse to the last target.
    frame.evaluate('for(const t of [0.1,2,1,3.8,0.5,4.14])seekTo(t)')
    frame.wait_for_function('presented===124 && !video.seeking && pendingSeek===null')
    frame.locator('#restart').click()
    frame.wait_for_function('presented===0 && !video.seeking')
    frame.locator('#play').click()
    page.wait_for_timeout(600)
    before = frame.evaluate('audio.currentTime')
    frame.locator('#constant').click()
    frame.wait_for_function('!switching && !audio.paused')
    assert frame.evaluate('audio.currentTime') >= before - 0.03
    assert frame.locator('#constant').get_attribute('aria-pressed') == 'true'
    assert frame.locator('#warning-track .segment').count() == 1
    frame.locator('#aware').click()
    frame.wait_for_function('!switching && !audio.paused')
    assert frame.locator('#warning-track .segment').count() == 4
    page.wait_for_timeout(4400)
    frame.wait_for_function('audio.ended && video.paused')
    frame.locator('#restart').click()
    frame.wait_for_function('presented===0 && !video.seeking')
    assert frame.evaluate('audio.paused')

    # Ensure the closed console and all primary controls fit typical laptop viewports.
    layouts = []
    for width, height in [(1366, 768), (1280, 720)]:
        page.set_viewport_size({'width': width, 'height': height})
        page.wait_for_timeout(200)
        box = frame.frame_element().bounding_box()
        assert box['y'] + box['height'] <= height, box
        assert frame.evaluate('document.querySelector("details").getBoundingClientRect().bottom <= innerHeight')
        layouts.append({'width': width, 'height': height, 'iframe_bottom': box['y'] + box['height']})
    frame.locator('summary').click()
    assert frame.locator('#provenance').is_visible()
    frame.locator('summary').click()

    stats = frame.evaluate('({samples,seekEvents,mediaError})')
    assert not stats['mediaError']
    assert not any(sample['blank'] for sample in stats['samples'])
    assert not errors, errors
    # An explicit media failure must stop playback and show a durable error state.
    frame.evaluate("video.dispatchEvent(new Event('error'))")
    page.wait_for_timeout(100)
    assert frame.locator('#status').get_attribute('data-state') == 'error'
    assert frame.evaluate('audio.paused && video.paused')
    result = dict(browser=browser.version, url=url, passed=True, sample_count=len(stats['samples']),
                  blank_frames=0, seek_events=stats['seekEvents'], layouts=layouts,
                  checks=['normal playback', 'pause', '4.14 s / source frame 11977', 'restart',
                          'A/B switching during playback', 'rapid seeks coalesced',
                          'forced unready frame retains image and matching boxes',
                          'warning episodes and measured continuous lead', 'expanded provenance',
                          'video error stops playback and remains visible'], page_errors=errors)
    (out / 'replay-browser-console.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    browser.close()
