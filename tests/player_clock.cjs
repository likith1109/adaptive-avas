// Deterministic pending-decode regression. Real media checks live in browser_replay.py.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
(async()=>{
for(const path of process.argv.slice(2)){
 const code=fs.readFileSync(path,'utf8').match(/<script>([\s\S]*)<\/script>/)[1];
 const nodes={};let generated=0;const noop=()=>{};
 function element(id){return nodes[id]??={value:'',textContent:'',className:'',style:{},dataset:{},children:[],attrs:{},
  readyState:0,currentTime:0,seeking:false,paused:true,listeners:{},
  setAttribute(k,v){this.attrs[k]=String(v)},getAttribute(k){return this.attrs[k]},
  addEventListener(k,fn){this.listeners[k]=fn},
  appendChild(e){this.children.push(e)},replaceChildren(){this.children=[]},
  getContext(){return this.ctx??=new Proxy({images:[],drawImage(image){this.images.push(image)}},
   {get:(target,key)=>target[key]??noop,set:(target,key,value)=>(target[key]=value,true)})},
  pause(){this.paused=true},play(){this.paused=false;return Promise.resolve()}};}
 class FakeAudio{
  constructor(){this.currentTime=0;this.paused=true;this.listeners={}}
  set src(v){this.source=v;this.currentTime=0}
  play(){this.paused=false;return Promise.resolve()}pause(){this.paused=true}
  addEventListener(k,fn){this.listeners[k]=fn}load(){this.onloadedmetadata?.()}
 }
 const context=vm.createContext({Audio:FakeAudio,performance:{now:()=>1000},
  document:{getElementById:element,createElement:()=>element('generated'+generated++),
   querySelectorAll:selector=>Object.values(nodes).filter(e=>selector==='.'+e.className)},
  requestAnimationFrame:noop,console});
 const run=s=>vm.runInContext(s,context);
 run(code);
 run('audio.currentTime=1.25;audio.play();draw()');
 assert.equal(+nodes.seek.value,1.25);
 nodes.constant.onclick();await new Promise(setImmediate);assert.equal(run('audio.currentTime'),1.25);assert.equal(run('audio.paused'),false);
 nodes.aware.onclick();await new Promise(setImmediate);assert.equal(run('audio.currentTime'),1.25);
 nodes.rate.value='0.5';nodes.rate.onchange();nodes.constant.onclick();await new Promise(setImmediate);
 assert.equal(run('audio.playbackRate'),0.5);assert.equal(run('video.playbackRate'),0.5);
 nodes.aware.onclick();await new Promise(setImmediate);
 nodes.seek.value=0.5;nodes.seek.oninput();run('draw()');
 assert.equal(run('audio.currentTime'),0.5);
 assert(nodes.hud.textContent.includes(`frame ${run('D.rows[indexAt(0.5)].frame')}`));
 if(run('Boolean(D.video_data)')){
  run('audio.pause();video.currentTime=1;video.readyState=4;video.seeking=false;pendingSeek=null;capture(1);draw()');
  const imageFrame=nodes['image-frame'].textContent;
  run("video.readyState=1;video.seeking=true;loading=true;audio.currentTime=2;draw()");
  assert.equal(nodes['image-frame'].textContent,imageFrame,'Image overlays must retain the decoded frame index');
  assert.equal(nodes.scene.ctx.images.at(-1),run('retained'),'Pending decode must display retained image');
  assert(nodes.status.textContent.includes('holding image + annotations'));
  run('requestSeek(0.3);requestSeek(1.7)');
  assert.equal(run('video.currentTime'),1,'Do not interrupt an in-flight seek');
  assert.equal(run('pendingSeek'),1.7,'Retain only latest requested target');
  run('video.readyState=4;video.seeking=false;flushSeek()');
  assert.equal(run('video.currentTime'),1.7);
  run(`D.rows[indexAt(1.7)]={...D.rows[indexAt(1.7)],track_available:false,probability:null,observed_crossing:null,distance_m:null,ttc_raw_s:null,ttc_smooth_s:null,warnings:{...D.rows[indexAt(1.7)].warnings,B_crossing_aware:null}};audio.currentTime=1.7;draw();renderTimeline()`);
  assert.equal(nodes.warning.textContent,'N/A');assert.equal(nodes.score.textContent,'N/A');
  assert.equal(nodes.observed.textContent,'Annotation unavailable');
  assert(nodes['warning-track'].children.some(e=>e.className.includes('unavailable')));
  run("fail('Video playback error');draw()");
  assert.equal(nodes.status.dataset.state,'error');assert.equal(run('audio.paused'),true);
 }else assert(nodes.status.textContent.includes('PIE VIDEO UNAVAILABLE'));
 console.log(path+': clock, A/B, pending-frame retention, queued seek and status passed');
}

})().catch(error=>{console.error(error);process.exitCode=1;});
