const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(__dirname + '/index.html', 'utf8');
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(x => x[1]);
const engine = { module: { exports: {} } };
vm.runInNewContext(scripts[0], engine);
const G = engine.module.exports;
let checks = 0;
function check(name, fn) { fn(); checks++; console.log('PASS', name); }
check('Analytical gradients agree with finite differences', () => {
  for (const ids of [G.data.map((_, i) => i), [3], [2, 9, 11]]) {
    const w = -.6, b = 1.1, e = 1e-5, pts = ids.map(i => G.data[i]), g = G.gradient(w,b,ids);
    assert.ok(Math.abs(g.w - (G.loss(w+e,b,pts)-G.loss(w-e,b,pts))/(2*e)) < 1e-7);
    assert.ok(Math.abs(g.b - (G.loss(w,b+e,pts)-G.loss(w,b-e,pts))/(2*e)) < 1e-7);
  }
});
check('Least-squares minimum has zero full-data gradient and nonzero noise loss', () => {
  const g = G.gradient(G.optW,G.optB,G.data.map((_,i)=>i));
  assert.ok(Math.abs(g.w)<1e-12 && Math.abs(g.b)<1e-12);
  assert.ok(G.loss(G.optW,G.optB)>0);
});
check('Batch converges monotonically at the suitable rate', () => {
  const r=G.create('batch',6,G.limit*.35,-1.8,-1.4);
  for(let i=0;i<150;i++){const prev=G.loss(r.w,r.b);G.step(r);assert.ok(G.loss(r.w,r.b)<=prev+1e-10);}
  assert.ok(Math.abs(r.w-G.optW)<1e-9 && Math.abs(r.b-G.optB)<1e-9);
});
check('One update changes both parameters using the old point', () => {
 const r=G.create('batch',6,.1,-1.8,-1.4), g=G.gradient(r.w,r.b,G.data.map((_,i)=>i));G.step(r);
 assert.ok(Math.abs(r.w-(-1.8-.1*g.w))<1e-12);assert.ok(Math.abs(r.b-(-1.4-.1*g.b))<1e-12);
});
check('Mini-batch N matches batch GD', () => {
 const a=G.create('batch',24,.1,-1.8,-1.4),b=G.create('mini',24,.1,-1.8,-1.4);
 for(let i=0;i<30;i++){G.step(a);G.step(b);assert.ok(Math.abs(a.w-b.w)<1e-12 && Math.abs(a.b-b.b)<1e-12);}
});
check('An epoch visits every sample exactly once, including a final partial batch', () => {
 for(const [method,size] of [['batch',6],['sgd',6],['mini',6],['mini',5]]){
 const r=G.create(method,size,.03,0,0),seen=[];
 while(r.epochs<1){G.step(r);seen.push(...r.selected);}
 assert.equal(new Set(seen).size,24);assert.equal(seen.length,24);assert.equal(r.epochs,1);
 assert.equal(r.updates,method==='batch'?1:method==='sgd'?24:Math.ceil(24/size));
 }
});
check('Shuffling and updates are reproducible', () => {
 const a=G.create('sgd',6,.03,0,0),b=G.create('sgd',6,.03,0,0);
 for(let i=0;i<60;i++){G.step(a);G.step(b);assert.equal(a.w,b.w);assert.equal(a.b,b.b);assert.deepEqual(a.selected,b.selected);}
});
check('Learning-rate presets show slow convergence, stable overshoot and guarded divergence', () => {
 const slow=G.create('batch',6,G.limit*.02,-1.8,-1.4),good=G.create('batch',6,G.limit*.35,-1.8,-1.4),zig=G.create('batch',6,G.limit*.9,-1.8,-1.4),bad=G.create('batch',6,G.limit*1.15,-1.8,-1.4);
 for(let i=0;i<100;i++){G.step(slow);G.step(good);G.step(zig);G.step(bad);}
 assert.ok(G.loss(slow.w,slow.b)>G.loss(good.w,good.b));assert.ok(Math.abs(zig.w-G.optW)<1e-7);
 assert.ok(bad.stopped);assert.ok(Number.isFinite(bad.w));assert.match(bad.reason,/Divergence/);
});
// DOM/canvas stubs exercise control wiring and render calculations without a browser.
const drawing = new Proxy({setTransform(){},clearRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},setLineDash(){},fillRect(){},arc(){},fill(){},closePath(){},save(){},restore(){},rect(){},clip(){},fillText(){}}, {set(o,k,v){o[k]=v;return true;}});
class Element {
 constructor(id=''){this.id=id;this.value='';this.hidden=false;this.checked=false;this.children=[];this.dataset={};this.attributes={};this.textContent='';this.width=0;this.height=0;this.tagName='DIV';}
 setAttribute(k,v){this.attributes[k]=v;}
 appendChild(e){this.children.push(e);}
 replaceChildren(){this.children=[];}
 getBoundingClientRect(){return {width:640,height:this.id==='lossCanvas'?260:340};}
 getContext(){return drawing;}
 setPointerCapture(){}
}
const elements={};for(const m of html.matchAll(/\bid="([^"]+)"/g))elements[m[1]]=new Element(m[1]);
Object.assign(elements.method,{value:'batch'});elements.batchSize.value='6';elements.rate.value='.12';elements.speed.value='250';elements.progressAxis.value='epoch';elements.residuals.checked=true;elements.logLoss.checked=true;
const presets=['small','good','zigzag','large'].map(x=>{const e=new Element();e.dataset.rate=x;return e;});
const listeners={};let playing=null;
const document={getElementById:id=>{assert.ok(elements[id],`missing element ${id}`);return elements[id];},createElement:()=>new Element(),querySelectorAll:q=>q==='[data-rate]'?presets:[],addEventListener:(k,f)=>listeners[k]=f};
const window={devicePixelRatio:1,addEventListener(){}};
vm.runInNewContext(scripts.join('\n').replace('window.lab={','window.testGeometry={fitProjection,project};window.lab={'),{document,window,console,setInterval:f=>(playing=f,1),clearInterval:()=>{playing=null;}});
check('All eight stages render and synchronize their controls', () => {
 for(let i=0;i<8;i++){elements.stages.children[i].onclick();assert.equal(window.lab.getState().stage,i);assert.ok(elements.stageTitle.textContent.startsWith(`${i+1}.`));}
});
check('Manual sliders update the model and surface reveal toggles', () => {
 elements.stages.children[0].onclick();elements.weight.value='2';elements.bias.value='1';elements.weight.oninput();assert.equal(window.lab.getState().runs[0].w,2);
 elements.stages.children[1].onclick();elements.buildSurface.onclick();assert.equal(elements.buildSurface.textContent,'Hide full surface');elements.surfaceToggle.onclick();assert.equal(elements.surfaceToggle.textContent,'Show 3D surface');
});
check('Single-step and epoch-step buttons advance real numerical state', () => {
 elements.stages.children[2].onclick();elements.step.onclick();assert.equal(window.lab.getState().runs[0].updates,1);
 elements.stages.children[4].onclick();elements.epoch.onclick();let r=window.lab.getState().runs;assert.deepEqual(Array.from(r,x=>x.updates),[1,24,4]);
 assert.ok(r.every(x=>x.epochs===1));elements.step.onclick();r=window.lab.getState().runs;assert.deepEqual(Array.from(r,x=>x.updates),[2,25,5]);
});
check('Play obeys epoch/update comparison mode and reset stops playback', () => {
 elements.stages.children[4].onclick();elements.play.onclick();assert.ok(playing);playing();assert.deepEqual(Array.from(window.lab.getState().runs,x=>x.updates),[1,24,4]);
 elements.progressAxis.value='updates';elements.progressAxis.onchange();elements.play.onclick();playing();assert.deepEqual(Array.from(window.lab.getState().runs,x=>x.updates),[2,25,5]);
 elements.reset.onclick();assert.equal(playing,null);assert.ok(window.lab.getState().runs.every(r=>r.updates===0));
});
check('Rate changes restart; invalid values recover; presets use identical starting parameters', () => {
 elements.stages.children[5].onclick();for(const p of presets){p.onclick();const r=window.lab.getState().runs[0];assert.equal(r.w,-1.8);assert.equal(r.b,-1.4);assert.equal(r.updates,0);}
 elements.rate.value='nonsense';elements.rate.onchange();assert.ok(Number.isFinite(window.lab.getState().runs[0].eta));
});
check('Notes toggle and keyboard shortcuts are wired', () => {
 elements.notesButton.onclick();assert.equal(elements.cue.hidden,true);elements.notesButton.onclick();assert.equal(elements.cue.hidden,false);
 elements.stages.children[2].onclick();listeners.keydown({target:{tagName:'BODY'},key:'ArrowRight',preventDefault(){}});assert.equal(window.lab.getState().runs[0].updates,1);
});
check('Surface geometry stays inside the canvas at narrow, medium and wide sizes after rotation', () => {
 elements.stages.children[3].onclick();
 for(const delta of [0,90,300,700]){
  elements.surfaceCanvas.onpointerdown({clientX:0,clientY:0,pointerId:1});
  elements.surfaceCanvas.onpointermove({clientX:delta,clientY:delta/5});
  elements.surfaceCanvas.onpointerup();
  for(const [w,h] of [[280,290],[430,340],[900,390]]){
   const o={w,h};window.testGeometry.fitProjection(o);
   for(let i=0;i<=24;i++)for(let j=0;j<=24;j++){
    const pw=-3.5+i/24*8,pb=-4+j/24*8.5;
    const [x,y]=window.testGeometry.project(o,pw,pb,G.loss(pw,pb));
    assert.ok(Number.isFinite(x)&&Number.isFinite(y));assert.ok(x>=35&&x<=w-35);assert.ok(y>=25&&y<=h-25);
   }
  }
 }
});
check('The page is self contained and does not load external dependencies', () => {
 assert.ok(!/<script[^>]+src=/i.test(html));assert.ok(!/<link[^>]+href=/i.test(html));assert.ok(!/\bfetch\(|XMLHttpRequest|WebSocket/.test(html));
 const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);assert.equal(new Set(ids).size,ids.length);
});
console.log(`\n${checks} checks passed. Batch stable-rate ceiling = ${G.limit.toFixed(6)}; minimum MSE = ${G.loss(G.optW,G.optB).toFixed(6)}.`);
