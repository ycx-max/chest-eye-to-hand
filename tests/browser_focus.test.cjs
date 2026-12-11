const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync(require('node:path').join(__dirname,'../src/autocalib/web/static/app.js'),'utf8');

async function page(state='RUNNING',extra={},readOnly=false){
 const calls=[],bodies=[],intervals=[],events={},devents={},elements=new Map(),storage=new Map();
 const element=id=>{if(!elements.has(id))elements.set(id,{textContent:'',disabled:false,classList:{add(){},remove(){},toggle(){}}});return elements.get(id)};
 const buttons=['start','stop','gripper_open','gripper_grasp','confirm_mount'].map(command=>({dataset:{command}}));
 const status={state,arm:'right',dry_run:false,busy:state==='RUNNING',session:state==='RUNNING'?'saved-session':null,
   training:3,training_target:30,validation:0,validation_target:10,gripper:{moving:false,width:.09},...extra};
 const document={hidden:false,getElementById:element,querySelectorAll:()=>buttons,addEventListener:(name,fn)=>devents[name]=fn};
 const context=vm.createContext({
  document,window:{addEventListener:(name,fn)=>events[name]=fn},
  sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
  location:{pathname:'/'},history:{replaceState(){}},crypto:{randomUUID:()=> 'browser-client-1'},
  URL:{createObjectURL:()=> 'blob:test',revokeObjectURL(){}},
  setInterval:fn=>intervals.push(fn),setTimeout(){},
  fetch:async(path,opts={})=>{
   if(path==='/api/command'){const body=JSON.parse(opts.body);bodies.push(body);calls.push(body.command);}
   return {ok:true,status:200,json:async()=>path==='/api/session'?{token:'test',read_only:readOnly}:path==='/api/status'?status:{ok:true},blob:async()=>({})};
  }
 });
 vm.runInContext(source,context);
 await new Promise(resolve=>setImmediate(resolve));
 return {calls,bodies,intervals,events,devents,element,document,buttons};
}

test('automatic run sends no heartbeat or stop on blur, hidden, close or idle timers',async()=>{
 const p=await page();
 p.events.blur();p.document.hidden=true;p.devents.visibilitychange();p.events.pagehide();
 p.document.hidden=false;
 for(let i=0;i<20;i++)for(const tick of p.intervals)await tick();
 assert.deepEqual(p.calls,['claim']);
});

test('manual keys release on blur and stop renewing',async()=>{
 const p=await page('MANUAL');
 p.element('enable').onclick();
 p.events.keydown({key:'w',preventDefault(){}});
 for(const tick of p.intervals)await tick();
 assert.ok(p.calls.includes('jog_hold'));
 p.events.blur();
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(p.calls.at(-1),'jog_release');
 const count=p.calls.length;
 for(const tick of p.intervals)await tick();
 assert.equal(p.calls.length,count);
});

test('explicit stop button and space still stop an automatic run',async()=>{
 const p=await page();
 p.buttons.find(b=>b.dataset.command==='stop').onclick();
 p.events.keydown({key:' ',preventDefault(){}});
 await new Promise(resolve=>setImmediate(resolve));
 assert.deepEqual(p.calls,['claim','stop','stop']);
});

test('escape requests save-compute-exit once; space still only pauses',async()=>{
 const p=await page();
 p.events.keydown({key:'Escape',preventDefault(){}});
 p.events.keydown({key:'Escape',repeat:true,preventDefault(){}});
 await new Promise(resolve=>setImmediate(resolve));
 assert.deepEqual(p.calls,['claim','finish_exit']);
});

// A historically failed report is still displayed as numerical diagnostics.
test('reports large RMS without pass/fail and shows exact speed factor',async()=>{
 const p=await page('DONE',{speed_scale:2.25,result:{held_out_consistency_passed:false,
  training:{count:30,translation_rms_mm:3,rotation_rms_deg:.2},
  validation:{count:10,translation_rms_mm:4,rotation_rms_deg:.8,passed:false}}});
 assert.match(p.element('result').textContent,/4.00 mm/);
 assert.match(p.element('result').textContent,/不作验收判定/);
 assert.doesNotMatch(p.element('result').textContent,/未通过/);
 assert.match(p.element('speed').textContent,/2.25/);
});

test('operator must explicitly mount and start; left gripper defaults to 80 N',async()=>{
 const p=await page('MANUAL',{arm:'left',task_generation:3,gripper_default_force_n:80,can_gripper:true,
  can_confirm_mount:true,mount_confirmed:false,geometry_ready:true,
  gripper_capabilities:{min_force:15,max_force:90}});
 assert.deepEqual(p.calls,['claim']);
 assert.equal(p.element('gripper-force').value,80);
 assert.match(p.element('gripper-grasp').textContent,/左夹爪/);
 assert.equal(p.element('start').disabled,true);
 p.buttons.find(b=>b.dataset.command==='gripper_grasp').onclick();
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(p.bodies.at(-1).args.force_n,80);
 assert.equal(p.bodies.at(-1).args.expected_generation,3);
 assert.equal(p.element('mount-check').checked,false);
 assert.ok(!p.calls.includes('start'));
});
test('arm selector only requests a side change, never starts calibration',async()=>{
 const p=await page('MANUAL',{task_generation:0,can_switch:true});
 p.element('arm-select').value='left';
 p.element('arm-select').onchange();
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(p.bodies.at(-1).command,'switch_arm');
 assert.equal(p.bodies.at(-1).args.arm,'left');
 assert.ok(!p.calls.includes('start'));
});


test('recorded preview never claims control or sends POST even on key shortcuts',async()=>{
 const p=await page('DONE',{demo:true,dry_run:true},true);
 assert.deepEqual(p.calls,[]);
 p.events.keydown({key:' ',preventDefault(){}});
 p.events.keydown({key:'Escape',preventDefault(){}});
 p.buttons.find(b=>b.dataset.command==='start').onclick();
 await new Promise(resolve=>setImmediate(resolve));
 assert.deepEqual(p.calls,[]);
 assert.equal(p.element('start').disabled,true);
 assert.equal(p.element('exit').disabled,true);
});
