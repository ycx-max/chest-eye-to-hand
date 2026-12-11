const byId=id=>document.getElementById(id);
sessionStorage.removeItem('autocalib-token');
let token='',sessionReady=false;
let observer=typeof URLSearchParams!=='undefined'&&new URLSearchParams(location.search||'').get('observer')==='1';
let previewStage='complete';
history.replaceState(null,'',location.pathname);
const client=sessionStorage.getItem('autocalib-client')||crypto.randomUUID();sessionStorage.setItem('autocalib-client',client);
let keyboard=false,key=null,busy=false,dry=true,lastState=null,imageURL=null,current=null,exiting=false;
let formGeneration=null,resultKey=null,resultItems=[],resultsLoading=false;
async function api(path,body){
 if(!sessionReady)throw Error('尚未建立连接，请刷新当前页面');
 if(observer&&body)throw Error('只读预览不会发送控制指令');
 const r=await fetch(path,{method:body?'POST':'GET',headers:{'Authorization':'Bearer '+token,'X-Autocalib-Preview-Stage':previewStage,...(body?{'Content-Type':'application/json'}:{})},body:body?JSON.stringify(body):undefined,cache:'no-store',keepalive:!!body});
 if(!r.ok){if(r.status===401)sessionReady=false;const e=await r.json();throw Error(e.error||'连接失败')}return r;
}
async function command(name,args={}){
 try{await api('/api/command',{client,command:name,args:{...args,...(current?.task_generation!=null?{expected_generation:current.task_generation}:{})}});byId('error').textContent='';return true}
 catch(e){byId('error').textContent=e.message;keyboard=false;key=null;return false}
}
function disableKeys(){keyboard=false;key=null;byId('enable').textContent='启用键盘移动'}
async function finishExit(){
 if(exiting)return;
 disableKeys();exiting=true;
 byId('message').textContent='正在停止运动、保存数据并计算，请等待…';
 if(!await command('finish_exit'))exiting=false;
}
document.querySelectorAll('[data-command]').forEach(b=>b.onclick=()=>{
 disableKeys();const name=b.dataset.command;
 if(name==='finish_exit')return finishExit();
 if(name==='confirm_mount')return command(name,{confirmed:byId('mount-check').checked});
 if(name==='gripper_open'||name==='gripper_grasp'){
  byId('mount-check').checked=false;
  return command(name,{force_n:Number(byId('gripper-force').value)});
 }
 command(name);
});
for(const task of ['handeye','tcp']){
 byId('nav-'+task).onclick=()=>{disableKeys();command('switch_task',{task})};
}
for(let i=0;i<3;i++){
 byId('probe-'+i).onclick=()=>{disableKeys();const p=current?.probes?.[i];if(p)command('select_probe',{probe_id:p.id})};
}
byId('preview-stage').onchange=()=>{previewStage=byId('preview-stage').value;resultKey=null;};
byId('arm-select').onchange=()=>{
 disableKeys();command('switch_arm',{arm:byId('arm-select').value});
};
byId('enable').onclick=()=>{
 if(!sessionReady||exiting)return;
 keyboard=!keyboard;byId('enable').textContent=keyboard?'键盘已启用 · 松键停止':'启用键盘移动';
 if(!keyboard){key=null;command('jog_release')}
};
function stop(){disableKeys();command('stop')}
function releaseKeyboard(){
 const wasManual=keyboard||key!==null;disableKeys();
 if(wasManual)command('jog_release');
}
window.addEventListener('blur',releaseKeyboard);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseKeyboard()});
window.addEventListener('pagehide',releaseKeyboard);
window.addEventListener('keydown',e=>{
 const k=e.key.toLowerCase();
 if(k==='escape'){e.preventDefault();if(!e.repeat)finishExit();return}
 if(k===' '){e.preventDefault();stop();return}
 if(!keyboard||dry||exiting||!(current?.can_jog??lastState==='MANUAL')||!('wsadqeikjluo'.includes(k)))return;
 e.preventDefault();key=k;
});
window.addEventListener('keyup',e=>{if(e.key.toLowerCase()===key){key=null;command('jog_release')}});
let jogBusy=false;
setInterval(async()=>{
 if(!sessionReady||document.hidden||jogBusy||!keyboard||!key||dry||exiting||!(current?.can_jog??lastState==='MANUAL'))return;
 jogBusy=true;try{await command('jog_hold',{key})}finally{jogBusy=false}
},100);
const states={MANUAL:'准备 / 手动',RUNNING:'采集中',PAUSED:'已暂停',DONE:'已完成',FINISHED:'本轮已结束'};
function update(s){
 current=s;dry=s.dry_run||observer;busy=s.busy;lastState=s.state;
 byId('preview-banner').hidden=!observer;
 byId('preview-label').textContent=s.preview_label||'现场只读观察 · 不发送控制指令';
 byId('preview-stage').hidden=!s.demo;
 byId('preview-stage').value=previewStage;
 if(formGeneration!==s.task_generation){formGeneration=s.task_generation;byId('gripper-force').value=s.gripper_default_force_n??80;byId('mount-check').checked=false;}
 const caps=s.gripper_capabilities;
 if(caps){byId('gripper-force').min=caps.min_force;byId('gripper-force').max=caps.max_force;}
 const grip=s.gripper;
 byId('gripper-status').textContent=grip?'开度 '+(grip.width*1000).toFixed(1)+' mm · '+(grip.moving?'动作中':grip.grasped?'反馈：检测到夹持':'反馈：未检测到夹持')+(caps?' · 硬件范围 '+caps.min_force+'–'+caps.max_force+' N':''):s.gripper_error||'等待夹爪反馈';
 byId('mount-status').textContent=s.mount_confirmed?'本轮装夹已确认，可以自动采集。':'装夹未确认；开合夹爪后需重新确认。';
 const tcp=s.task==='tcp',finishing=!!s.finishing;
 if(exiting&&!finishing)exiting=false;
 const canJog=s.can_jog??s.state==='MANUAL';
 if(!canJog)disableKeys();
 byId('arm-select').value=s.arm;
 byId('arm-select').disabled=observer||s.can_switch===false||busy||finishing;
 const side=s.arm==='left'?'左':'右',other=s.arm==='left'?'right':'left',otherGrip=s.gripper_states?.[other];
 byId('gripper-open').textContent='张开'+side+'夹爪';
 byId('gripper-grasp').textContent=side+'夹爪夹紧标定板';
 byId('other-gripper').textContent='标定期间另一侧机械臂保持不动、空载。'+(otherGrip?'另一侧反馈：'+(otherGrip.grasped?'仍检测到夹持，请先移走其物体':'未检测到夹持'):'');
 byId('connection').textContent='已连接';
 byId('connection-dot').classList.add('connected');
 byId('page-title').textContent=tcp?'TCP 偏移标定':'眼在手外自动标定';
 byId('state-badge').textContent=finishing?'正在保存计算':s.demo?'实机记录回放':observer?'只读观察 · '+(states[s.state]||s.state):dry?'无运动预览':states[s.state]||s.state;
 byId('board').textContent=s.board_label||'';
 byId('speed').textContent='速度 '+(s.speed_scale||1).toFixed(2)+' 倍 · 坐标系 '+(s.reference_frame||'head_pitch_link');
 byId('message').textContent=s.message||'';
 byId('setup').textContent=s.setup_instructions||'';
 byId('mode').textContent=(s.arm==='left'?'左臂':'右臂')+' / '+(s.camera_label||'腕部相机');
 byId('counts').textContent=tcp?'已记录 '+(s.grasp_count||0)+' 组':'训练 '+s.training+'/'+s.training_target+' · 验证 '+s.validation+'/'+s.validation_target;
 byId('session').textContent=s.session||'尚未建立采集会话';
 byId('handeye-panel').hidden=tcp;byId('tcp-panel').hidden=!tcp;
 for(const task of ['handeye','tcp']){
  const active=task===(tcp?'tcp':'handeye');
  byId('nav-'+task).classList.toggle('active',active);
  byId('nav-'+task).disabled=!active&&s.can_switch===false;
 }
 byId('switch-hint').textContent=!s.geometry_ready?'等待当前装夹包络配置':!s.mount_confirmed?'等待本轮装夹确认':'头部相机固定 · '+(s.arm==='left'?'左臂':'右臂')+'持板';
 const occupation=s.controller_occupation?.external||[];
 byId('occupation').hidden=occupation.length===0;
 byId('occupation').textContent='检测到其他控制程序占用：'+occupation.join('，');
 const blocked=occupation.length>0||finishing;
 byId('gripper-open').disabled=dry||busy||blocked||!s.can_gripper||!caps||!!grip?.moving;
 byId('gripper-grasp').disabled=byId('gripper-open').disabled;
 byId('gripper-force').disabled=dry||busy||!s.can_gripper||blocked;
 byId('mount-check').disabled=dry||busy||!s.can_confirm_mount||blocked;
 byId('confirm-mount').disabled=dry||busy||!s.can_confirm_mount||blocked||!grip||!!grip.moving;
 byId('start').disabled=dry||busy||!!s.session||blocked||s.state==='FINISHED'||!s.geometry_ready||!s.mount_confirmed;
 byId('resume').disabled=dry||busy||s.state!=='PAUSED'||blocked;
 byId('enable').disabled=dry||!canJog||blocked||!s.geometry_ready||!s.mount_confirmed;
 byId('gripper').disabled=dry||busy||!s.gripper||s.gripper.moving||blocked||s.state==='FINISHED'||(tcp&&!s.observation_ready);
 byId('gripper').textContent=s.gripper&&(s.gripper.grasped||s.gripper.width<.005)?'张开夹爪':'闭合夹爪';
 byId('detect').disabled=busy||blocked||s.state==='FINISHED'||s.grasp_count>0;
 byId('record').disabled=dry||busy||blocked||!s.observation_ready||!s.gripper?.grasped||s.gripper?.moving||s.state==='FINISHED';
 byId('exclude').disabled=busy||finishing||!s.grasp_count||s.state==='FINISHED';
 byId('calculate').disabled=busy||finishing||!s.probes?.every(p=>p.count>0)||s.state==='FINISHED';
 byId('new-task').disabled=observer||s.can_switch===false||finishing;
 byId('finish').disabled=observer||finishing||s.state==='FINISHED';
 byId('exit').disabled=observer||finishing;
 if(observer)document.querySelectorAll('[data-command]').forEach(b=>b.disabled=true);
 for(let i=0;i<3;i++){
  const p=s.probes?.[i],button=byId('probe-'+i);
  button.textContent=p?p.id+' · '+p.count+' 组':'P'+(i+1);
  button.disabled=!p||busy||blocked||!s.observation_ready||!!s.gripper?.grasped||s.state==='FINISHED';
  button.classList.toggle('selected',!!p&&p.id===s.selected_probe);
 }
 const selected=s.probes?.find(p=>p.id===s.selected_probe);
 byId('probe-hint').textContent=selected?'当前 '+selected.id+'：距板面 '+selected.grasp_height_mm+' mm。定位到位后记录实际反馈。':'请先视觉识别';
 byId('tool-info').textContent=tcp?(s.tool_id||'')+' / 输出参考系：'+(s.flange_frame||'待配置'):'';
 const r=s.result;
 if(r&&tcp)byId('result').textContent='X '+r.translation_mm[0].toFixed(3)+' mm    Y '+r.translation_mm[1].toFixed(3)+' mm    Z '+r.translation_mm[2].toFixed(3)+' mm\n采样离散 RMS '+r.rms_mm.toFixed(3)+' mm · 最大 '+r.max_mm.toFixed(3)+' mm · 仅标定位置';
 else if(r&&!tcp){
  byId('result').textContent=metricsText(r);
 }else byId('result').textContent='尚无本轮结果。装夹确认后点击自动采集；完成训练和独立验证后可下载 YAML。';
 const id=s.session?.split('/').pop();
 byId('download-current').disabled=!r?.calibration_complete||!resultItems.some(x=>x.id===id)||finishing;
 const nextKey=s.arm+':'+(s.task_generation??0)+':'+(r?.calibration_complete?id:'pending')+':'+(s.finishing?'saving':'idle');
 if(resultKey!==nextKey){resultKey=nextKey;refreshResults();}
}

function metricsText(r){
 const number=(n,unit)=>Number.isFinite(n)?n.toFixed(2)+unit:'—';
 const row=(label,m)=>label+' '+(m?.count||0)+' 组：位置 RMS '+number(m?.translation_rms_mm,' mm')+'，最大 '+number(m?.translation_max_mm,' mm')+'；角度 RMS '+number(m?.rotation_rms_deg,'°')+'，最大 '+number(m?.rotation_max_deg,'°');
 const frames=r.frames||{};
 return (r.calibration_complete?'已完成训练与独立验证':'采集尚未完成')+' · '+(r.method||'')+'\n'+row('训练',r.training)+'\n'+row('独立验证',r.validation)+
 '\n仅报告误差，不作验收判定；这些是一致性误差，不等同实际抓取绝对精度。'+
 '\n外参方向：'+(frames.camera||'相机')+' → '+(frames.reference||'参考系')+'；YAML 平移单位：米。'+
 (r.T_reference_camera?'\nT_reference_camera：\n'+r.T_reference_camera.map(row=>row.map(x=>x.toFixed(6)).join('  ')).join('\n'):'');
}
function showHistory(){
 const item=resultItems.find(x=>x.id===byId('history-select').value);
 byId('download-history').disabled=!item;
 byId('history-result').textContent=item?'历史会话 '+item.id+'（'+(current?.arm==='left'?'左臂':'右臂')+'）\n'+metricsText(item.result):'暂无完成结果';
}
async function refreshResults(){
 if(resultsLoading||!sessionReady)return;
 resultsLoading=true;
 const requestedArm=current?.arm,requestedGeneration=current?.task_generation;
 try{
  const data=await(await api('/api/results')).json();
  if(current?.arm!==requestedArm||current?.task_generation!==requestedGeneration||data.arm&&data.arm!==requestedArm){resultKey=null;return;}
  resultItems=data.sessions||[];
  const select=byId('history-select'),previous=select.value;select.textContent='';
  for(const item of resultItems){const option=document.createElement('option');option.value=item.id;option.textContent=item.id;select.appendChild(option);}
  if(resultItems.some(x=>x.id===previous))select.value=previous;
  showHistory();
  const id=current?.session?.split('/').pop();
  byId('download-current').disabled=!current?.result?.calibration_complete||!resultItems.some(x=>x.id===id)||!!current?.finishing;
 }catch(e){byId('error').textContent=e.message;resultKey=null;}
 finally{resultsLoading=false;}
}
async function downloadResult(id){
 const item=resultItems.find(x=>x.id===id);if(!item)return;
 try{
  const blob=await(await api('/api/results/'+encodeURIComponent(id)+'/handeye.yaml')).blob();
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=item.filename;
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
 }catch(e){byId('error').textContent=e.message;}
}
byId('download-current').onclick=()=>downloadResult(current?.session?.split('/').pop());
byId('download-history').onclick=()=>downloadResult(byId('history-select').value);
byId('history-select').onchange=showHistory;
byId('refresh-results').onclick=refreshResults;

async function poll(){
 try{update(await(await api('/api/status')).json())}
 catch(e){
  byId('connection').textContent=exiting?'连接已关闭':'连接中断';
  byId('connection-dot').classList.remove('connected');disableKeys();
  if(exiting){byId('message').textContent='已请求保存计算并退出，连接已关闭。最终结果与退出状态请查看终端和会话文件。';return}
  byId('error').textContent=e.message;
 }
 setTimeout(poll,400);
}
async function picture(){
 try{
  const blob=await(await api('/api/image')).blob();const next=URL.createObjectURL(blob);
  byId('camera').src=next;if(imageURL)URL.revokeObjectURL(imageURL);imageURL=next;
 }catch(e){if(!exiting)byId('error').textContent=e.message}
 if(!exiting)setTimeout(picture,300);
}
async function connect(){
 try{
  const r=await fetch('/api/session',{headers:{'X-Autocalib-Session':'1'},cache:'no-store',credentials:'same-origin'});
  if(!r.ok){const e=await r.json();throw Error(e.error||'连接失败')}
  const s=await r.json();
  if(typeof s.token!=='string'||!s.token)throw Error('建立连接失败，请刷新当前页面');
  token=s.token;sessionReady=true;observer=observer||s.read_only===true;
  if(!observer)await command('claim');poll();picture();
 }catch(e){byId('error').textContent=e.message+'；请刷新当前页面';disableKeys()}
}
connect();
