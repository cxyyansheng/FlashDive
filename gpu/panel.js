'use strict';
const $ = id => document.getElementById(id);
const token = location.hash.slice(1) || sessionStorage.getItem('miniSession') || '';
if (token) sessionStorage.setItem('miniSession',token);
history.replaceState(null,'',location.pathname);
let activeTurn = '', replacing = false;
let lastSelected = '', hasText = false, version = -1;
let busy = true, pending = null, revision = 0, url = '', closing = false, requestRunning = false;
const call = async (op, data={}) => {
  const response = await fetch('/api/'+op,{
    method:'POST',cache:'no-store',credentials:'omit',
    headers:{'Content-Type':'application/json','X-Session':token},body:JSON.stringify(data)
  });
  if (response.status === 403) throw Error('请打开终端里本次会话的完整链接。');
  if (response.status === 409) throw Error('任务状态已改变，请核对当前画面。');
  if (!response.ok) throw Error('没有执行，请检查连接和指令。');
  return op==='image' ? response.blob() : response.json();
};
function chip(parent,label,text){
  const b = document.createElement('button');
  b.textContent = label;
  b.type='button';
  b.onclick = (event) => {
    if(busy||closing)return;
    const box=$('command'), prior=box.value.trim();
    const append=parent==='options' && (event.shiftKey||$('append').checked);
    const proposed=append && prior ? prior+'然后'+text : text;
    if(proposed.length>box.maxLength){
      $('hint').textContent='指令过长，请分成两次执行。已保留原有内容。';
      return;
    }
    box.value=proposed;
    box.setSelectionRange(proposed.length,proposed.length);
    box.focus({preventScroll:append});
    if(!append)box.scrollIntoView({block:'nearest'});
  };
  $(parent).append(b);
}
function refreshOptions(s){
  const mini = s.review_ready && s.verified;
  $('options').replaceChildren();
  $('examples').replaceChildren();
  if(s.photo){
    $('command').placeholder='例如，找到右上角的搜索按钮';
    return;
  }
  if(s.site==='内置阅读器'){
    chip('examples','连续三步','打开“阅读设置”，然后点“大号字体”，最后点“夜间模式”');
    if(s.workspaces.motion)chip('examples','移动目标','打开移动目标然后点击移动的绿色方块5次');
    if(s.model&&!mini) chip('examples','用意图查找','我想知道怎样中断当前任务');
    chip('examples','测试拒点','点“并不存在的选项”');
    if(s.selected==='reader'){
      if(s.model)chip('examples','视觉练习','打开视觉练习然后点击蓝色方块5次');
      if(!s.vision)chip('examples','直接算一道题','打开计算器然后算 21 乘以 4');
      chip('examples','阅读中文教程','打开 Python 中文文档然后点击「教程」');
    }
  }
  if(s.selected==='motion'){
    $('command').placeholder='例如，点击移动的紫色方块5次';
    chip('examples','跟踪绿色','点击移动的绿色方块5次');
    chip('examples','跟踪红色','点击移动的红色方块3次');
  }else if(s.practice){
    $('command').placeholder='看到蓝色方块就点击，连续5次';
    chip('examples','连续点 5 次','看到蓝色方块就点击，连续5次');
    chip('examples','连续点 10 次','点击蓝色方块10次');
  }else if(s.site.startsWith('mate-calc') && !s.vision){
    chip('examples','计算加法','帮我算 12 加 7');
    chip('examples','计算乘法','请算一下 21 乘以 4');
    $('command').placeholder='例如，帮我算 12 加 7';
  }else if(s.site==='docs.python.org'){
    if(s.options.includes('教程')) chip('examples','进入教程','点击「教程」');
    if(s.options.includes('下一页')) chip('examples','继续阅读','点击「下一页」');
    $('command').placeholder='请输入当前页面可见的链接名称';
  }else if(s.site.startsWith('mate-calc')){
    $('command').placeholder='例如，点「2」然后点「5」';
    if(s.options.includes('2')&&s.options.includes('5'))chip('examples','按两次数字键','点「2」然后点「5」');
  }else if(s.native){
    if(s.site.startsWith('mousepad')&&!s.vision){
      chip('examples','写两行临时文字','输入「今天的计划」然后换行输入「体验实时桌面助手」');
    }
    if(s.options.length>=3){
      const steps=s.options.slice(0,3).map(n=>'点「'+n+'」').join('然后');
      chip('examples','试试三个菜单',steps);
    }
    $('command').placeholder='例如，点「帮助」，也可以从下方可见选项选择';
  }else{
    $('command').placeholder='例如，打开“阅读设置”，然后点“大号字体”';
  }
  if(s.scrollable && s.site!=='内置阅读器'){
    if(!mini)for(const action of ['向下滚动','向上滚动','返回上一页']) chip('examples',action,action);
    $('command').placeholder='输入链接名称，或从下方可见选项中选择';
    if(s.options.length && s.site!=='docs.python.org'){
      const next=s.options.find(v=>![...v].some(c=>'「」'.includes(c)) && v.length<=24);
      if(next)chip('examples','查看「'+next+'」','点击「'+next+'」');
    }
    if(!mini && s.site==='docs.python.org' && s.options.includes('教程')){
      chip('examples','试试文档导航','点击「教程」然后向下滚动然后向上滚动然后返回上一页');
    }
  }
  for(const name of s.options){
    if(!/[“”]/.test(name)) chip('options', name, '点击“'+name+'”');
  }
}
function showTiming(list){
  const clicks=list.filter(v=>v.trusted && v.changed && !v.manual &&
      Number.isFinite(v.click_ms) && v.click_ms>=0 && !Number.isFinite(v.operation_ms));
  const count=clicks.length;
  $('timing').hidden=count<2;
  if(count<2)return;
  const a=clicks.map(t=>t.click_ms).sort((x,y)=>x-y);
  const quantile=p=>Math.round(a[Math.ceil(p*count)-1])+' ms';
  $('within').textContent=a.filter(t=>t<=200).length+' / '+count;
  $('p50').textContent=quantile(.5);
  $('p95').textContent=quantile(.95);
  const scope=clicks.every(t=>t.runtime==='MiniSkydive')?'采屏到点击'
    :clicks.every(t=>t.route==='截图定位'||t.initial)?'目标出现到点击':'本步开始到点击';
  $('timingNote').textContent='仅统计本次已核验的自动点击。'+scope+'，不含公网传输与点击后复核。';
}
function logEvents(list){
  showTiming(list);
  const log=$('log');
  log.replaceChildren();
  for(const item of list.slice().reverse()){
    const li=document.createElement('li'), name=document.createElement('b'), note=document.createElement('span');
    name.textContent=item.step+'　'+item.receipt+'　✓';
    const ms=Number.isFinite(item.operation_ms)?'耗时 '+Math.round(item.operation_ms)+' ms':item.manual ? '含确认 '+(item.click_ms/1000).toFixed(1)+' 秒' : '点击 '+Math.round(item.click_ms)+' ms';
    note.textContent=item.route+' · '+ms+(item.route==='截图定位'?' · 目标窗口已核实落点':' · 界面变化已核验');
    if(item.initial)note.textContent+=' · '+item.speed+' 像素/秒';
    if(item.reused_screen)note.textContent+=' · 已复用同图前缀';
    if(item.retried)note.textContent+=' · 复看一次';
    if(item.link_verified)note.textContent+=' · 已核对链接原文和实际行框';
    if(item.border_only)note.textContent+=' · 已核对悬停后的内框';
    if(item.hover_check==='subpixel')note.textContent+=' · 已核对悬停后的文字宽度';
    if(item.after && item.trusted && Number.isFinite(item.verified_ms)){
      const loaded=Math.max(0,item.verified_ms-item.click_ms);
      if(loaded>=0)note.textContent+=' · 点击后核验 '+Math.round(loaded)+' ms';
      const next=document.createElement('span');
      next.textContent=item.after;
      li.append(name,note,next);
    }else{li.append(name,note);}
    log.append(li);
  }
}
function drawLens(frame,x,y) {
  const canvas=$('closeup'),ctx=canvas.getContext('2d'), w=canvas.width,h=canvas.height;
  ctx.fillStyle='#dce5e8';
  ctx.fillRect(0,0,w,h);
  ctx.imageSmoothingEnabled=false;
  const zoom=3;
  ctx.drawImage(frame,w/2-(x+.5)*zoom,h/2-(y+.5)*zoom,frame.naturalWidth*zoom,frame.naturalHeight*zoom);
  ctx.save();
  ctx.translate(w/2,h/2);
  ctx.beginPath();
  for(let i=0;i<4;i++){
    ctx.moveTo(8,0);ctx.lineTo(24,0);
    ctx.rotate(Math.PI/2);
  }
  ctx.lineWidth=8;ctx.strokeStyle='white';ctx.stroke();
  ctx.lineWidth=5;ctx.strokeStyle='#d94312';ctx.stroke();
  ctx.restore();
  $('lens').hidden=false;
}
async function refresh(wait=false){
  if(requestRunning||closing)return;
  requestRunning=true;
  try{
    const s=wait&&version>=0 ? await call('wait',{version}) : await call('state');
    if(closing)return;
    version=s.version;
    busy=s.busy||uploading; pending=s.pending;
    activeTurn=s.redirect||'';
    $('switchCommand').hidden=!s.following||s.photo||s.practice||!s.verified||s.controls;
    $('redirect').disabled=!activeTurn||replacing;
    $('prior').textContent=s.previous_issued?'已换令，上一条曾提交 '+s.previous_issued+' 次点击。'
      :'可提前写好新指令。旧任务结束前点「改令」，未提交的步骤会取消。';
    if(lastSelected==='photo'&&!s.photo)resetFile();
    $('photoBox').hidden=$('scaleBox').hidden=!s.photo;
    $('scale').disabled=busy;
    $('photoFile').disabled=busy;
    $('upload').disabled=busy||!$('photoFile').files.length;
    $('actionTitle').textContent=s.photo?'想找哪里？':'想做什么？';
    $('commandLabel').textContent=s.photo?'请描述一个目标。此模式不会点击，也不会打开应用。':'输入指令，可用「然后」连接多个动作';
    $('verb').textContent=s.photo?'标出位置':'执行指令';
    $('trail').hidden=$('choices').hidden=s.photo;
    hasText=!!s.scratch;
    lastSelected=s.selected||'';
    $('allow').disabled=!pending;
    $('send').disabled=busy||(s.photo&&!s.loaded);
    $('home').disabled=busy;
    $('home').textContent=s.photo?'清空截图':s.practice?'重新开始':s.native?'收起菜单':'返回首页';
    const list=Object.entries(s.workspaces||{});
    $('chooser').hidden=!list.length;
    if(list.length && !$('workspace').options.length){
      for(const [key,label] of list) $('workspace').add(new Option(label,key));
    }
    $('workspace').disabled=busy;
    if(!busy && s.selected && $('workspace').value!==s.selected)$('workspace').value=s.selected;
    $('visual').hidden=!s.model||s.practice||s.photo;
    $('method').disabled=busy;
    $('checked').disabled=$('checked').hidden=!s.can_verify;
    $('checked').textContent=s.review_ready?'MiniSkydive · 看图定位与模型复核':'截图 · 原文核验后点击';
    $('controls').disabled=$('controls').hidden=!s.can_verify||!s.review_ready;
    $('method').value=s.controls?'controls':s.verified?'checked':s.vision?'confirm':'text';
    $('how').textContent=s.controls
      ?'用引号给出 1 至 5 个唯一的控件原文。按页面或无障碍控件定位并点击，模型只复核结果。'
      :s.verified
      ?(s.review_ready?'请用引号指定 1 至 5 个可见控件。唯一名称和模型落点一致才会点击，最后复核截图。'
        :'原文唯一且模型位置一致时自动点击。其他建议仍需确认。')
      :s.vision?'模型只看截图定位，每一步都由你确认后再点击。'
        :'按可见原文直接操作。描述意图时，由模型提议，你来确认。';
    $('taskTotal').textContent=s.current.total_ms?'总计 '+(s.current.total_ms/1000).toFixed(2)+' 秒':'';
    $('command').readOnly=busy;
    $('append').disabled=busy;
    $('status').textContent=s.current.state;
    $('title').textContent=s.title;
    $('site').textContent=s.site;
    $('mode').textContent=s.mode;
    $('model').textContent=s.model ? s.model+' · '+(s.ready?'已加载':'首次需要时加载') : '本次未启用模型';
    $('hint').textContent=s.current.message ||
      (s.current.total_ms ? '总用时 '+(s.current.total_ms/1000).toFixed(2)+' 秒，含确认和结果复核。'
       : s.current.task ? '第 '+s.current.step+' 步　'+s.current.task : '按原文点击时使用引号。点击下方选项可填入指令。');
    logEvents(s.events);
    if(s.revision!==revision){
      const blob=await call('image');
      if(closing)return;
      if(url) URL.revokeObjectURL(url);
      $('frame').src=url=URL.createObjectURL(blob);
      revision=s.revision;
      refreshOptions(s);
    }
    globalThis.paintSpeech?.(s);
    if(s.photo && s.current.state==='待命'){
      $('hint').textContent=s.loaded?'圆点只表示模型预测。若内容很密集，可以裁小后重试。':'选择一张不含敏感内容的截图，点击发送后再描述目标。';
    }
    if(s.vision && !s.practice && !s.photo && s.current.state==='待命'){
      $('hint').textContent=s.verified&&s.can_verify
        ?(s.review_ready?'点击示例或可见选项填入指令。要按意图查找、滚动或输入文字，请切回日常。'
          :'引号内的原文唯一且与落点一致时，自动点该位置。描述意图时仍需逐步确认。')
        :'模型先从截图提出坐标，再核对控件范围与名称。确认后点击标记处。';
    }
    if(s.site.startsWith('mousepad') && s.current.state==='待命' && !s.vision){
      $('hint').textContent='可用引号输入或追加文字，按原样读回复核。这里是空白临时文档，关闭窗口后内容会消失。';
    }
    if(s.selected==='motion'&&s.current.state==='待命'){
      $('hint').textContent='在独立练习窗口点移动的蓝、红、绿或紫色方块。白点表示视觉定位，黄点表示跟踪后实际点击。';
    }else if(s.practice && s.current.state==='待命'){
      $('hint').textContent=s.model?'目标会在独立窗口随机出现。模型只拿到截图，点击后由窗口核对。首次编译需要几秒。':'动态视觉练习需要开启模型。';
    }
    $('confirm').hidden=!pending;
    const preview=s.photo&&s.current.state==='只读建议'&&s.current.xy;
    $('marker').hidden=!pending&&!preview;
    if(!preview){
      $('frame').onload=null;
      if(!$('lens').hidden){
        $('lens').hidden=true;
        $('closeup').getContext('2d').clearRect(0,0,640,300);
      }
    }
    if((pending||preview)&&s.current.xy){
      const action=s.current, [x,y]=action.xy;
      $('proposal').textContent='建议点击「'+action.name+'」';
      const more=action.alternatives?.length ? ' 其他候选有 '+action.alternatives.join('、')+'。' : '';
      $('detail').textContent='检查画面上的圆点。只确认本次点击，90 秒后失效。'+more;
      const rev=revision;
      const place=()=>{
        if(closing||rev!==revision||!$('frame').naturalWidth)return;
        if(preview)drawLens($('frame'),x,y);
        $('marker').style.left=x/$('frame').naturalWidth*100+'%';
        $('marker').style.top=y/$('frame').naturalHeight*100+'%';
      };
      $('frame').onload=place;
      if($('frame').complete)place();
    }
  }catch(e){
    if(closing)return;
    version=-1;
    $('status').textContent='未连接';
    $('hint').textContent=e.message;
    $('send').disabled=true;
    busy=true;
  }finally{requestRunning=false;}
}
async function action(op,body){
  try{
    await call(op,body);
    await refresh();
    return true;
  }catch(e){if(!closing)$('hint').textContent=e.message;return false;}
}
$('redirect').onclick=async ()=>{
  const text=$('newCommand').value.trim(), turn=activeTurn;
  if(!text||!turn||replacing||closing)return;
  replacing=true;
  $('redirect').disabled=true;
  const ok=await action('redirect',{text,turn});
  if(ok && $('newCommand').value.trim()===text)$('newCommand').value='';
  replacing=false;
  $('redirect').disabled=!activeTurn;
};
$('send').onclick=()=>{
  const text=$('command').value.trim();
  if(!text || busy) return;
  busy=true;
  $('send').disabled=true;
  action('run',{text,revision,level:lastSelected==='photo'?$('scale').value:'direct'});
};
$('frame').addEventListener('load',()=>{
  const f=$('frame');
  if(!closing && f && f.naturalHeight)f.parentElement.style.setProperty('--ratio',String(f.naturalWidth/f.naturalHeight));
});
$('method').onchange=()=>{
  if(busy)return;
  busy=true;
  $('method').disabled=$('send').disabled=true;
  const mode=$('method').value;
  action('mode',{vision:mode!=='text',verified:mode==='checked'||mode==='controls',controls:mode==='controls',revision});
};
$('home').onclick=()=>{resetFile();action('home',{revision});};
$('workspace').onchange=()=>{
  if(busy)return;
  if(hasText&&!confirm('切换窗口将丢弃本次编辑的临时文字，确定要切换吗？')){
    $('workspace').value=lastSelected;
    return;
  }
  busy=true;
  $('command').value='';
  $('append').checked=false;
  $('workspace').disabled=$('send').disabled=true;
  action('switch',{name:$('workspace').value,revision,discard:hasText});
};
$('stop').onclick=()=>{
  resetFile();
  $('allow').disabled=true;
  $('send').disabled=true;
  action('stop');
};
window.addEventListener('pagehide',()=>{
  if(!token || closing || !busy || version<0)return;
  fetch('/api/stop',{method:'POST',credentials:'omit',cache:'no-store',keepalive:true,
    headers:{'X-Session':token}}).catch(()=>{});
});
$('allow').onclick=()=>action('confirm',{id:pending,allow:true});
$('deny').onclick=()=>action('confirm',{id:pending,allow:false});
$('close').onclick=async()=>{
  if(!confirm(hasText?'结束会丢弃临时文字，确定要退出吗？':'确定结束桌面助手并关闭临时窗口？')) return;
  if(closing)return;
  closing=true;
  try{
    await call('close');
  }catch(e){
    closing=false;
    $('hint').textContent=e.message;
    schedule(250);
    return;
  }
  uploadId++;
  if(url)URL.revokeObjectURL(url);
  sessionStorage.removeItem('miniSession');
  document.body.replaceChildren();
  const p=document.createElement('p');
  p.style.cssText='margin:18vh auto;text-align:center';
  p.textContent='本次助手已退出，可以关闭标签页。';
  document.body.append(p);
};
document.addEventListener('keydown',e=>{
  if(closing)return;
  if(e.key==='Escape'){e.preventDefault();$('stop').click();}
  if(e.key==='Enter' && e.target===$('command') && !e.shiftKey && !e.isComposing){
    e.preventDefault();$('send').click();
  }
});
let uploadId=0, uploading=false;
const resetFile=()=>{
  uploadId++;
  uploading=false;
  $('photoFile').value='';
  $('upload').disabled=true;
  $('uploadNote').removeAttribute('data-error');
  $('uploadNote').textContent='支持 PNG、JPEG 和 WebP。仅选择文件不会上传。';
};
$('photoFile').onchange=()=>{
  $('upload').disabled=busy||uploading||!$('photoFile').files.length;
  $('uploadNote').textContent='点击发送后，浏览器会移除文件名和图片元数据再上传。';
  $('uploadNote').removeAttribute('data-error');
};
async function jpegForSession(file){
  if(!file||!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>16000000){
    throw Error('请选择 16 MB 以内的 PNG、JPEG 或 WebP 图片。');
  }
  const source=await createImageBitmap(file);
  const w=source.width,h=source.height;
  try{
    if(Math.min(w,h)<128||Math.max(w,h)>Math.min(w,h)*4||w*h>36000000){
      throw Error('截图太小或过长，请裁剪后再试。');
    }
    const ratio=Math.min(1,3840/Math.max(w,h),Math.sqrt(8200000/(w*h)));
    const canvas=document.createElement('canvas');
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(source,0,0,canvas.width,canvas.height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',0.95));
    if(!blob||blob.size>5000000)throw Error('转换后的图片过大，请缩小范围。');
    return blob;
  }finally{source.close();}
}
$('upload').onclick=async()=>{
  if(busy||uploading||lastSelected!=='photo'||!$('photoFile').files.length)return;
  const id=++uploadId, rev=revision;
  uploading=true;
  $('upload').disabled=$('photoFile').disabled=$('send').disabled=$('workspace').disabled=true;
  $('uploadNote').textContent='正在处理图片…';
  try{
    const body=await jpegForSession($('photoFile').files[0]);
    if(id!==uploadId||lastSelected!=='photo'||revision!==rev)return;
    const reply=await fetch('/api/photo',{
      method:'POST',credentials:'omit',cache:'no-store',body,
      headers:{'Content-Type':'image/jpeg','X-Session':token,'X-Revision':String(rev)}
    });
    if(closing || id!==uploadId)return;
    if(!reply.ok)throw Error('上传失败，请检查图片大小、会话和窗口状态。');
    resetFile();
  }catch(e){
    if(closing || id!==uploadId)return;
    $('uploadNote').textContent=e.message;
    $('uploadNote').setAttribute('data-error','');
  }finally{
    uploading=false;
    await refresh();
  }
};

let nextPoll;
function schedule(delay){
  clearTimeout(nextPoll);
  if(!closing)nextPoll=setTimeout(loop,delay);
}
async function loop(){
  await refresh(true);
  schedule(version<0?950:requestRunning?60:10);
}
loop();
