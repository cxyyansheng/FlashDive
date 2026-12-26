'use strict';
(() => {
  const box=$('voiceBox'), button=$('speak'), hint=$('speechText'), fill=$('speechApply');
  let session=null, voiceTurn='', chosen='', chosenRevision=-1;
  function forget() {
    chosen=''; chosenRevision=-1;
    fill.hidden=true;
  }
  function release(t) {
    clearTimeout(t.limit);
    if(t.audio) {
      t.audio.getTracks().forEach(x=>x.stop());
      t.audio=null;
    }
    if(t.ctx) {
      t.ctx.close().catch(()=>{});
      t.ctx=null;
    }
  }
  function end(t, message, abort=true) {
    if (!t || session!==t) return;
    session=null;
    release(t);
    clearTimeout(t.deadline);
    if (abort && t.id) call('voice_end',{id:t.id}).catch(()=>{});
    button.disabled=false;
    button.textContent='说话并中断';
    button.setAttribute('aria-pressed','false');
    hint.textContent=message;
  }
  function cancel() {
    end(session,'已取消语音输入');
    forget();
  }
  function failed(t) {end(t,'语音不可用或输入已失效。请改用文字。');}
  async function push(t,packet) {
    if(t!==session)return;
    const pcm=btoa(String.fromCharCode(...new Uint8Array(packet.samples.buffer)));
    const seq=t.seq++;
    const x=await call('voice_chunk',{id:t.id,seq,pcm,final:packet.end});
    if(t!==session || x.seq!==seq)return;
    if(x.final) {
      if(x.kind==='candidate' && x.word) {
        chosen='点击“'+x.word+'”';
        chosenRevision=revision;
        fill.hidden=false;
        end(t,'听到「'+x.heard+'」。请核对后填入，再点执行。',false);
      } else if(x.kind==='stop') {
        end(t,'听到停止口令。没有新动作。',false);
      } else {
        end(t,(x.heard?'听到「'+x.heard+'」。':'')+'没有匹配唯一控件，请重说或输入文字。',false);
      }
    } else if(x.heard)hint.textContent='正在听　'+x.heard;
  }
  function finish(t) {
    if(t!==session || !t.node || t.ending)return;
    t.ending=true;
    button.disabled=true;
    hint.textContent='核对中…';
    if(t.audio)t.audio.getTracks().forEach(x=>x.stop());
    t.node.port.postMessage('end');
  }
  async function start() {
    if(closing || document.hidden)return;
    if(session){finish(session);return;}
    forget();
    const t=session={seq:0, queued:Promise.resolve(), place:lastSelected};
    t.deadline=setTimeout(()=>failed(t),13500);
    button.disabled=true;
    hint.textContent='正在中断旧任务，等候麦克风权限…';
    try {
      const ready=call('voice_start',{turn:voiceTurn,revision}).catch(()=>null);
      t.ctx=new AudioContext({sampleRate:16000,latencyHint:'interactive'});
      const resume=t.ctx.resume().then(()=>true,()=>false);
      const info=await ready;
      if(!info)throw Error("start");
      if(session!==t){call('voice_end',{id:info.id}).catch(()=>{});return;}
      t.id=info.id;
      if(!await resume)throw Error("resume");
      if(session!==t)return;
      if(t.ctx.sampleRate!==16000)throw Error('rate');
      await t.ctx.audioWorklet.addModule('/pcm.js');
      if(session!==t)return;
      const audio=await navigator.mediaDevices.getUserMedia({
        video:false,audio:{channelCount:1,noiseSuppression:true,echoCancellation:true}
      });
      if(session!==t || document.hidden) {
        audio.getTracks().forEach(x=>x.stop());
        failed(t); return;
      }
      t.audio=audio;
      t.node=new AudioWorkletNode(t.ctx,'mono-clip',{channelCount:1,channelCountMode:'explicit'});
      t.node.port.onmessage=({data})=>{
        if(t!==session)return;
        if(data.end)release(t);
        t.queued=t.queued.then(()=>push(t,data)).catch(()=>failed(t));
      };
      t.src=t.ctx.createMediaStreamSource(audio);
      t.src.connect(t.node).connect(t.ctx.destination);
      button.disabled=false;
      button.textContent='说完了';
      button.setAttribute('aria-pressed','true');
      hint.textContent='正在听。说完再点一次，最多约 7 秒。';
      t.limit=setTimeout(()=>finish(t),7200);
    } catch { failed(t); }
  }
  button.onclick=start;
  fill.onclick=()=>{
    if(!chosen || busy || closing || chosenRevision!==revision)return;
    const input=$('command');
    if(input.value.trim() && input.value!==chosen && !confirm('用语音候选替换当前未执行的文字吗？'))return;
    input.value=chosen;
    input.focus();
    forget();
    hint.textContent='已填入，尚未执行。';
  };
  for(const item of ['stop','close','send','home','redirect','allow','deny'])
    $(item).addEventListener('click',cancel,true);
  for(const item of ['workspace','method'])$(item).addEventListener('change',cancel,true);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)cancel();});
  window.addEventListener('pagehide',cancel);
  globalThis.paintSpeech=s=>{
    voiceTurn=s.voice_turn||'';
    box.hidden=!s.voice&&!session;
    if(!session)button.disabled=busy&&!voiceTurn;
    if(session&&s.selected&&session.place!==s.selected)cancel();
    if(chosen && chosenRevision!==revision){
      forget();hint.textContent='画面已改变，请重新说话。';
    }
  };
})();
