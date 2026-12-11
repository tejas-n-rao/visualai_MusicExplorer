export default function({parentElement,data}) {
  const root=parentElement.querySelector('.crossfade-player');
  // Reuse the audio element across rerenders so pause/seek state survives.
  const previous=root.querySelector('audio');
  const audio=previous || document.createElement('audio');
  audio.controls=true; audio.preload='metadata';
  if(audio.getAttribute('src')!==data.url) audio.src=data.url;
  audio.setAttribute('aria-label',data.title);
  const heading=document.createElement('div'); heading.className='crossfade-title'; heading.textContent=data.title;
  const now=document.createElement('div'); now.className='crossfade-now';
  const timeline=document.createElement('div'); timeline.className='crossfade-timeline';
  timeline.setAttribute('aria-label','Song timeline; select a segment to seek');
  const status=document.createElement('div'); status.className='crossfade-status';
  const cursor=document.createElement('div'); cursor.className='crossfade-cursor';
  const duration=data.segments.at(-1).end;
  const buttons=data.segments.map((segment,index)=>{
    const button=document.createElement('button'); button.className='crossfade-segment';
    button.style.left=`${100*segment.start/duration}%`;
    button.style.width=`${100*(segment.end-segment.start)/duration}%`;
    button.style.top=`${index%2*10}px`;
    button.textContent=`${index+1}. ${segment.title}`;
    button.title=`${segment.title} · ${segment.artist} · ${segment.start.toFixed(1)}–${segment.end.toFixed(1)} s`;
    button.setAttribute('aria-label',`Seek to ${segment.title}`);
    button.onclick=()=>{audio.currentTime=segment.start;update();};
    timeline.append(button); return button;
  });
  timeline.append(cursor);
  root.replaceChildren(heading,audio,now,timeline,status);
  let frame=null, signature='';
  const cards=new Map();
  function update() {
    const t=Math.min(audio.currentTime,duration);
    const active=data.segments.map((segment,index)=>({segment,index})).filter(({segment})=>t>=segment.start && t<segment.end);
    const nextSignature=active.map(x=>x.index).join(',');
    if(signature!==nextSignature || !now.childElementCount) {
      signature=nextSignature; now.replaceChildren(); cards.clear();
      for(const {segment,index} of active) {
        const card=document.createElement('div');card.className='crossfade-track';card.dataset.trackId=segment.track_id;
        const title=document.createElement('strong');title.textContent=segment.title;
        const artist=document.createElement('small');artist.textContent=segment.artist||'Artist unavailable';
        const meter=document.createElement('div');meter.className='crossfade-gain';
        const bar=document.createElement('span');meter.append(bar);
        const label=document.createElement('small');card.append(title,artist,meter,label);now.append(card);
        cards.set(index,{bar,label});
      }
      if(!active.length) now.textContent=audio.ended?'Playback complete':'Ready';
    }
    for(const {segment,index} of active) {
      let gain=1;
      if(segment.fade_in && t<segment.start+segment.fade_in) gain=(t-segment.start)/segment.fade_in;
      if(segment.fade_out && t>segment.end-segment.fade_out) gain=(segment.end-t)/segment.fade_out;
      gain=Math.max(0,Math.min(1,gain));
      const {bar,label}=cards.get(index);bar.style.width=`${100*gain}%`;
      label.textContent=`${Math.round(100*gain)}% mix gain · ${(t-segment.start).toFixed(1)} s into excerpt`;
    }
    buttons.forEach((button,index)=>button.dataset.active=String(active.some(x=>x.index===index)));
    cursor.style.left=`${100*t/duration}%`;
    status.textContent=`${t.toFixed(1)} / ${duration.toFixed(1)} s · ${audio.ended?'Finished':audio.paused?'Paused':'Playing'}${active.length===2?' · Crossfade position':''}`;
  }
  function animate(){update();if(!audio.paused&&!audio.ended)frame=requestAnimationFrame(animate);}
  function play(){
    // Starting another preview on this page pauses this one.
    window.dispatchEvent(new CustomEvent('music-genome-preview',{detail:audio}));
    document.querySelectorAll('audio').forEach(other=>{if(other!==audio)other.pause();});
    if(frame!==null)cancelAnimationFrame(frame);animate();
  }
  const pauseOther=event=>{if(event.detail!==audio)audio.pause();};
  const stop=()=>audio.pause();
  audio.addEventListener('play',play);
  for(const event of ['timeupdate','seeking','seeked','pause','ended','loadedmetadata'])audio.addEventListener(event,update);
  window.addEventListener('music-genome-preview',pauseOther);
  window.addEventListener('pagehide',stop);
  update();if(!audio.paused)animate();
  return ()=>{
    if(frame!==null)cancelAnimationFrame(frame);
    audio.removeEventListener('play',play);
    for(const event of ['timeupdate','seeking','seeked','pause','ended','loadedmetadata'])audio.removeEventListener(event,update);
    window.removeEventListener('music-genome-preview',pauseOther);window.removeEventListener('pagehide',stop);
    // Rerenders retain the element; removing a tab pauses it after DOM reconciliation.
    queueMicrotask(()=>{if(!audio.isConnected)audio.pause();});
  };
}
