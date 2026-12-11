export default function({parentElement,data}) {
  const root=parentElement.querySelector('.recording-table');
  const controller=player();
  controller.sync(data.context,new Set(data.rows.map(row=>row.track_id)),data.epoch);
  const table=document.createElement('table');
  const caption=document.createElement('caption');caption.textContent=data.title;table.append(caption);
  const header=document.createElement('tr');
  for(const label of [...data.columns,'Preview']) {
    const th=document.createElement('th');th.scope='col';th.textContent=label;header.append(th);
  }
  const head=document.createElement('thead');head.append(header);table.append(head);
  const body=document.createElement('tbody'), controls=[];
  for(const row of data.rows) {
    const tr=document.createElement('tr');tr.dataset.trackId=row.track_id;
    for(const key of data.columns) {
      const td=document.createElement('td'),value=row.cells[key];
      td.textContent=typeof value==='number'&&!Number.isInteger(value)?value.toFixed(3):String(value??'');tr.append(td);
    }
    const cell=document.createElement('td'),bar=document.createElement('div');bar.className='preview-controls';
    const play=document.createElement('button');play.type='button';play.className='row-play';
    const stop=document.createElement('button');stop.type='button';stop.textContent='Stop';stop.setAttribute('aria-label',`Stop ${row.title}`);
    const clock=document.createElement('span');clock.className='preview-time';
    play.onclick=()=>{
      controller.toggle(row,data.context);
      if(!controller.audio.paused) {
        window.dispatchEvent(new CustomEvent('music-genome-preview',{detail:controller.audio}));
        document.querySelectorAll('audio').forEach(audio=>{if(audio!==controller.audio)audio.pause();});
      }
    };
    stop.onclick=()=>{if(controller.track?.track_id===row.track_id)controller.stop();};
    bar.append(play,stop,clock);cell.append(bar);tr.append(cell);body.append(tr);
    controls.push({row,tr,play,stop,clock});
  }
  table.append(body);
  const error=document.createElement('p');error.className='preview-error';error.setAttribute('role','status');
  root.replaceChildren(table,error);
  const update=()=>{
    for(const {row,tr,play,stop,clock} of controls) {
      const active=controller.track?.track_id===row.track_id;
      const playing=active&&!controller.audio.paused&&!controller.audio.ended;
      tr.dataset.playing=String(playing);
      play.textContent=playing?'Pause':'Play';play.setAttribute('aria-label',`${playing?'Pause':'Play'} ${row.title}`);
      play.disabled=!row.audio_url;stop.disabled=!active;
      clock.textContent=`${time(active?controller.audio.currentTime:0)} / ${time(row.duration)}`;
    }
    error.textContent=controller.track?.context===data.context?controller.error:'';
  };
  const pauseOther=event=>{if(event.detail!==controller.audio)controller.audio.pause();};
  window.addEventListener('music-genome-preview',pauseOther);
  controller.listeners.add(update);update();
  return ()=>{
    controller.listeners.delete(update);window.removeEventListener('music-genome-preview',pauseOther);
    queueMicrotask(()=>{if(!root.isConnected&&controller.track?.context===data.context)controller.stop(true);});
  };
}
