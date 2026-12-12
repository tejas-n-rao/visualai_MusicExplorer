export default function(component) {
  const {parentElement, data, setTriggerValue} = component;
  const root = parentElement.querySelector('.music-grid');
  const error = parentElement.querySelector('.playback-error');
  const controller = player();
  root.classList.toggle('hover-overlay', Boolean(data.hover_overlay));
  const visible = new Set(data.tiles.map(tile => tile.track_id));
  controller.sync('collection', visible, data.epoch);
  const image = document.createElement('img');
  image.className = 'grid-image'; image.src = data.image;
  image.width = data.width; image.height = data.height;
  image.alt = data.hover_overlay ? 'Spectrogram grid. Focus or hover a tile for song details.' : 'Music metadata canvas. Select a tile to inspect it.';
  root.replaceChildren(image);
  const controls = [];

  // Transparent tile controls sit over the exact cells of the Pillow canvas.
  for (const tile of data.tiles) {
    const area = document.createElement('div');
    area.className = 'tile-area'; area.dataset.trackId = tile.track_id;
    for (const property of ['left', 'top', 'width', 'height']) area.style[property] = `${tile[property]}%`;
    const select = document.createElement('button');
    select.className = 'tile-select'; select.type = 'button';
    select.setAttribute('aria-label', `Select${tile.audio_url ? ' and play' : ''} ${tile.title} by ${tile.artist || 'unknown artist'}`);
    const bar = document.createElement('div'); bar.className = 'tile-controls';
    const play = document.createElement('button'); play.className = 'play'; play.type = 'button';
    const stop = document.createElement('button'); stop.className = 'stop'; stop.type = 'button'; stop.textContent = '■';
    stop.setAttribute('aria-label', `Stop ${tile.title}`); stop.title = 'Stop and return to the start';
    const clock = document.createElement('span'); clock.className = 'tile-time';
    if (data.hover_overlay) {
      const metadata = document.createElement('div'); metadata.className = 'tile-overlay-label';
      const title = document.createElement('strong'); title.textContent = tile.title;
      const artist = document.createElement('span'); artist.textContent = tile.artist || 'Artist unavailable';
      metadata.append(title, artist); area.append(metadata);
    }
    const toggle = () => {
      if (tile.audio_url) controller.toggle(tile, 'collection');
      if (data.selected_id !== tile.track_id) setTriggerValue('selected', tile.track_id);
    };
    select.onclick = toggle; play.onclick = toggle;
    stop.onclick = () => { if (controller.track?.track_id === tile.track_id) controller.stop(); };
    bar.append(play, stop, clock); area.append(select);
    if (tile.audio_url) area.append(bar);
    root.append(area);
    controls.push({tile, area, play, stop, clock});
  }
  const update = () => {
    error.textContent = controller.track?.context === 'collection' ? controller.error : '';
    for (const {tile, area, play, stop, clock} of controls) {
      const active = controller.track?.track_id === tile.track_id;
      const playing = active && !controller.audio.paused && !controller.audio.ended;
      area.dataset.selected = String(active || data.selected_id === tile.track_id);
      area.dataset.playing = String(playing);
      play.textContent = playing ? 'Pause' : 'Play';
      play.setAttribute('aria-label', `${playing ? 'Pause' : 'Play'} ${tile.title}`);
      play.disabled = !tile.audio_url; stop.disabled = !active;
      clock.textContent = `${time(active ? controller.audio.currentTime : 0)} / ${time(tile.duration)}`;
    }
  };
  controller.listeners.add(update); update();
  // Rerenders remove listeners, not the shared audio element.
  return () => controller.listeners.delete(update);
}
