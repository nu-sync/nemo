'use strict';
const byId = id => document.getElementById(id);
const scenes = byId('scenes');
const seek = byId('seek');
const play = byId('play');
const compare = byId('compare');
const designs = window.PREVIEW?.designs || [];
const light = document.querySelector('input[value="light"]');
const dark = document.querySelector('input[value="dark"]');
const error = byId('error');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const theme = matchMedia('(prefers-color-scheme: dark)');
const options = new URLSearchParams(location.search);
if (!designs.length || !designs.every(name => window.PREVIEW?.sizes?.[name])) {
  error.hidden = false;
  error.textContent = 'The native preview frames are unavailable. Keep the frames folder next to this page.';
} else {
  start(window.PREVIEW);
}

function start({fps, count, stages, sizes}) {
  const duration = count / fps;
  const chapterFrames = stages.map(([seconds]) => Math.round(seconds * fps));
  const cue = name => stages.find(([,label]) => label === name)?.[0] ?? duration;
  const visible = [[0,cue('Quick stop') + 0.05], [cue('Restart'),cue('Complete')]];
  let playing = !(reduced.matches || options.has('pause')), resumeAfterSeek = false;
  const startTime = options.has('t') ? Number(options.get('t')) || 0 : playing ? 1.6 : Math.max(0, cue('Quick stop') - 0.8);
  let frame = Math.max(0,Math.min(count - 1,Math.round(startTime * fps)));
  let selected = designs.find(name => name.toLowerCase() === options.get('design')?.toLowerCase()) || designs[0];
  let edge = options.get('edge')?.toLowerCase() === 'top' ? 'Top' : 'Bottom', all = options.has('all');
  let origin = null, handle = 0, views = [], currentChapter = -1;
  const time = byId('elapsed');
  const clock = time => Math.floor(time / 60) + ':' + (time % 60).toFixed(1).padStart(4,'0');
  byId('duration').textContent = clock(duration);
  seek.max = count - 1;
  seek.value = frame;
  dark.checked = options.has('theme') ? options.get('theme') === 'dark' : theme.matches;
  light.checked = !dark.checked;
  document.body.classList.toggle('dark', dark.checked);
  document.querySelector('input[value="'+edge+'"]').checked = true;
  document.body.dataset.edge = edge;

  const buttons = designs.map((name,i) => {
    const button = document.createElement('button');
    button.textContent = name;
    if (i < 10) {
      const shortcut = String((i+1) % 10);
      button.title = name + ' (' + shortcut + ')';
      button.setAttribute('aria-keyshortcuts', shortcut);
    }
    button.onclick = () => select(name);
    byId('designs').appendChild(button);
    return button;
  });
  const chapters = stages.map(([time,name], i) => {
    const button = document.createElement('button');
    button.textContent = name;
    button.title = 'Jump to ' + clock(time);
    button.onclick = () => go(chapterFrames[i]);
    byId('chapters').appendChild(button);
    return button;
  });

  // Each stage only decodes a bounded window from the same native timeline.
  // Use a stationary backing store, so text growth cannot move the pinned edge.
  class Scene {
    constructor(name) {
      this.name = name;
      this.base = 'frames/' + name + '-' + edge + '/';
      this.files = new Map();
      this.drawn = -1;
      this.frame = -1;
      this.edge = edge;
      this.closed = false;
      const div = document.createElement(all ? 'button' : 'div');
      div.className = 'scene';
      if (all) {
        div.setAttribute('aria-label', 'View ' + name + ' alone');
        div.onclick = () => select(name);
      } else {
        div.setAttribute('role', 'img');
        div.setAttribute('aria-label', name + ' recording preview at the ' + edge.toLowerCase() + ' edge');
      }
      const canvas = document.createElement('canvas');
      // The PNG already includes the native translucent fill. Recreate the
      // desktop blur underneath it, since AppKit samples the real desktop live.
      if (name === 'Quartz') {
        this.lens = document.createElement('div');
        this.lens.className = 'lens';
        div.appendChild(this.lens);
      }
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      div.appendChild(canvas);
      if (all) {
        const caption = document.createElement('span');
        caption.textContent = name;
        div.appendChild(caption);
      }
      scenes.appendChild(div);
      this.box = div;
      this.observer = new ResizeObserver(() => this.resize());
      this.observer.observe(div);
      this.resize();
      this.active = !all || !playing;
      if (all) {
        // Only keep a decode buffer for the rows on screen and the next row.
        this.visibility = new IntersectionObserver(([entry]) => {
          this.active = entry.isIntersecting;
          if (this.active) this.show(frame);
          else if (playing) this.files.clear();
        }, {rootMargin:'280px 0px'});
        this.visibility.observe(div);
      }
    }
    close() {
      this.closed = true;
      this.observer.disconnect();
      this.visibility?.disconnect();
      this.files.clear();
      this.box.remove();
    }
    resize() {
      // Use the largest rendered draft for the whole timeline. As text grows,
      // the recording row stays pinned and the type keeps its original size.
      const [maxWidth,maxHeight] = sizes[this.name];
      const width = this.box.clientWidth;
      if (!width || width === this.width) return;
      this.width = width;
      this.scale = Math.min(1, (width - 24)/maxWidth);
      this.inset = Math.round(36 * this.scale * 2);
      const w = Math.ceil(maxWidth*this.scale);
      const h = Math.ceil(maxHeight*this.scale + this.inset/2);
      const height = (h + (all ? 48 : 28)) + 'px';
      this.box.style.setProperty('--draft-height', height);
      this.canvas.width = w*2;
      this.canvas.height = h*2;
      this.canvas.style.width = w + 'px';
      this.canvas.style.height = h + 'px';
      this.drawn = -1;
      this.draw();
    }
    request(index) {
      if (this.files.has(index)) return;
      const img = new Image();
      const record = {ready:false, img};
      this.files.set(index,record);
      img.decoding = 'async';
      img.src = this.base + String(index).padStart(4,'0') + '.png';
      img.decode().then(() => {
        record.ready = true;
        if (!this.closed && index === this.frame) this.draw();
      }).catch(() => {
        if (!this.closed && this.files.get(index) === record) {
          error.hidden = false;
          error.textContent = 'Couldn’t load the native frames for ' + this.name + '. Reload the page after the export finishes.';
        }
      });
    }
    show(index) {
      if (!this.active && playing) return;
      if (this.frame === index && this.files.has(index)) return;
      this.frame = index;
      this.request(index);
      this.draw();
      const ahead = playing && !resumeAfterSeek ? (all ? 7 : 12) : 1;
      for (let n=1; n<=ahead; n++) this.request((index+n)%count);
      for (const k of this.files.keys()) {
        const delta = (k-index+count)%count;
        if (delta>ahead && delta<count-3) this.files.delete(k);
      }
    }
    draw() {
      const source = this.files.get(this.frame);
      if (!source?.ready || this.frame === this.drawn) return;
      const {width,height} = this.canvas;
      const density = source.img.naturalWidth > sizes[this.name][0] * 1.5 ? 2 : 1;
      const w = Math.round(source.img.naturalWidth * this.scale * 2 / density);
      const h = Math.round(source.img.naturalHeight * this.scale * 2 / density);
      const y = this.edge === 'Top' ? this.inset : height - h - this.inset;
      if (this.lens) {
        const lens = this.lens.style;
        lens.width = w/2 + 'px';
        lens.height = h/2 + 'px';
        lens.borderRadius = this.scale*20 + 'px';
        lens[this.edge.toLowerCase()] = this.inset / 2 + 'px';
        const t = (this.frame + 1) / fps;
        const alpha = Math.max(0,...visible.map(([a,b]) => Math.min(1,(t-a)/0.11,(b+0.12-t)/0.12)));
        lens.opacity = alpha;
      }
      this.ctx.clearRect(0,0,width,height);
      this.ctx.drawImage(source.img,Math.round((width-w)/2),y,w,h);
      this.drawn = this.frame;
    }
  }

  function layout() {
    views.forEach(view => view.close());
    error.hidden = true;
    document.body.classList.toggle('compare', all);
    // Keep the time controls with the tabs while scrolling the comparison.
    const controls = document.querySelector('.playback');
    const host = document.querySelector(all ? '.toolbar' : '.player');
    if (controls.parentElement !== host) host.appendChild(controls);
    compare.setAttribute('aria-pressed', all);
    compare.title = all ? 'Return to ' + selected : 'Compare all presets';
    buttons.forEach((button,i) => button.setAttribute('aria-pressed', !all && selected === designs[i]));
    views = (all ? designs : [selected]).map(name => new Scene(name));
    render();
  }
  function select(name) {
    if (selected === name && !all) return;
    selected = name;
    all = false;
    window.scrollTo(0, 0);
    layout();
  }
  function render() {
    views.forEach(view => view.show(frame));
    const chapter = chapterFrames.findLastIndex(f => f<=frame);
    if (chapter !== currentChapter) {
      chapters.forEach((button,i) => button.setAttribute('aria-current', i === chapter));
      currentChapter = chapter;
    }
    const text = clock(frame / fps);
    if (time.textContent !== text) {
      time.textContent = text;
      seek.setAttribute('aria-valuetext', text + ' ' + stages[chapter][1]);
    }
    seek.value = frame;
    seek.style.setProperty('--progress', (frame / (count-1) * 100) + '%');
  }
  function go(n) {
    frame = Math.max(0, Math.min(n, count - 1));
    origin = null;
    render();
  }
  function animate(now) {
    if (origin === null) origin = now - frame * 1000 / fps;
    const next = Math.floor((now-origin)*fps/1000 + 1e-6) % count;
    if (next !== frame) {
      frame = next;
      render();
    }
    handle = requestAnimationFrame(animate);
  }
  function setPlaying(active) {
    playing = active;
    document.body.classList.toggle('playing', playing);
    play.title = (playing ? 'Pause' : 'Play') + ' (Space)';
    play.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    cancelAnimationFrame(handle);
    origin = null;
    if (playing && !document.hidden) handle = requestAnimationFrame(animate);
    if (!playing) render();
  }

  play.onclick = () => setPlaying(!playing);
  byId('replay').onclick = () => {go(0); setPlaying(true)};
  compare.onclick = () => {
    if (all) select(selected);
    else {
      all = true;
      layout();
      const box = views.find(view => view.name === selected).box;
      const toolbar = document.querySelector('.toolbar').offsetHeight;
      window.scrollTo(0, window.scrollY + box.getBoundingClientRect().top - toolbar);
    }
  };
  document.addEventListener('change', e => {
    if (e.target.name === 'theme') document.body.classList.toggle('dark', dark.checked);
    if (e.target.name === 'edge') {
      edge = e.target.value;
      document.body.dataset.edge = edge;
      layout();
    }
  });
  seek.addEventListener('pointerdown', event => {
    resumeAfterSeek = playing;
    seek.setPointerCapture(event.pointerId);
    setPlaying(false);
  });
  seek.addEventListener('lostpointercapture', () => {
    if (resumeAfterSeek) setPlaying(true);
    resumeAfterSeek = false;
  });
  seek.addEventListener('input', () => go(seek.valueAsNumber));
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (/^[0-9]$/.test(event.key)) {
      const name = designs[(Number(event.key)+9)%10];
      if (name) select(name);
    }
    if (event.code === 'Space' && !event.target.matches('input[type=radio],button:focus-visible')) {
      event.preventDefault();
      if (!event.repeat) setPlaying(!playing);
    }
  });
  document.addEventListener('visibilitychange', () => setPlaying(playing));
  reduced.addEventListener('change', () => {if (reduced.matches) setPlaying(false)});
  layout();
  setPlaying(playing);
}
