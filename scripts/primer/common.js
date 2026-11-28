// Ladder explorer: buttons choose a level; diagram layers with data-on="0 2" show only at those levels;
// matrix columns with data-col="n" are highlighted; window.onLevel[id](n) lets a page redraw.
(function(){
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  window.onLevel = window.onLevel || {};
  document.querySelectorAll('.lx').forEach(lx => {
    const btns = [...lx.querySelectorAll('.bar button[data-l]')];
    const play = lx.querySelector('.bar .play');
    let timer = null;
    function set(n){
      btns.forEach(b => b.setAttribute('aria-selected', String(b.dataset.l === String(n))));
      lx.querySelectorAll('.panel').forEach(p => p.classList.toggle('on', p.dataset.l === String(n)));
      lx.querySelectorAll('[data-on]').forEach(el => el.classList.toggle('off', !el.dataset.on.split(' ').includes(String(n))));
      document.querySelectorAll(`table.mx[data-for="${lx.id}"] [data-col]`).forEach(c => c.classList.toggle('cur', c.dataset.col === String(n)));
      if (window.onLevel[lx.id]) window.onLevel[lx.id](n);
      lx.dataset.level = n;
    }
    function stop(){ if (timer){ clearInterval(timer); timer = null; play.textContent = '▶ Step through'; } }
    btns.forEach(b => b.addEventListener('click', () => { stop(); set(b.dataset.l); }));
    if (play) play.addEventListener('click', () => {
      if (timer){ stop(); return; }
      let n = 0; set(n); play.textContent = '■ Stop';
      timer = setInterval(() => { n++; if (n >= btns.length){ stop(); return; } set(n); }, reduce ? 6000 : 4200);
    });
    set(lx.dataset.start || 0);
  });
  document.querySelectorAll('.copy[data-copy]').forEach(b => b.addEventListener('click', () => {
    const el = document.getElementById(b.dataset.copy);
    const txt = el.innerText.trim();
    const done = () => { b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy text', 1600); };
    try {
      navigator.clipboard.writeText(txt).then(done, () => sel(el));
    } catch (e) { sel(el); }
    function sel(node){ const r = document.createRange(); r.selectNodeContents(node); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = 'Selected, press Ctrl+C'; }
  }));
})();
