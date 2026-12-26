(() => {
  if (window.top !== window || window.__mini) return;
  let armed = null;
  let cancelled = false;
  const compact = value => String(value || '').replace(/\s+/g, ' ').trim();
  const kinds = {
    A: 'link', BUTTON: 'button', SUMMARY: 'button', INPUT: 'textbox', SELECT: 'combobox', TEXTAREA: 'textbox'
  };
  const roles = new Set([
    'link','button','tab','menuitem','menuitemcheckbox','menuitemradio','switch','option',
    'checkbox','radio','treeitem','togglebutton','textbox','searchbox','combobox'
  ]);
  function read(el, root) {
    const role = el.getAttribute('role')?.toLowerCase() || kinds[el.tagName];
    if (!roles.has(role) || el.matches(':disabled,[aria-disabled=true],[aria-hidden=true]')) return;
    if (el.closest('[inert],[aria-hidden=true]')) return;
    if (el.tagName === 'A' && !el.hasAttribute('href')) return;
    if (el.tagName === 'INPUT' && ['hidden','password','file','submit','reset'].includes(el.type)) return;
    if (el.hasAttribute('download') || el.closest('form') || el.hasAttribute('form')) return;
    // Filter distant content before asking the layout engine for text or per-line geometry.
    const bounds = el.getBoundingClientRect();
    if (bounds.bottom < 0 || bounds.right < 0 || bounds.top >= innerHeight || bounds.left >= innerWidth) return;
    const tags = (el.getAttribute('aria-labelledby') || '').split(/\s+/)
      .map(id => id && document.getElementById(id)?.textContent).filter(Boolean);
    const name = compact(tags.join(' ') || el.getAttribute('aria-label') || el.innerText ||
      el.getAttribute('title') || el.querySelector('img[alt]')?.alt || el.getAttribute('placeholder'));
    if (!name || name.length > 255) return;
    const rects = [bounds, ...el.getClientRects()];
    for (const r of rects) {
      const x = Math.round(r.left + r.width / 2), y = Math.round(r.top + r.height / 2);
      if (x < 1 || y < 1 || x >= innerWidth || y >= innerHeight || r.width < 2 || r.height < 2) continue;
      if (!el.contains(root.elementFromPoint(x, y)) || getComputedStyle(el).opacity === '0') continue;
      return {name, role, xy:[x,y], href:el.href || '', rect:[r.left,r.top,r.right,r.bottom],
        state:el.getAttribute('aria-pressed') || el.getAttribute('aria-expanded') ||
          el.getAttribute('aria-selected') || '', newTab: el.target === '_blank'};
    }
  }
  function scan() {
    const controls = [], roots = [document];
    for (const root of roots) {
      const walk = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
      for (let el = walk.nextNode(); el; el = walk.nextNode()) {
        if (el.shadowRoot) roots.push(el.shadowRoot);
      }
      for (const el of root.querySelectorAll('a, button, summary, textarea, input, select, [role]')) {
        const view = read(el, root);
        if (view) controls.push({el,view});
      }
    }
    return controls;
  }
  function snapshot() {
    const items = scan().map(v => v.view);
    let h = 2166136261;
    const content = JSON.stringify([location.href, scrollX, scrollY, document.body?.innerText, items]);
    for (let i=0;i<content.length;i++) h = Math.imul(h ^ content.charCodeAt(i), 16777619);
    return {items, url:location.href, title:document.title, stamp:String(h >>> 0)};
  }
  // An inline link may consist of several visible lines. The bounding rectangle alone can include empty
  // space or overlap another link. Check the exact node at both points and the real line rectangles.
  function linkAt(item, point, expected = null) {
    const inside = p => Array.isArray(p) && p.length === 2 && p.every(Number.isInteger) &&
      p[0] > 0 && p[1] > 0 && p[0] < innerWidth && p[1] < innerHeight;
    if (cancelled || !inside(point) || !inside(item.xy) || item.role !== 'link' || !item.href || item.newTab) return false;
    const hit = p => document.elementFromPoint(...p)?.closest(
      'a[href],button,summary,input,select,textarea,[role],[tabindex],[contenteditable],label,iframe,object'
    );
    const el = hit(item.xy);
    if (!el || el.tagName !== 'A' || el.getRootNode() !== document || (expected && el !== expected)) return false;
    if (el !== hit(point) || el.hasAttribute('download') || el.isContentEditable ||
        (el.target && el.target.toLowerCase() !== '_self')) return false;
    const view = read(el, document);
    if (!view || view.role !== item.role || view.href !== item.href || view.name !== item.name ||
        view.state !== item.state || view.newTab !== item.newTab || !Array.isArray(item.rect) ||
        !view.rect.every((v,i) => v === item.rect[i]) || !view.xy.every((v,i) => v === item.xy[i])) return false;
    const [x,y] = point;
    return Array.from(el.getClientRects()).some(r =>
      r.width >= 2 && r.height >= 2 && r.left <= x && x < r.right && r.top <= y && y < r.bottom
    );
  }
  function innerBorder(el, view, point) {
    if (el.getClientRects().length !== 1 || !linkAt(view, point, el)) return null;
    const css = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const box = [r.left + parseFloat(css.borderLeftWidth), r.top + parseFloat(css.borderTopWidth),
      r.right - parseFloat(css.borderRightWidth), r.bottom - parseFloat(css.borderBottomWidth)];
    const [x,y] = point;
    if (!box.every(Number.isFinite) || x < box[0] || y < box[1] || x >= box[2] || y >= box[3]) return null;
    return box;
  }
  function borderOnly(el, before, after, point, box) {
    if (!box || !el.matches(':hover') || before.state !== after.state) return false;
    const current = innerBorder(el, after, point);
    return !!current && current.every((v,i) => v === box[i]) &&
      document.elementFromPoint(...before.xy)?.closest('a[href]') === el;
  }
  function arm(item) {
    if (cancelled) return false;
    // read() accepts a control only if it contains the hit-tested element at its center.
    // Any fresh match at the same center must therefore be on this ancestor chain.
    const matches = [];
    if (!Array.isArray(item.xy) || item.xy.length !== 2 || !item.xy.every(Number.isInteger)) return false;
    let root = document;
    const visited = new Set();
    while (root && !visited.has(root)) {
      visited.add(root);
      const top = root.elementFromPoint(...item.xy);
      for (let el = top; el; el = el.parentElement) {
        const view = read(el, root);
        if (view && view.name === item.name && view.role === item.role && view.href === item.href &&
            view.xy.every((v,i) => v === item.xy[i])) matches.push({view,el});
      }
      root = top?.shadowRoot && top.shadowRoot !== root ? top.shadowRoot : null;
    }
    if (matches.length !== 1) return false;
    const point = item.proposed || matches[0].view.xy;
    if (!Array.isArray(point) || point.length !== 2 || !point.every(Number.isInteger)) return false;
    const [x,y] = point;
    const {view,el} = matches[0];
    if (view.newTab !== item.newTab || !view.rect.every((v,i) => v === item.rect[i])) return false;
    const [l,t,r,b] = view.rect;
    const fragment = item.fragment === true;
    if (fragment) {
      if (!linkAt(view, point, el)) return false;
    } else {
      if (x < l || x >= r || y < t || y >= b || x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) return false;
      if (!el.contains(el.getRootNode().elementFromPoint(x,y))) return false;
    }
    const box = item.checkBorder === true ? innerBorder(el, view, point) : null;
    armed = {view,el,point,fragment,box};
    return true;
  }
  function checkHover() {
    if (cancelled || !armed) return false;
    const {el, view, point, box} = armed;
    if (!el.isConnected || el.tagName !== 'A' || !el.matches(':hover')) return false;
    const latest = read(el, document);
    if (!latest || latest.name !== view.name || latest.role !== view.role || latest.href !== view.href ||
        latest.state !== view.state || latest.newTab !== view.newTab || !linkAt(latest, point, el)) return false;
    const fixed = latest.rect.every((v,i) => v === view.rect[i]) && view.xy.every((v,i) => v === latest.xy[i]);
    if (fixed) return 'fixed';
    if (borderOnly(el, view, latest, point, box)) return 'border';
    // Some fonts expand the last glyph on hover. No translation, shrinking or new integer target is allowed.
    const delta = latest.rect[2] - view.rect[2];
    const inner = innerBorder(el, latest, point);
    if (!box || !inner || !(delta > 0 && delta < 0.5) ||
        ![0,1,3].every(i => view.rect[i] === latest.rect[i] && box[i] === inner[i]) ||
        inner[2] - box[2] !== delta || !view.xy.every((v,i) => v === latest.xy[i])) return false;
    armed = {...armed, view:latest, box:inner};
    return 'subpixel';
  }
  window.addEventListener('click', e => {
    if (!armed) return;
    const {view,el,point,fragment,box} = armed;
    armed = null;
    const latest = read(el, el.getRootNode());
    const same = !cancelled && e.isTrusted && e.composedPath().includes(el) && latest &&
      latest.name === view.name && latest.role === view.role && latest.href === view.href &&
      latest.newTab === view.newTab && point[0] === e.clientX && point[1] === e.clientY;
    const fixed = same && latest.rect.every((v,i) => v === view.rect[i]) &&
      view.xy.every((v,i) => v === latest.xy[i]);
    const border = same && !fixed && borderOnly(el, view, latest, point, box);
    const valid = border || (fixed && (!fragment || linkAt(view, point, el)));
    if (!valid) {
      e.preventDefault();
      e.stopImmediatePropagation();
    }
    window.__miniEvent({trusted:e.isTrusted, ok:!!valid, border:!!border, name:latest?.name || '', xy:[e.clientX,e.clientY]});
  },true);
  window.addEventListener('keydown', e => {
    if (e.isTrusted && e.key === 'Escape') {
      cancelled = true;
      window.__miniEvent({stop:true});
    }
  },true);
  window.__mini = {
    snapshot, arm, linkAt, checkHover, release:() => {armed = null;}, reset:() => {cancelled = false; armed = null;},
    stop:() => {cancelled = true;}
  };
})();
