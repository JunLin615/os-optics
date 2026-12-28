// Compare insertion orders over the native scene. Never edit the plan or its installed prefix.
(function () {
  'use strict';
  const get = id => document.getElementById(id);
  const digits = n => String(n).padStart(2, '0');
  const text = (zh, en) => document.documentElement.lang.startsWith('zh') ? zh : en;

  function start(view) {
    const data = view.doc.sequence;
    const panel = document.createElement('section');
    panel.id = 'sequence';
    // Fixed UI only. Values from the assembly document are assigned as text.
    panel.innerHTML = `
      <div class="seq-title"><strong id="seqHeading"></strong><span id="seqFit"></span></div>
      <div class="seq-choices">
        <label><span id="seqRoute"></span><select id="seqSide"></select></label>
        <label><span id="seqOrder"></span><select id="seqMode"></select></label>
      </div>
      <div id="seqStatus" role="status"></div>
      <div class="seq-index"><button id="seqPrev"></button><output id="seqCount"></output><button id="seqNext"></button></div>
      <input type="range" id="seqRange" min="1">
      <strong id="seqNow" aria-live="polite"></strong>
      <div id="seqList"></div><div id="seqMeasurements"></div><div id="seqScope"></div>`;
    document.querySelector('aside').prepend(panel);
    const stage = get('stage'), svg = 'http://www.w3.org/2000/svg';
    const path = document.createElementNS(svg, 'svg');
    path.id = 'seqPath';
    path.innerHTML = '<defs><marker id="seqArrow" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6Z" fill="context-stroke"/></marker></defs><line stroke-width="3" stroke-dasharray="7 4" marker-end="url(#seqArrow)"/><g></g>';
    const tag = document.createElement('div');
    tag.id = 'seqLabel';
    stage.append(path, tag);
    const side = get('seqSide'), mode = get('seqMode'), list = get('seqList'), range = get('seqRange');
    const parts = new Map(view.parts.map(p => [p.doc.id, p]));
    const installed = new Set(data.installed);
    let active, order, route, index, steps, visible = new Set(), comparing;
    let lineStart, lineEnd, points = [];

    function project(vector) {
      const p = vector.clone().project(view.camera);
      return [(1 + p.x) * stage.clientWidth / 2, (1 - p.y) * stage.clientHeight / 2];
    }
    const render = view.renderNow.bind(view);
    view.renderNow = function () {
      render();
      if (!active || path.style.display === 'none') return;
      const line = path.querySelector('line');
      [lineStart, lineEnd].forEach((point, i) => {
        const [x, y] = project(point);
        line.setAttribute('x' + (i + 1), x);
        line.setAttribute('y' + (i + 1), y);
      });
      path.querySelectorAll('circle').forEach((circle, i) => {
        const [x, y] = project(points[i]);
        circle.setAttribute('cx', x);
        circle.setAttribute('cy', y);
      });
    };

    const apply = view.applyVisibility.bind(view);
    view.applyVisibility = function (outlinesOnly) {
      apply(outlinesOnly);
      view.parts.forEach(p => { p.group.visible = p.group.visible && visible.has(p.doc.id); });
      view.beamObjects.forEach(g => { g.visible = index === order.length - 1; });
      view.markerObjects.forEach(m => { m.mesh.visible = m.mesh.visible && index === order.length - 1; });
      path.style.display = active.members.some(id => parts.get(id).group.visible) ? 'block' : 'none';
    };

    const hits = step => route.conflicts.filter(c => step.members.includes(c.moving));
    function update(value) {
      index = Math.min(order.length - 1, Math.max(0, value));
      active = steps.get(order[index]);
      visible = new Set(order.slice(0, index + 1).flatMap(key => steps.get(key).members));
      range.value = index + 1;
      get('seqPrev').disabled = index === 0;
      get('seqNext').disabled = index === order.length - 1;
      get('seqCount').textContent = digits(index + 1) + ' / ' + order.length;
      get('seqNow').textContent = active.label + ' · ' + visible.size + ' / ' + parts.size + text(' 组就位', ' placed');
      list.querySelectorAll('button').forEach((button, i) => {
        button.setAttribute('aria-current', i === index ? 'step' : 'false');
        button.classList.toggle('done', i < index);
      });
      const conflicts = hits(active);
      const delta = active.start_offset_mm;
      const axis = delta.map((n, i) => n ? (n > 0 ? '−' : '+') + 'XYZ'[i] : '').join('');
      tag.textContent = digits(index + 1) + '   ' + active.label + ' · ' + axis;
      const vector = () => new window.OPENSCI_THREE.Vector3();
      lineEnd = vector();
      active.members.forEach(id => lineEnd.add(parts.get(id).anchor));
      lineEnd.divideScalar(active.members.length);
      lineStart = lineEnd.clone().add(vector().fromArray(delta));
      path.querySelector('line').setAttribute('stroke', conflicts.length ? '#d93926' : '#008678');
      points = conflicts.filter(c => c.point_mm).map(c => vector().fromArray(c.point_mm));
      const markers = path.querySelector('g');
      markers.replaceChildren();
      points.forEach(() => {
        const circle = document.createElementNS(svg, 'circle');
        circle.setAttribute('r', 6);
        markers.appendChild(circle);
      });
      view.select(null);
      view.applyVisibility();
      view.parts.forEach(p => {
        const hit = conflicts.some(c => c.other === p.doc.id);
        if (!hit && !active.members.includes(p.doc.id)) return;
        for (const mesh of p.meshes) for (const mat of [mesh.material].flat()) {
          if (mat.emissive) mat.emissive.setHex(hit ? 0xc22616 : 0x005345);
        }
      });
      view.requestRender();
    }

    function choose(restoreIndex) {
      route = data.results[side.value][mode.value];
      order = route.order;
      steps = new Map(data.scenes[side.value].map(s => [s.name, s]));
      comparing = side.value !== data.selected.side || mode.value !== data.selected.mode;
      const status = get('seqStatus'), count = route.conflicts.length;
      status.classList.toggle('alert', !!count);
      const prefix = comparing ? text('仅供对比', 'Comparison only') : text('已选方案', 'Selected');
      status.textContent = prefix + ' · ' + (count ?
        text('路径待查 ' + count + ' 处，查看标红步骤。', count + ' path conflicts. Check marked steps.') :
        text('未发现额外路径冲突。接口及组内动作仍待核实。', 'No additional path conflicts. Check interfaces and internal motions.'));
      range.max = order.length;
      list.replaceChildren();
      order.forEach((key, i) => {
        const step = steps.get(key), button = document.createElement('button');
        button.textContent = digits(i + 1) + '　' + step.label +
          (!comparing && installed.has(key) ? text(' · 已装', ' · Installed') : '');
        button.classList.toggle('stop', !!hits(step).length);
        button.title = step.members.join(' · ');
        button.onclick = () => update(i);
        list.appendChild(button);
      });
      update(restoreIndex ?? (order.length - 1));
    }

    function modes(preferred) {
      const options = Object.keys(data.results[side.value]);
      mode.replaceChildren();
      for (const name of options) {
        const label = name === 'preferred' ? text('原始顺序', 'Original') : text('求解顺序', 'Solved');
        mode.add(new Option(label, name));
      }
      mode.value = options.includes(preferred) ? preferred : options[0];
    }
    function translate() {
      get('seqHeading').textContent = text('装配顺序', 'Assembly sequence');
      get('seqFit').textContent = text('实装未验证', 'Fit unverified');
      get('seqRoute').textContent = text('穿入侧', 'Entry side');
      get('seqOrder').textContent = text('装配方案', 'Order');
      get('seqPrev').textContent = text('上一步', 'Previous');
      get('seqNext').textContent = text('下一步', 'Next');
      range.setAttribute('aria-label', text('装配步骤', 'Assembly step'));
      get('seqMeasurements').textContent = text('实测参数缺失 ', 'Missing measurements · ') + data.missing;
      get('seqScope').textContent = text('箭头表示当前组的移动方向，红点为路径见证点。切换仅供对比，不会改写计划。',
        'Arrows show motion. Red points mark path witnesses. Comparing orders leaves the plan unchanged.');
      if (data.anchors) {
        const scope = get('seqScope');
        scope.textContent = text('自备光源仅作定位。未检查外壳和安装路径。',
          'Customer sources are points only. Housing and insertion are unchecked. ') + scope.textContent;
      }
      modes(mode.value || data.selected.mode);
      choose(index);
    }
    Object.keys(data.scenes).forEach(name => side.add(new Option(name, name)));
    side.value = data.selected.side;
    side.onchange = () => { modes(mode.value); choose(); };
    mode.onchange = () => choose();
    get('seqPrev').onclick = () => update(index - 1);
    get('seqNext').onclick = () => update(index + 1);
    range.oninput = () => update(Number(range.value) - 1);
    get('lang').addEventListener('click', translate);
    translate();
    panel.dataset.ready = 'true';
  }
  function ready() {
    if (window.__opensciViewer) start(window.__opensciViewer);
    else if (!get('error')) requestAnimationFrame(ready);
  }
  ready();
})();
