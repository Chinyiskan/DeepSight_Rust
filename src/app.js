// Previene que el WebView de Chromium intercepte los archivos arrastrados y los abra como
// recursos del navegador, dejando que el evento nativo de Tauri (FileDrop) sea capturado
// por el backend Rust antes de llegar al DOM.
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

(function () {
  'use strict';

  const TIPS = [
    'Sabias que? YOLO significa "You Only Look Once" - la red analiza la imagen en una sola pasada!',
    'Consejo Python: Usa list comprehensions en vez de for-loops para codigo mas rapido y limpio.',
    'Dato curioso: Las redes neuronales se inspiran en como funcionan las neuronas del cerebro humano.',
    'Tip Gaming: En Counter-Strike, el "spray control" es como el data augmentation - practica hace al maestro!',
    'Sabias que? El "Transfer Learning" es como cuando usas lo aprendido en matemáticas para física!',
    'Consejo Python: Los f-strings (f"hola {nombre}") son mas rapidos que .format() o concatenacion.',
    'Dato curioso: YOLO26n-cls tiene solo 26 capas - perfecto para PCs de bajos recursos!',
    'Tip Dev: Ctrl+Z deshace en casi cualquier programa. Ctrl+Y lo rehace. Atajos salvadores!',
    'Sabias que? El "freeze" en entrenamiento congela capas antiguas para reutilizar conocimiento.',
    'Consejo Python: import this → El Zen de Python. Leelo, es corto y sabio.',
    'Dato curioso: Cada epoca es una vuelta COMPLETA al dataset de entrenamiento.',
    'Tip Gaming: En Minecraft, redstone es como programar: if/else con cables y antorchas!',
    'Sabias que? batch=4 significa que la red ve 4 imagenes juntas antes de corregirse.',
    'Consejo Python: Usa type hints (def fn(x: int) -> str) para codigo mas mantenible.',
    'Dato curioso: Data augmentation rota/escala imagenes para que la red aprenda mejor.',
    'Tip Dev: Comenta EL POR QUE haces algo, no LO QUE haces. El codigo ya dice lo que hace.',
    'Sabias que? imgsz=224 es el tamaño clasico usado en ImageNet, el dataset mas famoso del mundo.',
    'Consejo Python: Virtual environments evitan conflictos entre versiones de librerias. Usalos!',
    'Dato curioso: workers=2 usa 2 nucleos de CPU en paralelo para cargar imagenes mas rapido.',
    'Tip Gaming: En Fortnite, construir en 90 grados es habilidad motora fina, igual que dibujar datos!'
  ];

  const TOTAL_EPOCHS_FALLBACK = 15;
  const MIN_IMAGES_PER_CLASS = 5;
  const REQS_SEEN_KEY = 'deepsight_reqs_seen_v1';
  const REQS_WAIT_SECONDS = 20;

  const state = {
    classes: [],
    nextClassId: 1,
    currentTestImage: null,
    hasModel: false,
    bestPtPath: null,
    trainingTotalEpochs: TOTAL_EPOCHS_FALLBACK,
    tipTimerId: null,
    currentTipIndex: 0,
    isAdmin: false,
    exported: false,
    forceClose: false,
  };

  function el(id) {
    return document.getElementById(id);
  }

  // Debug reporter: no-op en producción. Para activar en desarrollo local,
  // reemplaza el cuerpo con la llamada a fetch al servidor de debug.
  // eslint-disable-next-line no-unused-vars
  function debugReport(_hypothesisId, _location, _msg, _data) {
    // no-op en producción
  }

  function getTauriGlobal() {
    return typeof window.__TAURI__ === 'object' ? window.__TAURI__ : null;
  }

  function getTauriInternals() {
    return typeof window.__TAURI_INTERNALS__ === 'object' ? window.__TAURI_INTERNALS__ : null;
  }

  function getTauriCore() {
    const tauri = getTauriGlobal();
    if (tauri && tauri.core && typeof tauri.core.invoke === 'function') {
      return tauri.core;
    }
    const internals = getTauriInternals();
    if (internals && typeof internals.invoke === 'function') {
      return {
        invoke: (cmd, args, options) => internals.invoke(cmd, args || {}, options),
      };
    }
    return null;
  }

  // Los Err(String) de Rust llegan como string, no como Error: e.message seria undefined.
  function errMsg(e) {
    if (!e) return 'Error desconocido';
    if (typeof e === 'string') return e;
    return e.message || String(e);
  }

  function isTraining() {
    const ov = el('training-overlay');
    return !!ov && !ov.classList.contains('hidden');
  }

  function invokeTauri(cmd, args) {
    const core = getTauriCore();
    if (core) {
      return core.invoke(cmd, args || {});
    }
    return Promise.reject(new Error('Tauri no disponible. Ejecuta en modo escritorio.'));
  }

  function hasTauri() {
    return !!getTauriCore();
  }

  async function listenTauriEvent(eventName, handler) {
    const tauri = getTauriGlobal();
    if (tauri && tauri.event && typeof tauri.event.listen === 'function') {
      return tauri.event.listen(eventName, handler);
    }

    const internals = getTauriInternals();
    if (!internals || typeof internals.transformCallback !== 'function') {
      throw new Error('API de eventos de Tauri no disponible');
    }

    const callbackId = internals.transformCallback(handler);
    const eventId = await invokeTauri('plugin:event|listen', {
      event: eventName,
      target: { kind: 'Any' },
      handler: callbackId,
    });

    return async function () {
      try {
        if (typeof internals.unregisterCallback === 'function') {
          internals.unregisterCallback(callbackId);
        }
      } catch (_) {}
      try {
        await invokeTauri('plugin:event|unlisten', {
          event: eventName,
          eventId: eventId,
        });
      } catch (_) {}
    };
  }

  function openDialog(options) {
    if (!hasTauri()) return Promise.resolve(null);
    const tauri = getTauriGlobal();
    try {
      if (tauri && tauri.dialog && tauri.dialog.open) {
        return tauri.dialog.open(options);
      }
    } catch (_) {}
    return invokeTauri('plugin:dialog|open', { options: options || {} });
  }

  function saveDialog(options) {
    if (!hasTauri()) return Promise.resolve(null);
    const tauri = getTauriGlobal();
    try {
      if (tauri && tauri.dialog && tauri.dialog.save) {
        return tauri.dialog.save(options);
      }
    } catch (_) {}
    return invokeTauri('plugin:dialog|save', { options: options || {} });
  }

  function showDialog(opts) {
    if (!hasTauri()) {
      alert(opts.message || opts.title || 'Mensaje');
      return Promise.resolve();
    }
    const tauri = getTauriGlobal();
    try {
      if (tauri && tauri.dialog && tauri.dialog.message) {
        return tauri.dialog.message(opts.message || '', {
          title: opts.title || 'DeepSight',
          kind: opts.kind || 'info',
        });
      }
    } catch (_) {}
    return invokeTauri('plugin:dialog|message', {
      message: opts.message || '',
      title: opts.title || 'DeepSight',
      kind: opts.kind || 'info',
    }).catch(() => {
      alert(opts.message || opts.title || '');
    });
  }

  // Misma normalizacion que Rust (sanitize_class_name): sin acentos, sin simbolos, sin
  // mayusculas, espacios y guiones como "_". "Gato"/"gato", "Perro!"/"Perro?",
  // "Arbol"/"Árbol" o "mi gato"/"mi-gato" acaban en la misma carpeta en Windows.
  function classKey(name) {
    return String(name || '')
      .normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
      .replace(/[^\w.\- ]/g, '_').trim().replace(/^\.+|\.+$/g, '')
      .replace(/[ -]/g, '_').toLowerCase();
  }

  function findDuplicateClassNames() {
    const seen = new Map();
    const dups = new Set();
    for (const c of state.classes) {
      const key = classKey(c.name);
      if (!key) continue;
      if (seen.has(key)) { dups.add(seen.get(key)); dups.add(c.name.trim()); }
      else seen.set(key, c.name.trim());
    }
    return Array.from(dups);
  }

  function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = String(str || '');
    return div.innerHTML;
  }

  function logLine(message, level, containerId) {
    const cid = containerId || 'terminal-output';
    const out = el(cid);
    if (!out) return;
    const div = document.createElement('div');
    div.className = 'log-line ' + (level || 'info');
    const time = new Date().toLocaleTimeString('es-ES', { hour12: false });
    const prefix = `[${time}] `;
    div.textContent = prefix + (message || '');
    out.appendChild(div);
    while (out.childElementCount > 500) {
      out.removeChild(out.firstChild);
    }
    out.scrollTop = out.scrollHeight;
  }

  function appendOverlayLog(message, level) {
    const out = el('overlay-terminal');
    if (!out) return;
    const div = document.createElement('div');
    div.className = 'log-line ' + (level || 'info');
    div.textContent = message || '';
    out.appendChild(div);
    while (out.childElementCount > 120) {
      out.removeChild(out.firstChild);
    }
    out.scrollTop = out.scrollHeight;
  }

  function clearOverlayLog() {
    const out = el('overlay-terminal');
    if (out) out.innerHTML = '';
  }

  function startTipCycler() {
    stopTipCycler();
    const tipText = el('overlay-tip-text');
    const tick = () => {
      const tip = TIPS[state.currentTipIndex % TIPS.length];
      state.currentTipIndex++;
      if (tipText) {
        tipText.style.opacity = '0';
        setTimeout(() => {
          tipText.textContent = tip;
          tipText.style.opacity = '1';
        }, 250);
      }
    };
    tick();
    state.tipTimerId = setInterval(tick, 4000);
  }

  function stopTipCycler() {
    if (state.tipTimerId) {
      clearInterval(state.tipTimerId);
      state.tipTimerId = null;
    }
  }

  function showTrainingOverlay() {
    const ov = el('training-overlay');
    if (!ov) return;
    ov.classList.remove('hidden');
    clearOverlayLog();
    updateOverlayEpoch(0, state.trainingTotalEpochs);
    startTipCycler();
  }

  function hideTrainingOverlay() {
    stopTipCycler();
    const ov = el('training-overlay');
    if (ov) ov.classList.add('hidden');
  }

  function updateOverlayEpoch(epoch, total) {
    const safeTotal = total || state.trainingTotalEpochs || TOTAL_EPOCHS_FALLBACK;
    const ep = el('overlay-epoch-text');
    const bar = el('overlay-epoch-bar');
    if (ep) ep.textContent = `${epoch} / ${safeTotal}`;
    const pct = safeTotal > 0 ? Math.min(100, Math.max(0, (epoch / safeTotal) * 100)) : 0;
    if (bar) bar.style.width = pct.toFixed(1) + '%';
  }

  function hideSplash() {
    const sp = el('splash-screen');
    if (!sp) return;
    sp.classList.add('fade-out');
  }

  function setHwBadge(info) {
    const txt = el('hw-info-text');
    const ind = document.querySelector('#hw-badge .status-indicator');
    if (!txt || !info) return;
    const cpu_cores = info.cpu_cores || '?';
    const ram_gb = info.total_memory_mb
      ? (info.total_memory_mb / 1024).toFixed(1) + 'GB'
      : '?';
    const low = info.is_low_spec ? ' · MODO CAFETERA' : '';
    txt.textContent = `${cpu_cores} nucleos · ${ram_gb} RAM · ${info.python_available ? 'Python ' + (info.python_version || '') : 'SIN PYTHON'}${low}`;
    if (ind) {
      ind.style.backgroundColor = info.python_available
        ? 'var(--accent-green)'
        : 'var(--accent-red)';
    }
  }

  function isAdminMode() {
    try {
      if (!hasTauri()) return false;
      return state.isAdmin;
    } catch (_) {
      return false;
    }
  }

  function setAdminBanner(show) {
    const b = el('admin-warning-banner');
    if (!b) return;
    if (show) b.classList.remove('hidden');
    else b.classList.add('hidden');
  }

  function createClassCard() {
    const id = 'cls_' + state.nextClassId;
    state.nextClassId++;
    // Tras borrar clases, "Clase_<n>" podria repetirse: buscar el primer nombre libre.
    let n = state.classes.length;
    while (state.classes.some((c) => classKey(c.name) === classKey('Clase_' + n))) n++;
    const defName = 'Clase_' + n;
    const cls = {
      id: id,
      name: defName,
      images: [],
    };
    state.classes.push(cls);

    const container = el('classes-container');
    const card = document.createElement('div');
    card.className = 'class-card';
    card.dataset.classId = id;

    const header = document.createElement('div');
    header.className = 'card-header';

    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'card-title-input';
    input.value = defName;
    input.maxLength = 40;
    input.placeholder = 'Nombre de clase...';
    input.addEventListener('input', () => {
      cls.name = input.value || ('Clase_' + state.classes.indexOf(cls));
      updateTrainBadge();
      input.classList.toggle('input-invalid', findDuplicateClassNames().includes(cls.name.trim()));
    });

    const del = document.createElement('button');
    del.className = 'btn-delete-class';
    del.title = 'Eliminar clase';
    del.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6l-2 14a2 2 0 0 1-2 2H9a2 2 0 0 1-2-2L5 6"></path><path d="M10 11v6M14 11v6"></path><path d="M9 6V4a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2"></path></svg>';
    del.addEventListener('click', () => {
      if (!confirm(`Eliminar clase "${cls.name}"?`)) return;
      state.classes = state.classes.filter(c => c.id !== id);
      card.remove();
      updateTrainBadge();
    });

    header.appendChild(input);
    header.appendChild(del);

    const dz = document.createElement('div');
    dz.className = 'dropzone';
    dz.dataset.classDrop = id;
    dz.innerHTML = `
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
        <polyline points="17 8 12 3 7 8"></polyline>
        <line x1="12" y1="3" x2="12" y2="15"></line>
      </svg>
      <div class="dropzone-text">Arrastra imagenes aqui</div>
      <div class="dropzone-subtext">o haz clic para elegir</div>
    `;

    const fileList = document.createElement('div');
    fileList.className = 'file-list';
    fileList.dataset.fileList = id;

    const footer = document.createElement('div');
    footer.className = 'card-footer-info';
    const count = document.createElement('span');
    count.textContent = '0 imagenes';
    const badge = document.createElement('span');
    badge.className = 'count-badge';
    badge.textContent = 'min. 5';
    footer.appendChild(count);
    footer.appendChild(badge);

    card.appendChild(header);
    card.appendChild(dz);
    card.appendChild(fileList);
    card.appendChild(footer);
    container.appendChild(card);

    bindDropzone(dz, cls, fileList, count, badge);
    updateTrainBadge();
    container.scrollTop = container.scrollHeight;
    return cls;
  }

  function renderClassFile(cls, fileListEl, countEl, badgeEl) {
    fileListEl.innerHTML = '';
    // PARCHE M-01: Limitar renderizado DOM a 200 items para evitar congelamiento.
    // El estado interno (cls.images) conserva todos los paths.
    const MAX_VISIBLE = 200;
    const totalCount = cls.images.length;
    const visibleImages = cls.images.slice(0, MAX_VISIBLE);

    for (let i = 0; i < visibleImages.length; i++) {
      const path = visibleImages[i];
      const parts = path.replace(/\\/g, '/').split('/');
      const originalName = parts[parts.length - 1] || path;
      const item = document.createElement('div');
      item.className = 'file-item';
      item.innerHTML = `
        <div class="file-item-main">
          <svg class="file-item-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
            <circle cx="8.5" cy="8.5" r="1.5"></circle>
            <polyline points="21 15 16 10 5 21"></polyline>
          </svg>
          <span class="file-item-name"></span>
        </div>
        <button class="file-item-remove" title="Quitar">×</button>
      `;
      item.querySelector('.file-item-name').textContent = originalName;
      const capturedIndex = i;
      const rm = item.querySelector('.file-item-remove');
      rm.addEventListener('click', (ev) => {
        ev.stopPropagation();
        cls.images.splice(capturedIndex, 1);
        renderClassFile(cls, fileListEl, countEl, badgeEl);
        updateTrainBadge();
      });
      fileListEl.appendChild(item);
    }

    // Mostrar indicador de overflow si hay más de MAX_VISIBLE imágenes
    if (totalCount > MAX_VISIBLE) {
      const overflow = document.createElement('div');
      overflow.className = 'file-item';
      overflow.style.opacity = '0.6';
      overflow.style.fontStyle = 'italic';
      overflow.textContent = `... y ${totalCount - MAX_VISIBLE} imagen(es) más (no mostradas por rendimiento)`;
      fileListEl.appendChild(overflow);
    }

    updateClassFooter(cls, countEl, badgeEl);
  }

  function updateClassFooter(cls, countEl, badgeEl) {
    const n = cls.images.length;
    countEl.textContent = n + ' ' + (n === 1 ? 'imagen' : 'imagenes');
    if (badgeEl) {
      if (n >= 30) {
        badgeEl.textContent = 'MODO PRECISION';
        badgeEl.className = 'count-badge valid';
      } else if (n >= 5) {
        badgeEl.textContent = 'MODO RAPIDO';
        badgeEl.className = 'count-badge warning';
      } else {
        badgeEl.textContent = 'min. 5';
        badgeEl.className = 'count-badge';
      }
    }
  }

  function isImagePath(p) {
    if (!p) return false;
    const low = String(p).toLowerCase();
    return /\.(jpe?g|png|bmp|webp|tiff?)$/.test(low);
  }

  function getClassById(classId) {
    return state.classes.find((cls) => cls.id === classId) || null;
  }

  function getClassUiRefs(classId) {
    const card = document.querySelector(`.class-card[data-class-id="${classId}"]`);
    if (!card) return null;
    return {
      card,
      fileList: card.querySelector(`[data-file-list="${classId}"]`),
      countEl: card.querySelector('.card-footer-info span'),
      badgeEl: card.querySelector('.count-badge'),
      dropzone: card.querySelector('.dropzone'),
    };
  }

  async function addPathsToClassId(classId, paths) {
    const cls = getClassById(classId);
    const refs = getClassUiRefs(classId);
    if (!cls || !refs || !Array.isArray(paths) || paths.length === 0) return 0;

    // PARCHE M-01: Deduplicación O(1) con Set en lugar del indexOf O(n²)
    const existingSet = new Set(cls.images);
    const newPaths = [];

    // Procesar en chunks para no bloquear el hilo principal con 5000 archivos
    const CHUNK_SIZE = 200;
    for (let i = 0; i < paths.length; i += CHUNK_SIZE) {
      const chunk = paths.slice(i, i + CHUNK_SIZE);
      for (const path of chunk) {
        if (typeof path !== 'string' || !isImagePath(path)) continue;
        if (existingSet.has(path)) continue;
        existingSet.add(path);
        newPaths.push(path);
      }
      // Yield al event loop cada chunk para evitar congelamiento
      if (i + CHUNK_SIZE < paths.length) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    if (newPaths.length > 0) {
      cls.images.push(...newPaths);
      renderClassFile(cls, refs.fileList, refs.countEl, refs.badgeEl);
      updateTrainBadge();
      logLine(`[Clase "${cls.name}"] ${newPaths.length} imagen(es) agregadas. Total: ${cls.images.length}`, 'info');
    }

    return newPaths.length;
  }


  // Tauri 2 entrega la posicion del drag en pixeles FISICOS; el DOM trabaja en pixeles CSS.
  // Con escalado de Windows (125%, 150%...) sin esta conversion el punto cae fuera de la
  // zona correcta y el drop se asigna mal o se pierde.
  function toCssPoint(position) {
    if (!position || typeof position.x !== 'number' || typeof position.y !== 'number') return null;
    const dpr = window.devicePixelRatio || 1;
    return { x: position.x / dpr, y: position.y / dpr };
  }

  function findDropzoneClassIdFromPosition(position) {
    const pt = toCssPoint(position);
    if (!pt) return null;
    const elements = document.elementsFromPoint(pt.x, pt.y);
    for (const element of elements) {
      const dropzone = element.closest ? element.closest('.dropzone[data-class-drop]') : null;
      if (dropzone && dropzone.dataset.classDrop) {
        return dropzone.dataset.classDrop;
      }
    }
    return null;
  }

  function isPositionOverTestDropzone(position) {
    const pt = toCssPoint(position);
    if (!pt) return false;
    return document.elementsFromPoint(pt.x, pt.y).some(
      (element) => element.closest && element.closest('#test-dropzone')
    );
  }

  function collectPathsFromValue(value, paths) {
    if (!value) return;
    if (typeof value === 'string') {
      paths.push(value);
      return;
    }
    if (Array.isArray(value)) {
      value.forEach((item) => collectPathsFromValue(item, paths));
      return;
    }
    if (typeof value === 'object') {
      if (typeof value.path === 'string') {
        paths.push(value.path);
      }
      if (Array.isArray(value.paths)) {
        value.paths.forEach((item) => collectPathsFromValue(item, paths));
      }
      if (Array.isArray(value.files)) {
        value.files.forEach((item) => collectPathsFromValue(item, paths));
      }
      if (value.payload) {
        collectPathsFromValue(value.payload, paths);
      }
      if (value.detail) {
        collectPathsFromValue(value.detail, paths);
      }
    }
  }

  function extractDroppedPaths(e) {
    const rawPaths = [];

    try {
      const dt = e && e.dataTransfer;
      if (dt && dt.files) {
        Array.from(dt.files).forEach((file) => {
          if (file && typeof file.path === 'string') {
            rawPaths.push(file.path);
          }
        });
      }

      if (dt && dt.items) {
        Array.from(dt.items).forEach((item) => {
          const file = item && typeof item.getAsFile === 'function' ? item.getAsFile() : null;
          if (file && typeof file.path === 'string') {
            rawPaths.push(file.path);
          }
        });
      }
    } catch (_) {}

    collectPathsFromValue(e && e.detail, rawPaths);
    collectPathsFromValue(e && e.payload, rawPaths);

    return Array.from(new Set(rawPaths.filter((p) => typeof p === 'string' && p.trim().length > 0)));
  }

  function bindDropzone(dz, cls, fileList, countEl, badgeEl) {
    dz.addEventListener('click', async () => {
      try {
        const sel = await openDialog({
          multiple: true,
          filters: [{
            name: 'Imagenes',
            extensions: ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff'],
          }],
        });
        if (Array.isArray(sel)) await addPathsToClassId(cls.id, sel);
        else if (typeof sel === 'string') await addPathsToClassId(cls.id, [sel]);
      } catch (e) {
        logLine('Error abriendo dialogo: ' + e.message, 'error');
      }
    });

    dz.addEventListener('dragenter', (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.add('dragover');
    });
    dz.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
      dz.classList.add('dragover');
    });
    dz.addEventListener('dragleave', (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.remove('dragover');
    });
    dz.addEventListener('drop', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.remove('dragover');
      if (isAdminMode()) {
        showDialog({
          title: 'Modo Administrador',
          message: 'Arrastrar y soltar no funciona en Modo Administrador (Windows UIPI). Haz clic en la zona para elegir las imagenes, o abre la app sin Administrador.',
          kind: 'warning',
        });
        return;
      }
      let paths = [];
      try {
        paths = extractDroppedPaths(e);
      } catch (_) {}
      await addPathsToClassId(cls.id, paths);
    });
  }

  async function setupNativeDragDrop() {
    if (!hasTauri()) return;

    const body = document.body;
    if (body) {
      body.addEventListener('dragover', (e) => {
        e.preventDefault();
      });
    }

    try {
      const clearDragState = () => {
        document.querySelectorAll('.dropzone.dragover').forEach((node) => {
          node.classList.remove('dragover');
        });
      };

      const setDragState = (position) => {
        const classId = findDropzoneClassIdFromPosition(position);
        clearDragState();
        if (!classId) return null;
        const refs = getClassUiRefs(classId);
        if (refs && refs.dropzone) {
          refs.dropzone.classList.add('dragover');
        }
        return classId;
      };

      await listenTauriEvent('tauri://drag-enter', (event) => {
        const payload = event && event.payload;
        if (!payload) return;
        setDragState(payload.position);
      });

      await listenTauriEvent('tauri://drag-over', (event) => {
        const payload = event && event.payload;
        if (!payload) return;
        setDragState(payload.position);
      });

      await listenTauriEvent('tauri://drag-leave', () => {
        clearDragState();
      });

      // Dos canales entregan el mismo drop (evento nativo tauri://drag-drop y el
      // file-drop-paths emitido desde Rust). Ambos convergen en handleNativeDrop, que
      // ignora el segundo aviso del mismo drop.
      let lastPosition = null;
      let lastDropKey = '';
      let lastDropAt = 0;

      await listenTauriEvent('tauri://drag-over', (event) => {
        const pos = event && event.payload && event.payload.position;
        if (pos) lastPosition = pos;
      });

      async function handleNativeDrop(paths, position) {
        clearDragState();
        if (!Array.isArray(paths) || paths.length === 0) return;

        const key = paths.join('|');
        const now = Date.now();
        if (key === lastDropKey && now - lastDropAt < 1500) return;
        lastDropKey = key;
        lastDropAt = now;

        const pos = position || lastPosition;

        // 1) Drop sobre el panel de inferencia
        if (isPositionOverTestDropzone(pos)) {
          const imagePath = paths.find(isImagePath);
          if (imagePath && loadTestImagePath(imagePath)) {
            if (state.hasModel) await runInference();
            else logLine('Imagen de prueba cargada. Entrena un modelo para ejecutar inferencia.', 'info');
          } else {
            logLine('El archivo soltado no es una imagen valida (jpg, png, bmp, webp, tif).', 'warning');
          }
          return;
        }

        // 2) Drop sobre la zona de una clase
        const classId = findDropzoneClassIdFromPosition(pos);
        if (classId) {
          await addPathsToClassId(classId, paths);
          return;
        }

        // 3) Sin posicion fiable: primera clase. Con posicion pero fuera de toda zona: avisar.
        if (!toCssPoint(pos)) {
          const firstClass = state.classes[0];
          if (firstClass) await addPathsToClassId(firstClass.id, paths);
        } else {
          logLine('Suelta las imagenes dentro de la zona "Arrastra imagenes aqui" de una clase.', 'warning');
        }
      }

      await listenTauriEvent('tauri://drag-drop', async (event) => {
        const payload = event && event.payload;
        if (!payload) return;
        await handleNativeDrop(payload.paths, payload.position);
      });

      await listenTauriEvent('file-drop-paths', async (event) => {
        await handleNativeDrop(event && event.payload, null);
      });
    } catch (e) {
      logLine('Listener nativo DragDrop no disponible: ' + e.message, 'warning');
    }
  }

  function updateTrainBadge() {
    const dot = document.querySelector('#train-mode-badge .badge-dot');
    const txt = el('train-mode-text');
    const btn = el('btn-train');
    if (!dot || !txt || !btn) return;

    const total = state.classes.reduce((s, c) => s + c.images.length, 0);
    const validClasses = state.classes.filter(c => c.images.length >= 1 && c.name.trim().length > 0);
    const dups = findDuplicateClassNames();

    if (state.classes.length === 0) {
      dot.style.backgroundColor = 'var(--text-muted)';
      txt.textContent = 'Crea al menos 1 clase';
      btn.disabled = true;
      return;
    }
    if (state.classes.length < 2) {
      dot.style.backgroundColor = 'var(--accent-amber)';
      txt.textContent = 'Minimo 2 clases para entrenar';
      btn.disabled = true;
      return;
    }
    if (validClasses.length < 2) {
      dot.style.backgroundColor = 'var(--accent-amber)';
      txt.textContent = 'Agrega imagenes a tus clases';
      btn.disabled = true;
      return;
    }

    if (dups.length > 0) {
      dot.style.backgroundColor = 'var(--accent-red)';
      txt.textContent = `Nombres repetidos o muy parecidos: ${dups.join(', ')}`;
      btn.disabled = true;
      return;
    }

    const minPerClass = Math.min.apply(null, validClasses.map(c => c.images.length));
    if (minPerClass < MIN_IMAGES_PER_CLASS) {
      dot.style.backgroundColor = 'var(--accent-amber)';
      txt.textContent = `Cada clase necesita minimo ${MIN_IMAGES_PER_CLASS} imagenes (la mas corta tiene ${minPerClass})`;
      btn.disabled = true;
      return;
    }

    if (minPerClass >= 30) {
      dot.style.backgroundColor = 'var(--accent-green)';
      txt.textContent = `Modo Precision (≥30 img/clase) · ${total} totales`;
    } else {
      dot.style.backgroundColor = 'var(--accent-blue)';
      txt.textContent = `Modo Rapido (<30 img/clase) · ${total} totales · augmentation agresivo`;
    }
    btn.disabled = false;
  }

  // Carga una ruta de imagen en el panel de inferencia (test) actualizando el estado
  // y la UI del badge. Retorna true si la ruta es válida y se cargó correctamente.
  // Expuesta a nivel de módulo para que el listener nativo file-drop-paths pueda
  // enrutar drops sobre #test-dropzone sin acceder al scope de bindTestDropzone.
  function loadTestImagePath(path) {
    if (!path || !isImagePath(path)) return false;
    state.currentTestImage = path;
    const parts = path.replace(/\\/g, '/').split('/');
    const name = parts[parts.length - 1] || path;
    const badge = el('test-file-badge');
    const fname = el('test-file-name');
    if (badge) badge.classList.remove('hidden');
    if (fname) fname.textContent = name;

    // --- Miniatura con protocolo seguro de assets de Tauri ---
    // convertFileSrc() traduce una ruta absoluta del sistema de archivos (ej. C:\...\foto.jpg)
    // al protocolo interno 'asset://' que el WebView puede cargar sin violar CSP.
    // Requiere: withGlobalTauri:true en tauri.conf.json y assetProtocol.enable:true.
    const thumbWrap = el('test-thumbnail-wrap');
    const thumb = el('test-thumbnail');
    if (thumbWrap && thumb) {
      try {
        const tauri = window.__TAURI__;
        const convertFn =
          (tauri && tauri.core && tauri.core.convertFileSrc) ||
          (tauri && tauri.convertFileSrc) ||
          null;
        if (convertFn) {
          const safeUrl = convertFn(path);
          thumb.classList.remove('loaded');
          thumb.src = safeUrl;
          thumb.onload = () => thumb.classList.add('loaded');
          thumb.onerror = () => {
            // Fallback silencioso: ocultar el wrap si la URL no se puede cargar
            thumbWrap.classList.add('hidden');
          };
          thumbWrap.classList.remove('hidden');
        }
      } catch (_) {
        // Si convertFileSrc no está disponible (modo navegador), ignorar la miniatura
      }
    }

    return true;
  }

  function bindTestDropzone() {
    const dz = el('test-dropzone');
    if (!dz) return;

    // Alias local — delega en la función de módulo para coherencia
    const setTestImage = loadTestImagePath;

    dz.addEventListener('click', async () => {
      try {
        const sel = await openDialog({
          multiple: false,
          filters: [{
            name: 'Imagen',
            extensions: ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff'],
          }],
        });
        if (typeof sel === 'string' && setTestImage(sel)) {
          if (state.hasModel) await runInference();
        }
      } catch (e) {
        logLine('Error: ' + e.message, 'error');
      }
    });

    ['dragenter', 'dragover'].forEach(ev => {
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (ev === 'dragover' && e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
        dz.classList.add('dragover');
      });
    });
    ['dragleave', 'drop'].forEach(ev => {
      dz.addEventListener(ev, (e) => {
        e.preventDefault(); e.stopPropagation(); dz.classList.remove('dragover');
      });
    });
    dz.addEventListener('drop', async (e) => {
      if (isAdminMode()) {
        showDialog({
          title: 'Modo Administrador',
          message: 'Arrastrar y soltar no funciona en modo Administrador. Haz clic en la zona para elegir la imagen.',
          kind: 'warning',
        });
        return;
      }
      try {
        const paths = extractDroppedPaths(e);
        if (paths[0] && setTestImage(paths[0]) && state.hasModel) {
          await runInference();
        }
      } catch (_) {}
    });
  }

  async function runInference() {
    if (!state.currentTestImage) return;
    if (!state.hasModel) {
      showDialog({
        title: 'Sin modelo',
        message: 'Entrena primero un modelo para realizar inferencias.',
        kind: 'warning',
      });
      return;
    }
    logLine('Iniciando inferencia...', 'info');
    const resName = el('res-class-name');
    const resConf = el('res-confidence-text');
    const bar = el('confidence-bar-fill');
    if (resName) resName.textContent = 'Analizando...';
    if (resConf) resConf.textContent = '---';
    if (bar) bar.style.width = '0%';

    try {
      const r = await invokeTauri('run_test_inference', {
        imagePath: state.currentTestImage,
      });
      if (r && r.success && r.class_name) {
        if (resName) resName.textContent = r.class_name;
        const conf = typeof r.confidence === 'number' ? r.confidence : 0;
        if (resConf) resConf.textContent = conf.toFixed(1) + '%';
        if (bar) bar.style.width = Math.min(100, conf).toFixed(1) + '%';
        logLine(`Inferencia OK → ${r.class_name} (${conf.toFixed(1)}%)`, 'success');
      } else {
        const err = (r && r.error_message) || 'Inferencia fallida';
        if (resName) resName.textContent = 'Error';
        if (resConf) resConf.textContent = '---';
        logLine('Inferencia fallida: ' + err, 'error');
        showDialog({
          title: 'Error de inferencia',
          message: err,
          kind: 'error',
        });
      }
    } catch (e) {
      if (resName) resName.textContent = 'Error';
      logLine('Inferencia fallida: ' + errMsg(e), 'error');
      showDialog({
        title: 'Error de inferencia',
        message: errMsg(e),
        kind: 'error',
      });
    }
  }

  function bindTrainButton() {
    const btn = el('btn-train');
    if (!btn) return;
    // PARCHE A-02: flag de guardia local para cerrar la ventana de race condition
    // entre el click y el momento en que Rust activa is_training en su Mutex.
    let _isTrainingInFlight = false;

    btn.addEventListener('click', async () => {
      // Bloqueo inmediato antes del invoke async para prevenir doble-disparo
      if (_isTrainingInFlight) return;

      if (!hasTauri()) {
        alert('Tauri no disponible. Para entrenar ejecuta: cargo tauri dev');
        return;
      }
      const classesToSend = state.classes
        .filter(c => c.name.trim().length > 0 && c.images.length > 0)
        .map(c => ({ name: c.name.trim(), images: c.images.slice() }));

      if (classesToSend.length < 2) {
        showDialog({
          title: 'Faltan datos',
          message: 'Necesitas al menos 2 clases con imagenes.',
          kind: 'warning',
        });
        return;
      }
      const dups = findDuplicateClassNames();
      if (dups.length > 0) {
        showDialog({
          title: 'Nombres de clase repetidos',
          message: 'Estas clases se confunden entre si (mayusculas, acentos o simbolos distintos pero mismo nombre en Windows):\n\n' + dups.join('\n') + '\n\nRenombra para que cada una sea distinta.',
          kind: 'warning',
        });
        return;
      }
      const tooFew = classesToSend.filter(c => c.images.length < MIN_IMAGES_PER_CLASS);
      if (tooFew.length > 0) {
        showDialog({
          title: 'Faltan imagenes',
          message: `Cada clase necesita al menos ${MIN_IMAGES_PER_CLASS} imagenes. Les faltan a:\n\n` +
            tooFew.map(c => `${c.name} (${c.images.length})`).join('\n'),
          kind: 'warning',
        });
        return;
      }

      // Entrenar de nuevo borra el modelo anterior (vive en %TEMP%).
      if (state.hasModel && !state.exported) {
        const go = confirm('Tienes un modelo entrenado sin exportar. Si entrenas de nuevo se borrara.\n\nEntrenar de todas formas?');
        if (!go) return;
      }

      // Marcar in-flight Y deshabilitar visualmente ANTES del invoke
      _isTrainingInFlight = true;
      btn.disabled = true;

      state.trainingTotalEpochs = TOTAL_EPOCHS_FALLBACK;
      updateOverlayEpoch(0, state.trainingTotalEpochs);
      showTrainingOverlay();
      appendOverlayLog('Enviando dataset al motor Rust + Python...', 'info');

      try {
        const res = await invokeTauri('start_training', {
          classes: classesToSend,
        });
        if (!res || !res.success) {
          // El invoke respondió con error: restaurar botón
          _isTrainingInFlight = false;
          hideTrainingOverlay();
          showDialog({
            title: 'No se pudo iniciar',
            message: (res && res.message) || 'Error desconocido',
            kind: 'error',
          });
          // Restaurar estado del botón según validez de datos
          updateTrainBadge();
        } else {
          appendOverlayLog('Proceso iniciado correctamente.', 'success');
          logLine('Entrenamiento iniciado en segundo plano.', 'info');
          // _isTrainingInFlight se resetea cuando llega training:complete
        }
      } catch (e) {
        _isTrainingInFlight = false;
        hideTrainingOverlay();
        logLine('Error iniciando entrenamiento: ' + errMsg(e), 'error');
        showDialog({
          title: 'Error iniciando entrenamiento',
          message: errMsg(e),
          kind: 'error',
        });
        updateTrainBadge();
      }
    });

    // Resetear el flag in-flight cuando el entrenamiento termina (éxito o error)
    // Nos suscribimos al evento global via una función accesible al scope
    window._resetTrainingInFlight = () => {
      _isTrainingInFlight = false;
    };
  }


  function bindExportButton() {
    const btn = el('btn-export');
    if (!btn) return;
    btn.addEventListener('click', async () => {
      if (!state.bestPtPath) {
        showDialog({
          title: 'Sin modelo',
          message: 'Aun no hay un modelo entrenado para exportar.',
          kind: 'warning',
        });
        return;
      }
      try {
        const savePath = await saveDialog({
          title: 'Guardar modelo entrenado',
          defaultPath: 'best.pt',
          filters: [{ name: 'Modelo PyTorch', extensions: ['pt'] }],
        });
        if (!savePath) return;
        // Copia desde Rust: sin limites de "scope" del plugin fs (fallaba al guardar en D:\, USB...).
        let copyError = null;
        await invokeTauri('copy_best_pt', { from: state.bestPtPath, to: savePath })
          .catch((e) => { copyError = errMsg(e); });
        if (!copyError) {
          state.exported = true;
          logLine('Modelo exportado a: ' + savePath, 'success');
          showDialog({
            title: 'Exportado!',
            message: 'El modelo best.pt se guardo correctamente.\n\nRuta: ' + savePath,
            kind: 'info',
          });
        } else {
          logLine('No se pudo copiar automaticamente. Ruta del best.pt: ' + state.bestPtPath, 'warning');
          showDialog({
            title: 'Acceso manual',
            message:
              'No se pudo copiar el archivo: ' + copyError + '\n\n' +
              'Copia manualmente el archivo desde:\n' +
              state.bestPtPath +
              '\n\na la carpeta que prefieras.',
            kind: 'warning',
          });
        }
      } catch (e) {
        showDialog({
          title: 'Error exportando',
          message: errMsg(e),
          kind: 'error',
        });
      }
    });
  }

  function bindClearLog() {
    const b = el('btn-clear-log');
    if (!b) return;
    b.addEventListener('click', () => {
      const out = el('terminal-output');
      if (out) out.innerHTML = '<div class="log-line info">[SYS] Consola limpiada.</div>';
    });
  }

  function bindThemeToggle() {
    const sw = el('theme-toggle-checkbox');
    if (sw) {
      sw.addEventListener('change', () => {
        if (sw.checked) {
          document.body.classList.remove('theme-dark');
          document.body.classList.add('theme-light');
        } else {
          document.body.classList.remove('theme-light');
          document.body.classList.add('theme-dark');
        }
      });
    }
  }

  function setupTauriListeners() {
    if (!hasTauri()) return;

    const attach = (eventName, handler) => {
      listenTauriEvent(eventName, handler).catch((e) => {
        logLine(`Listener ${eventName} fallo: ${e.message}`, 'warning');
      });
    };

    attach('training:log', (evt) => {
      const p = evt && evt.payload;
      if (!p) return;
      const content = p.content || {};
      const level = (content.level) || 'info';
      const msg = (content.message) || p.raw || '';
      logLine(msg, level);
      appendOverlayLog(msg, level);
    });

    // PARCHE A-03: Listener para el batch de logs (rate-limited).
    // Rust ahora agrupa los eventos 'log' y 'raw' en batches de 150ms.
    attach('training:log_batch', (evt) => {
      const batch = evt && evt.payload;
      if (!Array.isArray(batch)) return;
      for (const p of batch) {
        if (!p) continue;
        const content = p.content || {};
        const level = content.level || 'info';
        const msg = content.message || p.raw || '';
        if (msg.trim()) {
          logLine(msg, level);
          appendOverlayLog(msg, level);
        }
      }
    });


    attach('training:progress', (evt) => {
      const p = evt && evt.payload;
      if (!p) return;
      const c = p.content || {};
      const epoch = typeof c.epoch === 'number' ? c.epoch : 0;
      const total = typeof c.total_epochs === 'number' ? c.total_epochs : state.trainingTotalEpochs;
      if (total && total !== state.trainingTotalEpochs) {
        state.trainingTotalEpochs = total;
      }
      updateOverlayEpoch(epoch, state.trainingTotalEpochs);
      logLine(`Progreso epoca ${epoch}/${state.trainingTotalEpochs}`, 'info');
    });

    attach('training:hyperparameters', (evt) => {
      const p = evt && evt.payload;
      if (!p || !p.content) return;
      const data = p.content.data || {};
      if (typeof data.epochs === 'number') {
        state.trainingTotalEpochs = data.epochs;
        updateOverlayEpoch(0, data.epochs);
      }
      const mode = data.mode_name || data.augmentation_mode || '?';
      logLine(`Hiperparametros: epochs=${data.epochs || '?'}, freeze=${data.freeze || '?'}, modo=${mode}`, 'success');
      appendOverlayLog(`Hiperparametros: epochs=${data.epochs || '?'}, freeze=${data.freeze || '?'}, modo=${mode}`, 'success');
    });

    attach('training:error', (evt) => {
      const p = evt && evt.payload;
      if (!p) return;
      const msg = (p.content && p.content.message) || p.raw || 'Error entrenamiento';
      logLine(msg, 'error');
      appendOverlayLog(msg, 'error');
    });

    attach('training:raw', (evt) => {
      const p = evt && evt.payload;
      if (!p) return;
      const raw = p.raw || '';
      if (raw.trim()) {
        appendOverlayLog(raw, 'info');
        logLine(raw, 'info');
      }
    });

    attach('training:complete', (evt) => {
      const r = evt && evt.payload;
      if (!r) return;
      // PARCHE A-02: Resetear el guard de in-flight para permitir nuevos entrenamientos
      if (typeof window._resetTrainingInFlight === 'function') {
        window._resetTrainingInFlight();
      }
      setTimeout(() => {
        hideTrainingOverlay();
        if (r.success && r.best_pt_path) {
          state.hasModel = true;
          state.bestPtPath = r.best_pt_path;
          state.exported = false;
          const exp = el('btn-export');
          if (exp) exp.disabled = false;
          logLine('ENTRENAMIENTO FINALIZADO! Modelo en: ' + r.best_pt_path, 'success');
          showDialog({
            title: 'Modelo listo!',
            message:
              'Entrenamiento completado exitosamente.\n\n' +
              'Ahora puedes arrastrar una imagen en la seccion "Prueba" para probarlo.\n\n' +
              'Ruta del modelo:\n' + r.best_pt_path,
            kind: 'info',
          });
          if (state.currentTestImage) runInference();
        } else {
          // Rust ya borro el modelo anterior al empezar: no dejar exportar una ruta muerta.
          state.hasModel = false;
          state.bestPtPath = null;
          const exp = el('btn-export');
          if (exp) exp.disabled = true;
          const err = r.error_message || 'Ocurrio un error durante el entrenamiento.';
          logLine('ENTRENAMIENTO FALLIDO: ' + err, 'error');
          showDialog({
            title: 'Entrenamiento fallido',
            message: err,
            kind: 'error',
          });
        }
        // Restaurar estado visual del botón de entrenamiento
        updateTrainBadge();
      }, 600);
    });


    attach('training:json_complete', (evt) => {
      const p = evt && evt.payload;
      if (!p || !p.content) return;
      const c = p.content;
      if (c.best_pt_path && !state.bestPtPath) {
        state.bestPtPath = c.best_pt_path;
      }
    });
  }

  // ---------- Pestanas, requisitos y aviso de primer uso ----------
  function renderRequirements(container) {
    const tpl = el('reqs-template');
    if (!tpl || !container) return;
    container.innerHTML = '';
    container.appendChild(tpl.content.cloneNode(true));
    container.querySelectorAll('.reqs-copy').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const text = btn.parentElement.querySelector('code').textContent;
        try {
          await navigator.clipboard.writeText(text);
          btn.textContent = 'Copiado!';
        } catch (_) {
          btn.textContent = 'Selecciona y copia';
        }
        setTimeout(() => { btn.textContent = 'Copiar'; }, 2000);
      });
    });
  }

  function setChip(name, cls, text) {
    document.querySelectorAll(`.req-chip[data-req="${name}"]`).forEach((chip) => {
      chip.className = 'req-chip ' + cls;
      chip.textContent = text;
    });
  }

  async function refreshRequirements() {
    renderRequirements(el('view-reqs'));
    renderRequirements(el('reqs-modal-body'));
    if (!hasTauri()) return;
    try {
      const r = await invokeTauri('check_dependencies');
      if (!r.python_found) {
        setChip('python', 'bad', 'Python: NO instalado');
        setChip('pillow', 'bad', 'Pillow: ?');
        setChip('ultralytics', 'bad', 'Ultralytics: ?');
        return;
      }
      const minor = parseInt((r.python_version.split('.')[1] || '0'), 10);
      const badVersion = minor >= 13 || minor < 10;
      setChip('python', badVersion ? 'warn' : 'ok',
        `Python ${r.python_version}` + (badVersion ? ' (usa 3.11 o 3.12)' : ' OK'));
      setChip('pillow', r.pillow ? 'ok' : 'bad', r.pillow ? `Pillow ${r.pillow} OK` : 'Pillow: FALTA');
      setChip('ultralytics', r.ultralytics ? 'ok' : 'bad',
        r.ultralytics ? `Ultralytics ${r.ultralytics} OK` : 'Ultralytics: FALTA');
    } catch (_) {}
  }

  function bindTabs() {
    const views = { trainer: el('view-trainer'), reqs: el('view-reqs') };
    document.querySelectorAll('.toolbar-tab').forEach((tab) => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.toolbar-tab').forEach((t) => t.classList.toggle('active', t === tab));
        Object.entries(views).forEach(([k, v]) => v && v.classList.toggle('hidden', k !== tab.dataset.view));
        if (tab.dataset.view === 'reqs') refreshRequirements();
      });
    });
  }

  // Primera vez: ventana que no se puede cerrar hasta pasado el tiempo de lectura.
  // Devuelve una promesa que se resuelve cuando el usuario la cierra (o al instante
  // si ya la vio), para que el aviso de actualizacion no salga encima.
  function maybeShowFirstRunModal() {
    let seen = false;
    try { seen = localStorage.getItem(REQS_SEEN_KEY) === '1'; } catch (_) {}
    if (seen) return Promise.resolve();
    const modal = el('reqs-modal');
    const accept = el('reqs-accept');
    const countdown = el('reqs-countdown');
    if (!modal || !accept) return Promise.resolve();
    // Se marca como vista al mostrarla, no al pulsar "Entendido": si la app se
    // cierra o se actualiza a mitad de la cuenta, no vuelve a obligar a esperar.
    try { localStorage.setItem(REQS_SEEN_KEY, '1'); } catch (_) {}
    let resolveClosed;
    const closed = new Promise((r) => { resolveClosed = r; });
    // Esc no puede cerrarla; no hay boton X ni clic-fuera.
    modal.addEventListener('keydown', (e) => e.preventDefault());
    setTimeout(() => {
      modal.classList.remove('hidden');
      let left = REQS_WAIT_SECONDS;
      const tick = () => {
        if (left > 0) {
          countdown.textContent = `Lee con calma: podras continuar en ${left} s`;
          left--;
        } else {
          clearInterval(timer);
          countdown.textContent = 'Ya puedes continuar.';
          accept.disabled = false;
        }
      };
      const timer = setInterval(tick, 1000);
      tick();
    }, hasTauri() ? 1500 : 600);
    accept.addEventListener('click', () => {
      modal.classList.add('hidden');
      resolveClosed();
    });
    return closed;
  }

  // El modelo vive en %TEMP% y se borra: avisar al cerrar si no se exporto.
  async function bindCloseWarning() {
    const tauri = getTauriGlobal();
    const win = tauri && tauri.window && tauri.window.getCurrentWindow
      ? tauri.window.getCurrentWindow() : null;
    if (!win || typeof win.onCloseRequested !== 'function') return;
    await win.onCloseRequested(async (event) => {
      const training = isTraining();
      if (state.forceClose) return;
      if (!training && (!state.hasModel || state.exported)) return;
      event.preventDefault();
      let ok = false;
      try {
        ok = await tauri.dialog.confirm(
          training
            ? 'Hay un entrenamiento en curso. Si cierras ahora se cancelara.\n\nCerrar de todas formas?'
            : 'Entrenaste un modelo pero no lo has exportado. Si cierras ahora se perdera.\n\nCerrar de todas formas?',
          { title: training ? 'Entrenamiento en curso' : 'Modelo sin exportar', kind: 'warning' }
        );
      } catch (_) { ok = true; }
      if (ok) {
        state.forceClose = true;
        win.close();
      }
    });
  }

  // Busca una version nueva en GitHub Releases; falla en silencio si no hay red.
  // Si la hay, muestra un boton discreto en la barra (no un dialogo).
  async function checkForUpdate() {
    let up = null;
    try {
      up = await invokeTauri('check_update');
    } catch (e) {
      console.warn('Updater:', e); // sin red o GitHub caido: no molestar
      return;
    }
    if (!up) return;

    // Nada de ventanas: un boton discreto en la barra. El usuario decide cuando.
    const btn = el('btn-update');
    const txt = el('update-pill-text');
    if (!btn || !txt) return;
    const idleText = 'Actualizacion disponible · v' + up.version;
    const setIdle = (text, isError) => {
      btn.disabled = false;
      btn.classList.toggle('is-error', !!isError);
      txt.textContent = text;
    };
    setIdle(idleText);
    btn.title = (up.notes ? up.notes + '\n\n' : '') + 'Clic para descargar e instalar. La app se reiniciara.';
    btn.setAttribute('aria-label', idleText + '. Clic para instalar.');
    btn.classList.remove('hidden');
    logLine('Hay una version nueva (v' + up.version + '). Usa el boton de arriba a la derecha cuando quieras.', 'info');

    listenTauriEvent('update:progress', (evt) => {
      const p = (evt && evt.payload) || {};
      txt.textContent = p.total
        ? 'Descargando ' + Math.min(100, Math.round((p.downloaded / p.total) * 100)) + '%'
        : 'Descargando...';
    }).catch(() => {});

    btn.addEventListener('click', async () => {
      if (btn.disabled) return;
      if (isTraining()) {
        logLine('Espera a que termine el entrenamiento para actualizar.', 'warning');
        txt.textContent = 'Termina el entrenamiento primero';
        setTimeout(() => setIdle(idleText), 2500);
        return;
      }
      // Unico caso que merece confirmacion: se perderia trabajo.
      if (state.hasModel && !state.exported &&
          !confirm('Tu modelo no esta exportado y se perdera al reiniciar.\n\nActualizar de todas formas?')) {
        return;
      }
      btn.disabled = true;
      btn.classList.remove('is-error');
      txt.textContent = 'Descargando...';
      logLine('Descargando actualizacion v' + up.version + '...', 'info');
      state.forceClose = true;
      try {
        await invokeTauri('install_update');
        txt.textContent = 'Reiniciando...';
      } catch (e) {
        state.forceClose = false;
        logLine('No se pudo actualizar: ' + errMsg(e), 'error');
        setIdle('Fallo la actualizacion · Reintentar', true);
      }
    });
  }

  async function boot() {
    const hwTxt = el('hw-info-text');
    if (hwTxt) hwTxt.textContent = 'Iniciando...';
    bindThemeToggle();
    bindClearLog();
    bindTabs();
    bindCloseWarning();
    bindTrainButton();
    bindExportButton();
    bindTestDropzone();
    setupTauriListeners();
    setupNativeDragDrop();

    document.documentElement.dataset.tauriBridge = hasTauri() ? 'ready' : 'missing';

    const splashDelay = hasTauri() ? 1200 : 500;
    setTimeout(() => {
      hideSplash();
    }, splashDelay);

    if (hasTauri()) {
      try {
        const info = await invokeTauri('get_system_info');
        setHwBadge(info);
        if (!info.python_available) {
          setTimeout(() => {
            showDialog({
              title: 'Python no detectado',
              message:
                'No se detecto Python en el PATH del sistema.\n\n' +
                'Para entrenar modelos instala Python 3.11 o 3.12 desde:\n' +
                'https://www.python.org/downloads/\n\n' +
                'IMPORTANTE: Marca "Add Python to PATH" durante la instalacion.\n\n' +
                'Luego instala dependencias:\n' +
                'python -m pip install --upgrade pillow ultralytics\n\nMas detalle en la pestana "Requisitos".',
              kind: 'error',
            });
          }, 700);
        }
      } catch (e) {
        logLine('Error obteniendo info del sistema: ' + e.message, 'warning');
        if (hwTxt) hwTxt.textContent = 'No se pudo detectar hardware';
      }

      try {
        state.isAdmin = await invokeTauri('is_elevated');
        setAdminBanner(state.isAdmin);
      } catch (_) {}
    } else {
      if (hwTxt) hwTxt.textContent = 'Modo navegador (sin Tauri)';
    }

    refreshRequirements();
    // El aviso de update espera a que se cierre la introduccion (no se apilan).
    const firstRunDone = maybeShowFirstRunModal();
    if (hasTauri()) firstRunDone.then(() => setTimeout(checkForUpdate, 3000));

    el('btn-add-class').addEventListener('click', () => createClassCard());
    createClassCard();
    createClassCard();

    // Version real del binario (asi se ve si la actualizacion se aplico).
    let version = '';
    try {
      const tauri = getTauriGlobal();
      if (tauri && tauri.app && tauri.app.getVersion) version = await tauri.app.getVersion();
    } catch (_) {}
    if (version) {
      document.querySelectorAll('.brand-version, .splash-ver').forEach((n) => { n.textContent = 'v' + version; });
    }
    logLine(`DeepSight ${version ? 'v' + version : ''} - Listo para operar.`, 'success');
    logLine('Paso 1: Define al menos 2 clases. Paso 2: Arrastra imagenes. Paso 3: Entrena!', 'info');
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
