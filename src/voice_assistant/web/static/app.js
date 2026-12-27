'use strict';

/* ==========================================================================
   Саша — веб-панель. Vanilla JS, без сборки и внешних зависимостей.
   ========================================================================== */

const $ = (id) => document.getElementById(id);
const icon = (name) => `<svg class="icon"><use href="#i-${name}"></use></svg>`;

const STATE_META = {
  idle: { label: 'Ожидание', sub: 'Скажи «Саша» (или «Саня», «Санек») и задай вопрос — или нажми «Сказать».', orb: 'mic' },
  listening: { label: 'Слушаю…', sub: 'Говори команду — запись сама остановится, когда ты замолчишь.', orb: 'wave' },
  follow_up: { label: 'Можно ответить…', sub: 'Скажи следующий вопрос без кодового слова — или подожди, и я вернусь в ожидание.', orb: 'wave' },
  processing: { label: 'Думаю…', sub: 'Распознаю команду и спрашиваю у ИИ-модели.', orb: 'sparkles' },
  speaking: { label: 'Говорю', sub: 'Отвечаю голосом. Скажи «Саша стоп» или нажми «Отбой», чтобы прервать.', orb: 'speaker' },
  aborting: { label: 'Отбой', sub: 'Останавливаюсь…', orb: 'stop' },
  muted: { label: 'Пауза', sub: 'Прослушивание выключено — нажми «Продолжить», чтобы включить.', orb: 'pause' },
  offline: { label: 'Нет связи', sub: 'Ассистент не отвечает — возможно, перезапускается.', orb: 'alert' },
};

const TAB_TITLES = {
  dashboard: 'Главная', sound: 'Звук', voice: 'Голос', llm: 'ИИ-модель',
  commands: 'Команды', settings: 'Настройки', logs: 'Логи', advanced: 'Для продвинутых',
};
const FORM_TABS = ['sound', 'voice', 'llm', 'commands', 'settings'];

const LS_THEME = 'va-theme';
const LS_ONBOARDING = 'va-onboarding-hidden';
const LS_CHEAT = 'va-cheat-collapsed';

const app = {
  state: null,
  config: null,
  apiKey: null,
  wakeModels: [],
  devices: null,
  activeTab: 'dashboard',
  snaps: {},
  chatSig: '',
  bannerSig: '',
  onbSig: '',
  hkSig: '',
  metaSig: '',
  logsText: '',
  logTimer: null,
  modalResolve: null,
};

/* ================== утилиты ================== */

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function api(path, { method = 'GET', body } = {}) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  let resp;
  try {
    resp = await fetch(path, opts);
  } catch (e) {
    const err = new Error('Нет связи с ассистентом');
    err.network = true;
    throw err;
  }
  let data = null;
  try {
    data = await resp.json();
  } catch (e) { /* не JSON */ }
  if (!resp.ok) {
    let msg = (data && (data.message || data.error)) || `Ошибка ${resp.status}`;
    if (data && data.details && data.details.length) msg = data.details.join('\n');
    const err = new Error(msg);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

function toast(text, kind = 'ok', ms = 4500) {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  const ic = kind === 'err' ? 'alert' : kind === 'warn' ? 'alert' : 'check';
  el.innerHTML = `${icon(ic)}<div class="toast-text"></div>`;
  el.querySelector('.toast-text').textContent = text;
  $('toasts').appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity .3s';
    setTimeout(() => el.remove(), 350);
  }, ms);
}

function handleError(e) {
  if (e && e.status === 401) {
    setConn(false, 'нужен токен');
    toast('Доступ истёк. Открой панель по ссылке с токеном (она печатается в логе при запуске или открывается из трея «Открыть настройки»).', 'err', 9000);
    return;
  }
  if (e && e.network) {
    setConn(false);
    toast('Нет связи с ассистентом', 'err');
    return;
  }
  toast((e && e.message) || String(e), 'err', 6500);
}

async function withBusy(btn, fn) {
  if (!btn || btn.classList.contains('busy')) return undefined;
  btn.classList.add('busy');
  btn.disabled = true;
  try {
    return await fn();
  } catch (e) {
    handleError(e);
    return undefined;
  } finally {
    btn.classList.remove('busy');
    btn.disabled = false;
    refreshButtons();
  }
}

function setConn(ok, text) {
  const el = $('conn-status');
  el.className = `conn ${ok ? 'ok' : 'bad'}`;
  el.textContent = ok ? '● на связи' : `● ${text || 'нет связи'}`;
}

function confirmDialog({ title, text, okText = 'Продолжить', danger = false }) {
  return new Promise((resolve) => {
    $('modal-title').textContent = title;
    $('modal-text').textContent = text;
    $('modal-ok').textContent = okText;
    $('modal-ok').className = `btn ${danger ? 'danger' : 'primary'}`;
    $('modal').hidden = false;
    app.modalResolve = (value) => {
      $('modal').hidden = true;
      app.modalResolve = null;
      resolve(value);
    };
    $('modal-ok').focus();
  });
}

function prettyHotkey(combo) {
  if (!combo) return '';
  const names = { ctrl: 'Ctrl', alt: 'Alt', shift: 'Shift', cmd: 'Cmd', space: 'Space', tab: 'Tab', enter: 'Enter', esc: 'Esc' };
  return String(combo).split('+').map((part) => {
    const k = part.replace(/[<>]/g, '').trim();
    const low = k.toLowerCase();
    if (names[low]) return names[low];
    return k.length === 1 ? k.toUpperCase() : k;
  }).join(' + ');
}

const linesOf = (el) => el.value.split('\n').map((s) => s.trim()).filter(Boolean);
const intVal = (id) => parseInt($(id).value, 10);
const numVal = (id) => Number($(id).value);

/* ================== тема ================== */

function effectiveDark() {
  const pref = localStorage.getItem(LS_THEME);
  if (pref === 'dark') return true;
  if (pref === 'light') return false;
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}

function applyTheme() {
  const pref = localStorage.getItem(LS_THEME);
  if (pref === 'light' || pref === 'dark') document.documentElement.dataset.theme = pref;
  else delete document.documentElement.dataset.theme;
  $('theme-icon').setAttribute('href', effectiveDark() ? '#i-sun' : '#i-moon');
  $('theme-toggle').title = effectiveDark() ? 'Включить светлую тему' : 'Включить тёмную тему';
}

function toggleTheme() {
  localStorage.setItem(LS_THEME, effectiveDark() ? 'light' : 'dark');
  applyTheme();
}

/* ================== конфигурация ================== */

async function loadConfig() {
  const res = await api('/api/config');
  applyConfigResponse(res);
  return res;
}

function applyConfigResponse(payload) {
  if (payload.config) app.config = payload.config;
  if (payload.api_key) app.apiKey = payload.api_key;
  if (payload.wake_models) app.wakeModels = payload.wake_models;
  refreshButtons();
}

function announceSave(payload, successText) {
  const hard = payload.restart_required || [];
  if (hard.length) {
    toast(`Сохранено. После перезапуска применить: ${hard.join(', ')}. Кнопка «Перезапустить ассистента» — на вкладке «Настройки».`, 'warn', 7000);
  } else if (payload.audio_reinit) {
    toast('Сохранено, аудиоустройства применяю…', 'ok');
  } else {
    toast(successText || 'Сохранено и применено', 'ok');
  }
}

async function saveConfig(patch, successText) {
  const payload = await api('/api/config', { method: 'PUT', body: patch });
  applyConfigResponse(payload);
  announceSave(payload, successText);
  if (payload.audio_reinit) setTimeout(pollState, 400);
  return payload;
}

/* ================== вкладки и несохранённые изменения ================== */

function collectForm(tab) {
  const root = $(`tab-${tab}`);
  const data = {};
  root.querySelectorAll('input[id], select[id], textarea[id]').forEach((el) => {
    data[el.id] = el.type === 'checkbox' ? el.checked : el.value;
  });
  if (tab === 'commands') {
    data.__words = [...root.querySelectorAll('#wake-words .wake-row')].map((row) => [
      row.querySelector('.w-phrase').value,
      row.querySelector('.w-model').value,
      row.querySelector('.w-thr').value,
    ]);
  }
  return JSON.stringify(data);
}

function takeSnapshot(tab) {
  if (FORM_TABS.includes(tab)) app.snaps[tab] = collectForm(tab);
  updateDirty(tab);
}

function isDirty(tab) {
  return FORM_TABS.includes(tab) && app.snaps[tab] !== undefined && collectForm(tab) !== app.snaps[tab];
}

function updateDirty(tab) {
  const dirty = isDirty(tab);
  document.querySelectorAll(`.nav-btn[data-tab="${tab}"] .nav-dot`).forEach((d) => { d.hidden = !dirty; });
  const root = $('tab-' + tab);
  if (root) root.querySelectorAll('.save-btn').forEach((b) => b.classList.toggle('dirty', dirty));
}

function anyDirty() {
  return FORM_TABS.some(isDirty);
}

function onFormActivity(e) {
  const tab = e.target && e.target.closest ? e.target.closest('.tab') : null;
  if (!tab) return;
  updateDirty(tab.id.replace('tab-', ''));
}

function fillTab(name) {
  if (!app.config) return;
  if (name === 'sound') fillSoundTab();
  else if (name === 'voice') fillVoiceTab();
  else if (name === 'llm') fillLlmTab();
  else if (name === 'commands') fillCommandsTab();
  else if (name === 'settings') fillSettingsTab();
  takeSnapshot(name);
}

function showTab(name) {
  if (name === app.activeTab) return;
  (async () => {
    if (FORM_TABS.includes(app.activeTab) && isDirty(app.activeTab)) {
      const ok = await confirmDialog({
        title: 'Есть несохранённые изменения',
        text: `На вкладке «${TAB_TITLES[app.activeTab]}» есть изменения, которые не сохранены. Перейти без сохранения?`,
        okText: 'Перейти без сохранения',
        danger: true,
      });
      if (!ok) return;
      app.snaps[app.activeTab] = collectForm(app.activeTab);
      updateDirty(app.activeTab);
    }
    app.activeTab = name;
    document.querySelectorAll('.nav-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.id === `tab-${name}`));
    if (name !== 'logs') stopLogTimer();
    try { history.replaceState(null, '', `#${name}`); } catch (e) { /* старые браузеры */ }
    window.scrollTo({ top: 0 });
    await onTabShown(name);
  })().catch(handleError);
}

async function onTabShown(name) {
  if (name === 'dashboard') return;
  if (name === 'sound') {
    await loadDevices(true);
    await loadConfig();
    fillTab('sound');
  } else if (name === 'voice' || name === 'llm' || name === 'commands' || name === 'settings') {
    await loadConfig();
    fillTab(name);
  } else if (name === 'logs') {
    await loadLogs();
    startLogTimer();
  } else if (name === 'advanced') {
    await loadToml();
  }
}

/* ================== главная: состояние ================== */

function refreshButtons() {
  const st = app.state ? app.state.state : null;
  const busy = ['listening', 'follow_up', 'processing', 'speaking'].includes(st);
  $('btn-abort').disabled = !busy;
  $('btn-mute').disabled = !['idle', 'muted', 'follow_up'].includes(st);
  $('btn-new-session').disabled = !['idle', 'muted', 'follow_up'].includes(st);
  $('btn-listen').disabled = !['idle', 'listening', 'follow_up'].includes(st);
  const listening = st === 'listening' || st === 'follow_up';
  $('btn-listen-text').textContent = listening ? 'Готово' : 'Сказать';
  $('btn-listen-icon').setAttribute('href', listening ? '#i-check' : '#i-mic');
  const muted = st === 'muted';
  $('btn-mute-text').textContent = muted ? 'Продолжить' : 'Пауза';
  $('btn-mute-icon').setAttribute('href', muted ? '#i-play' : '#i-pause');
}

function renderState(s) {
  app.state = s;
  const st = s.state;
  const meta = STATE_META[st] || STATE_META.idle;
  $('brand-orb').dataset.state = st;
  $('brand-status').textContent = s.state_label || meta.label;
  $('hero').dataset.state = st;
  $('hero-orb-icon').setAttribute('href', `#i-${meta.orb}`);
  $('state-label').textContent = meta.label;
  let sub = meta.sub;
  if (st === 'follow_up' && s.follow_up_ms != null) {
    const sec = Math.max(1, Math.ceil(s.follow_up_ms / 1000));
    sub = `Скажи следующий вопрос без кодового слова — осталось ${sec} с (или подожди, и я вернусь в ожидание).`;
  }
  $('state-sub').textContent = sub;
  $('version-line').textContent = `v${s.version}`;
  refreshButtons();
  renderHeroMeta(s);
  renderBanners(s);
  renderOnboarding(s);
  renderChat(s.session);
  renderCheatHotkeys(s.hotkeys);
  $('session-info').textContent = s.session && s.session.id
    ? `сессия ${s.session.id} · ${s.session.messages.length} сообщ.`
    : '';
  document.title = st === 'listening' ? '● Слушаю — Саша'
    : st === 'follow_up' ? '● Можно ответить — Саша'
    : 'Саша — панель управления';
}

function renderHeroMeta(s) {
  const parts = [];
  const lt = s.last_turn;
  if (lt) {
    if (lt.total_ms != null) parts.push(['sparkles', `Ответ за ${(lt.total_ms / 1000).toFixed(1)} с`]);
    if (lt.first_audio_ms != null) parts.push(['wave', `Первый звук через ${(lt.first_audio_ms / 1000).toFixed(1)} с`]);
    if (lt.stt_ms != null) parts.push(['mic', `Распознавание ${(lt.stt_ms / 1000).toFixed(2)} с`]);
  }
  if (s.stt_device) parts.push(['sparkles', `STT: ${s.stt_device === 'cuda' ? 'GPU' : 'CPU'}`]);
  if (s.echo_mode) parts.push(['info', 'Режим «эхо»']);
  const lw = s.last_wake && s.last_wake.at && (Date.now() / 1000 - s.last_wake.at) < 120 ? s.last_wake : null;
  if (lw && lw.error) parts.push(['alert', `Активация: ошибка — ${lw.error}`]);
  else if (lw && lw.ok) parts.push(['check', `Активация: «${lw.text}» → ${lw.canonical || lw.matched}`]);
  else if (lw && lw.text) parts.push(['wave', `Услышано: «${lw.text}» — не кодовое слово`]);
  const sig = JSON.stringify(parts);
  if (sig === app.metaSig) return;
  app.metaSig = sig;
  const box = $('hero-meta');
  box.innerHTML = '';
  for (const [ic, text] of parts) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.innerHTML = `${icon(ic)}<span></span>`;
    chip.querySelector('span').textContent = text;
    box.appendChild(chip);
  }
}

function renderBanners(s) {
  const items = [];
  if (s.audio_error) {
    items.push({
      cls: 'error', ic: 'alert', btn: 'Повторить', action: 'restart_audio',
      html: `Микрофон не открылся: <b>${esc(s.audio_error)}</b>. Выбери другое устройство ввода на вкладке «Звук» и сохрани — или нажми «Повторить».`,
    });
  }
  if (!s.api_key.set) {
    items.push({ cls: 'error', ic: 'alert', html: 'API-ключ ИИ-модели не задан — ассистент не сможет отвечать.', btn: 'Указать ключ', tab: 'llm' });
  }
  const missing = s.wake_models_missing || [];
  if (s.wake_stt_fallback) {
    items.push({
      cls: 'info', ic: 'info', tab: 'commands', btn: 'Подробнее',
      html: 'Модели кодовых слов не найдены — активация голосом работает через распознавание речи (STT). Чтобы перейти на лёгкий детектор openWakeWord, обучи модели (docs/wake-word-training.md).',
    });
  } else if (s.wake_engine === 'openwakeword' && missing.length) {
    items.push({
      cls: 'info', ic: 'info', tab: 'commands', btn: 'Подробнее',
      html: `Модели кодовых слов не найдены: <b>${esc(missing.join(', '))}</b>. Пока можно нажимать «Сказать» или горячую клавишу — или включить активацию через распознавание речи (движок <b>stt</b>) на вкладке «Команды» → «Для продвинутых».`,
    });
  }
  if (s.echo_mode) {
    items.push({ cls: 'info', ic: 'info', html: 'Включён режим «эхо»: команды только распознаются, ИИ не вызывается.' });
  }
  const sig = JSON.stringify(items);
  if (sig === app.bannerSig) return;
  app.bannerSig = sig;
  const box = $('banners');
  box.innerHTML = '';
  for (const it of items) {
    const el = document.createElement('div');
    el.className = `banner ${it.cls}`;
    el.innerHTML = `${icon(it.ic)}<div class="banner-text">${it.html}</div>`;
    if (it.btn) {
      const b = document.createElement('button');
      b.className = 'btn small';
      b.textContent = it.btn;
      b.onclick = () => { if (it.action) runBannerAction(it.action); else showTab(it.tab); };
      el.appendChild(b);
    }
    box.appendChild(el);
  }
}

async function runBannerAction(action) {
  try {
    await api('/api/actions', { method: 'POST', body: { action } });
    toast(action === 'restart_audio' ? 'Пробую переоткрыть микрофон…' : 'Готово', 'ok');
  } catch (e) {
    toast(e.message || String(e), 'err', 6000);
  }
  setTimeout(pollState, 300);
}

/* ================== быстрая настройка ================== */

function buildOnboardingSteps(s) {
  const steps = [];
  steps.push({
    done: !!s.api_key.set,
    title: 'API-ключ ИИ-модели',
    text: s.api_key.set
      ? 'Ключ сохранён — ассистент сможет отвечать.'
      : 'Без ключа ассистент не сможет отвечать. Вставь ключ с platform.deepseek.com.',
    btn: 'Указать ключ', tab: 'llm',
  });
  const mic = s.audio_devices ? s.audio_devices.input : 'default';
  steps.push({
    done: mic !== 'default',
    title: 'Микрофон',
    text: mic !== 'default'
      ? 'Микрофон выбран. Проверь его на вкладке «Звук».'
      : 'Выбери свой микрофон (лучше отдельный, например с веб-камеры) и проверь его.',
    btn: 'Настроить', tab: 'sound',
  });
  const out = s.audio_devices ? s.audio_devices.output : 'default';
  steps.push({
    done: out !== 'default',
    title: 'Наушники',
    text: out !== 'default'
      ? 'Устройство вывода выбрано и проверено.'
      : 'Выбери наушники и проверь звук — в наушниках ассистент не слышит сам себя.',
    btn: 'Настроить', tab: 'sound',
  });
  const missing = s.wake_models_missing || [];
  const engineOff = s.wake_engine === 'none';
  const sttMode = s.wake_engine === 'stt';
  const wakeOk = engineOff || sttMode || missing.length === 0;
  const hotkey = s.hotkeys && s.hotkeys.enabled && s.hotkeys.listen ? ` (${prettyHotkey(s.hotkeys.listen)})` : '';
  steps.push({
    done: wakeOk,
    optional: true,
    title: 'Кодовые слова',
    text: wakeOk
      ? (engineOff
        ? 'Голосовая активация выключена — пользуйся кнопкой «Сказать» или горячей клавишей.'
        : sttMode
          ? 'Активация голосом работает через распознавание речи (Whisper) — модели кодовых слов не нужны.'
          : 'Модели кодовых слов на месте — «Саша» работает голосом.')
      : `Моделей пока нет: ${missing.join(', ')}. Пользуйся кнопкой «Сказать» или горячей клавишей${hotkey}. А можно включить активацию через распознавание речи (движок stt) в «Командах» → «Для продвинутых» — тогда модели не нужны.`,
    btn: 'Команды', tab: 'commands',
  });
  return steps;
}

function renderOnboarding(s) {
  const box = $('onboarding');
  const showBtn = $('btn-show-onboarding');
  const manualHidden = localStorage.getItem(LS_ONBOARDING) === '1';
  const steps = buildOnboardingSteps(s);
  const allDone = steps.every((st) => st.done);
  const visible = !allDone && !manualHidden;
  const sig = JSON.stringify([visible, allDone, manualHidden, steps.map((st) => [st.done, st.text])]);
  if (sig === app.onbSig) return;
  app.onbSig = sig;
  showBtn.hidden = !(manualHidden && !allDone);
  box.hidden = !visible;
  if (!visible) return;
  const doneCount = steps.filter((st) => st.done).length;
  $('onboarding-progress').textContent = `Готово ${doneCount} из ${steps.length}`;
  $('onboarding-bar').style.width = `${Math.round((doneCount / steps.length) * 100)}%`;
  const wrap = $('onboarding-steps');
  wrap.innerHTML = '';
  steps.forEach((st, i) => {
    const row = document.createElement('div');
    row.className = `step ${st.done ? 'done' : ''}`;
    row.innerHTML = `<div class="step-ic">${st.done ? icon('check') : `<span>${i + 1}</span>`}</div>
      <div class="step-text"><div class="step-title">${esc(st.title)}${st.optional ? ' <span class="badge">необязательно</span>' : ''}</div>
      <div class="step-sub">${esc(st.text)}</div></div>
      <div class="step-action"></div>`;
    const action = row.querySelector('.step-action');
    if (st.done) {
      const b = document.createElement('span');
      b.className = 'badge ok';
      b.textContent = 'готово';
      action.appendChild(b);
    } else {
      const b = document.createElement('button');
      b.className = 'btn small';
      b.textContent = st.btn;
      b.onclick = () => showTab(st.tab);
      action.appendChild(b);
    }
    wrap.appendChild(row);
  });
}

/* ================== главная: диалог и шпаргалка ================== */

function renderChat(session) {
  const msgs = (session && session.messages) || [];
  const sig = JSON.stringify(msgs) + '|' + (session ? session.id : '');
  if (sig === app.chatSig) return;
  app.chatSig = sig;
  const box = $('chat');
  if (!msgs.length) {
    box.innerHTML = `<div class="empty"><div class="empty-orb">${icon('chat')}</div>
      <div class="empty-title">Пока тихо</div>
      <div class="empty-sub">Скажи «Саша» и задай вопрос — или нажми «Сказать». Переписка появится здесь.</div></div>`;
    return;
  }
  box.innerHTML = '';
  for (const m of msgs) {
    const row = document.createElement('div');
    row.className = `msg-row ${m.role}`;
    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.innerHTML = icon(m.role === 'user' ? 'user' : 'sparkles');
    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    meta.textContent = m.role === 'user' ? 'Ты' : (m.partial ? 'Саша · прервано' : 'Саша');
    const text = document.createElement('div');
    text.className = 'msg-text';
    text.textContent = m.content;
    bubble.appendChild(meta);
    bubble.appendChild(text);
    row.appendChild(avatar);
    row.appendChild(bubble);
    box.appendChild(row);
  }
  box.scrollTop = box.scrollHeight;
}

function renderCheatHotkeys(hk) {
  const sig = JSON.stringify(hk || null);
  if (sig === app.hkSig) return;
  app.hkSig = sig;
  const box = $('cheat-hotkeys');
  box.innerHTML = '';
  if (!hk || !hk.enabled) {
    const d = document.createElement('div');
    d.className = 'muted small';
    d.textContent = 'Горячие клавиши выключены (hotkeys.enabled = false).';
    box.appendChild(d);
    return;
  }
  const rows = [
    ['Сказать (начать запись)', hk.listen],
    ['Пауза / продолжить', hk.toggle_mute],
    ['Новый разговор', hk.reset_session],
    ['Отбой', hk.abort],
  ];
  for (const [label, combo] of rows) {
    if (!combo) continue;
    const row = document.createElement('div');
    row.className = 'hk-row';
    const s = document.createElement('span');
    s.textContent = label;
    const k = document.createElement('kbd');
    k.textContent = prettyHotkey(combo);
    row.appendChild(s);
    row.appendChild(k);
    box.appendChild(row);
  }
}

/* ================== опрос состояния ================== */

async function pollState() {
  try {
    const s = await api('/api/state');
    setConn(true);
    renderState(s);
  } catch (e) {
    if (e.status === 401) {
      setConn(false, 'нужен токен');
    } else {
      setConn(false);
      const st = STATE_META.offline;
      $('brand-orb').dataset.state = 'offline';
      $('brand-status').textContent = 'нет связи';
      $('hero').dataset.state = 'offline';
      $('hero-orb-icon').setAttribute('href', '#i-alert');
      $('state-label').textContent = st.label;
      $('state-sub').textContent = e.network
        ? 'Ассистент не отвечает: окно с ним закрыто, он перезапускается или упал с ошибкой. Загляни в окно консоли и logs/assistant.log.'
        : `Ошибка API: ${e.message}`;
    }
  }
}

async function doAction(btn, action) {
  if (btn && btn.classList.contains('busy')) return;
  let ok = false;
  await withBusy(btn, async () => {
    await api('/api/actions', { method: 'POST', body: { action } });
    ok = true;
  });
  if (ok || !btn) setTimeout(pollState, 120);
}

/* ================== звук ================== */

async function loadDevices(force) {
  if (app.devices && !force) return app.devices;
  try {
    const res = await api('/api/devices');
    app.devices = res;
    if (res.ok === false) toast(`Список устройств недоступен: ${res.message || res.error}`, 'warn');
  } catch (e) {
    app.devices = { input: [], output: [] };
    throw e;
  }
  return app.devices;
}

function fillDeviceSelect(sel, list, current) {
  sel.innerHTML = '';
  const def = document.createElement('option');
  def.value = 'default';
  def.textContent = 'Системное по умолчанию';
  sel.appendChild(def);
  (list || []).forEach((d) => {
    const o = document.createElement('option');
    o.value = String(d.index);
    o.textContent = `[${d.index}] ${d.name}`;
    sel.appendChild(o);
  });
  const cur = String(current == null ? 'default' : current);
  if (![...sel.options].some((o) => o.value === cur)) {
    const o = document.createElement('option');
    o.value = cur;
    o.textContent = `⚠ не найдено: ${cur}`;
    sel.appendChild(o);
  }
  sel.value = cur;
}

function fillSoundTab() {
  const c = app.config;
  fillDeviceSelect($('input-device'), app.devices ? app.devices.input : [], c.audio.input_device);
  fillDeviceSelect($('output-device'), app.devices ? app.devices.output : [], c.audio.output_device);
  $('output-volume').value = c.audio.output_volume;
  $('output-volume-val').textContent = Number(c.audio.output_volume).toFixed(2);
  $('beep-enabled').checked = !!c.audio.beep.enabled;
  $('beep-volume').value = c.audio.beep.volume;
  $('beep-volume-val').textContent = Number(c.audio.beep.volume).toFixed(2);
  $('vad-silence').value = c.vad.silence_ms;
  $('vad-max-record').value = c.vad.max_record_s;
  $('vad-threshold').value = c.vad.threshold;
  $('vad-no-speech').value = c.vad.no_speech_timeout_ms;
  $('probe-box').hidden = true;
}

function renderLevels(container, levels) {
  container.innerHTML = '';
  const data = levels && levels.length ? levels : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  data.forEach((lv) => {
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.style.height = `${Math.max(4, Math.min(100, lv * 100))}%`;
    container.appendChild(bar);
  });
}

/* ================== голос ================== */

function ensureOption(sel, value, label) {
  if (![...sel.options].some((o) => o.value === value)) {
    const o = document.createElement('option');
    o.value = value;
    o.textContent = label || value;
    sel.appendChild(o);
  }
  sel.value = value;
}

function fillVoiceTab() {
  const t = app.config.tts;
  ensureOption($('tts-speaker'), t.speaker, t.speaker);
  ensureOption($('tts-model'), t.model, t.model);
  $('tts-speed').value = t.speed;
  $('tts-speed-val').textContent = Number(t.speed).toFixed(2);
}

function ttsPatch() {
  return { tts: { speaker: $('tts-speaker').value, model: $('tts-model').value, speed: numVal('tts-speed') } };
}

/* ================== ИИ-модель ================== */

function fillLlmTab() {
  const l = app.config.llm;
  const k = app.apiKey || { set: false, source: 'none', env_var: '' };
  $('llm-base-url').value = l.base_url;
  $('llm-model').value = l.model;
  $('llm-temperature').value = l.temperature;
  $('llm-max-tokens').value = l.max_tokens;
  $('llm-timeout').value = l.timeout_s;
  $('llm-system-prompt').value = l.system_prompt;
  const keyInput = $('llm-api-key');
  keyInput.value = '';
  if (k.source === 'env') {
    keyInput.placeholder = `задан через переменную ${k.env_var} — можно ввести новый`;
    $('api-key-status').textContent = `(сейчас: переменная окружения ${k.env_var})`;
  } else if (k.source === 'config') {
    keyInput.placeholder = 'задан в config.toml — можно заменить';
    $('api-key-status').textContent = '(сейчас: сохранён в config.toml)';
  } else {
    keyInput.placeholder = 'вставь API-ключ';
    $('api-key-status').textContent = '(не задан)';
  }
  const out = $('llm-test-result');
  out.className = 'test-result';
  out.textContent = '';
}

function llmPatch() {
  const patch = {
    llm: {
      base_url: $('llm-base-url').value.trim(),
      model: $('llm-model').value.trim(),
      temperature: numVal('llm-temperature'),
      max_tokens: intVal('llm-max-tokens'),
      timeout_s: numVal('llm-timeout'),
      system_prompt: $('llm-system-prompt').value,
    },
  };
  const key = $('llm-api-key').value.trim();
  if (key) patch.llm.api_key = key;
  return patch;
}

/* ================== команды ================== */

function fillCommandsTab() {
  const c = app.config;
  $('wake-engine').value = c.wake.engine;
  $('wake-model-dir').value = c.wake.model_dir;
  renderWakeWords();
  $('abort-phrases').value = c.commands.abort.join('\n');
  $('stop-words').value = c.commands.stop_words.join('\n');
  $('allow-bare-stop').checked = !!c.commands.allow_bare_stop;
  $('new-session-phrases').value = c.commands.new_session.join('\n');
  $('fuzzy-threshold').value = c.commands.fuzzy_threshold;
}

function renderWakeWords() {
  const box = $('wake-words');
  box.innerHTML = '';
  const words = (app.config.wake && app.config.wake.words) || [];
  const status = app.wakeModels || [];
  words.forEach((w, i) => {
    const exists = status[i] ? !!status[i].exists : false;
    const row = document.createElement('div');
    row.className = 'wake-row';
    row.dataset.index = String(i);
    row.innerHTML = `
      <input type="text" class="w-phrase" spellcheck="false" title="Кодовое слово">
      <input type="text" class="w-model" spellcheck="false" title="Файл модели в папке моделей">
      <div class="thr"><input type="range" class="w-thr" min="0" max="1" step="0.01" title="Порог срабатывания"><b></b></div>
      <span class="badge ${exists ? 'ok' : 'warn'}">${exists ? 'модель найдена' : 'нет модели'}</span>`;
    row.querySelector('.w-phrase').value = w.phrase;
    row.querySelector('.w-model').value = w.model || '';
    const range = row.querySelector('.w-thr');
    const label = row.querySelector('b');
    range.value = w.threshold;
    label.textContent = Number(w.threshold).toFixed(2);
    range.addEventListener('input', () => { label.textContent = Number(range.value).toFixed(2); });
    box.appendChild(row);
  });
}

function wakeWordsPatch() {
  const rows = [...document.querySelectorAll('#wake-words .wake-row')];
  const old = (app.config.wake && app.config.wake.words) || [];
  const words = rows.map((row, i) => ({
    phrase: row.querySelector('.w-phrase').value.trim(),
    model: row.querySelector('.w-model').value.trim(),
    threshold: Number(row.querySelector('.w-thr').value),
    primary: old[i] ? !!old[i].primary : false,
    aliases: old[i] && Array.isArray(old[i].aliases) ? old[i].aliases : [],
  }));
  return { wake: { engine: $('wake-engine').value, model_dir: $('wake-model-dir').value.trim(), words } };
}

/* ================== настройки ================== */

function fillSettingsTab() {
  const c = app.config;
  $('session-idle-timeout').value = c.session.idle_timeout_min;
  $('session-follow-up').value = c.session.follow_up_s;
  $('session-max-turns').value = c.session.max_turns;
  $('session-max-chars').value = c.session.max_chars;
  $('session-persist').checked = !!c.session.persist_history;
  $('session-restore').checked = !!c.session.restore_last_session;
  $('app-echo').checked = !!c.app.echo_mode;
  $('app-save-audio').checked = !!c.app.save_audio_debug;
  ensureOption($('app-log-level'), c.app.log_level, c.app.log_level);
}

/* ================== логи ================== */

async function loadLogs() {
  try {
    const res = await api(`/api/logs?tail=${encodeURIComponent($('log-tail').value)}`);
    $('log-file').textContent = res.log_file || '';
    const text = (res.lines || []).join('\n') || '(лог пуст)';
    if (text !== app.logsText) {
      app.logsText = text;
      const view = $('log-view');
      view.textContent = text;
      view.scrollTop = view.scrollHeight;
    }
  } catch (e) {
    if (e.status !== 401) $('log-view').textContent = `Не удалось загрузить лог: ${e.message}`;
  }
}

function startLogTimer() {
  stopLogTimer();
  app.logTimer = setInterval(() => {
    if (app.activeTab === 'logs' && $('log-auto').checked && !document.hidden) loadLogs();
  }, 1500);
}

function stopLogTimer() {
  if (app.logTimer) {
    clearInterval(app.logTimer);
    app.logTimer = null;
  }
}

/* ================== TOML ================== */

async function loadToml() {
  const res = await api('/api/config/raw');
  $('toml-text').value = res.text || '';
}

async function saveToml() {
  const payload = await api('/api/config/raw', { method: 'PUT', body: { text: $('toml-text').value } });
  applyConfigResponse(payload);
  announceSave(payload, 'TOML сохранён и применён');
  await loadConfig();
}

/* ================== перезапуск ================== */

async function restartApp() {
  const ok = await confirmDialog({
    title: 'Перезапустить ассистента?',
    text: 'Ассистент остановится и запустится заново. Несохранённые изменения форм будут потеряны. Панель подключится автоматически.',
    okText: 'Перезапустить',
    danger: true,
  });
  if (!ok) return;
  $('overlay').hidden = false;
  try {
    await api('/api/actions', { method: 'POST', body: { action: 'restart_app' } });
  } catch (e) {
    $('overlay').hidden = true;
    handleError(e);
    return;
  }
  await new Promise((r) => setTimeout(r, 1500));
  for (let i = 0; i < 60; i++) {
    try {
      const s = await api('/api/state');
      if (s.ok) {
        $('overlay').hidden = true;
        toast('Ассистент перезапущен', 'ok');
        await loadConfig();
        pollState();
        return;
      }
    } catch (e) { /* ещё перезапускается */ }
    await new Promise((r) => setTimeout(r, 1000));
  }
  $('overlay').hidden = true;
  toast('Ассистент не вышел на связь — проверь лог или запусти его вручную', 'err', 8000);
}

/* ================== обработчики ================== */

function bindEvents() {
  document.querySelectorAll('.nav-btn').forEach((b) => { b.onclick = () => showTab(b.dataset.tab); });
  document.querySelector('.content').addEventListener('input', onFormActivity);
  document.querySelector('.content').addEventListener('change', onFormActivity);

  // тема
  $('theme-toggle').onclick = toggleTheme;
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);

  // модальное окно
  $('modal-ok').onclick = () => { if (app.modalResolve) app.modalResolve(true); };
  $('modal-cancel').onclick = () => { if (app.modalResolve) app.modalResolve(false); };
  $('modal').addEventListener('click', (e) => { if (e.target === $('modal') && app.modalResolve) app.modalResolve(false); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && app.modalResolve) app.modalResolve(false); });

  window.addEventListener('beforeunload', (e) => {
    if (anyDirty()) {
      e.preventDefault();
      e.returnValue = '';
    }
  });

  // главная
  $('btn-listen').onclick = async () => {
    let failed = false;
    await withBusy($('btn-listen'), async () => {
      try {
        await api('/api/actions', { method: 'POST', body: { action: 'listen' } });
      } catch (e) {
        if (e.status === 409) { toast(e.message, 'warn'); failed = true; pollState(); return; }
        throw e;
      }
    });
    if (!failed) setTimeout(pollState, 120);
  };
  $('btn-mute').onclick = () => doAction($('btn-mute'), 'toggle_mute');
  $('btn-abort').onclick = () => doAction($('btn-abort'), 'abort');
  $('btn-new-session').onclick = () => doAction($('btn-new-session'), 'new_session');

  $('btn-onboarding-hide').onclick = () => {
    localStorage.setItem(LS_ONBOARDING, '1');
    app.onbSig = '';
    if (app.state) renderOnboarding(app.state);
  };
  $('btn-show-onboarding').onclick = () => {
    localStorage.removeItem(LS_ONBOARDING);
    app.onbSig = '';
    if (app.state) renderOnboarding(app.state);
  };

  // шпаргалка
  let cheatCollapsed = localStorage.getItem(LS_CHEAT) === '1';
  const applyCheat = () => {
    $('cheat-body').hidden = cheatCollapsed;
    $('btn-cheat-toggle').textContent = cheatCollapsed ? 'Развернуть' : 'Свернуть';
  };
  $('btn-cheat-toggle').onclick = () => {
    cheatCollapsed = !cheatCollapsed;
    localStorage.setItem(LS_CHEAT, cheatCollapsed ? '1' : '0');
    applyCheat();
  };
  applyCheat();

  // звук
  $('output-volume').oninput = (e) => { $('output-volume-val').textContent = Number(e.target.value).toFixed(2); };
  $('beep-volume').oninput = (e) => { $('beep-volume-val').textContent = Number(e.target.value).toFixed(2); };
  $('tts-speed').oninput = (e) => { $('tts-speed-val').textContent = Number(e.target.value).toFixed(2); };

  $('btn-refresh-devices').onclick = () => withBusy($('btn-refresh-devices'), async () => {
    await loadDevices(true);
    fillTab('sound');
    toast('Список устройств обновлён', 'ok');
  });

  $('btn-save-input').onclick = () => withBusy($('btn-save-input'), async () => {
    await saveConfig({ audio: { input_device: $('input-device').value } });
    fillTab('sound');
  });

  $('btn-save-output').onclick = () => withBusy($('btn-save-output'), async () => {
    await saveConfig({ audio: { output_device: $('output-device').value, output_volume: numVal('output-volume') } });
    fillTab('sound');
  });

  $('btn-save-beep').onclick = () => withBusy($('btn-save-beep'), async () => {
    await saveConfig({ audio: { beep: { enabled: $('beep-enabled').checked, volume: numVal('beep-volume') } } });
    fillTab('sound');
  });

  $('btn-save-vad').onclick = () => withBusy($('btn-save-vad'), async () => {
    await saveConfig({
      vad: {
        silence_ms: intVal('vad-silence'),
        max_record_s: numVal('vad-max-record'),
        threshold: numVal('vad-threshold'),
        no_speech_timeout_ms: intVal('vad-no-speech'),
      },
    });
    fillTab('sound');
  });

  $('btn-probe').onclick = () => withBusy($('btn-probe'), async () => {
    const box = $('probe-box');
    const levelsEl = $('probe-levels');
    const statusEl = $('probe-status');
    const resultEl = $('probe-result');
    box.hidden = false;
    resultEl.textContent = '';
    levelsEl.innerHTML = '';
    for (let i = 0; i < 40; i++) {
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.style.height = '4%';
      levelsEl.appendChild(bar);
    }
    levelsEl.classList.add('recording');
    statusEl.classList.add('recording');
    statusEl.textContent = 'Идёт запись (4 секунды) — скажи что-нибудь…';
    const device = $('input-device').value || 'default';
    try {
      const res = await api('/api/audio/mic-probe', { method: 'POST', body: { device, duration_ms: 4000 } });
      levelsEl.classList.remove('recording');
      statusEl.classList.remove('recording');
      renderLevels(levelsEl, res.levels);
      statusEl.textContent = `Записано ${res.duration_s} с · уровень ${(res.rms * 100).toFixed(0)}%`;
      if (res.silent) resultEl.textContent = 'Тишина: микрофон ничего не услышал. Проверь, что выбрано верное устройство и микрофон не выключен.';
      else if (res.text) resultEl.textContent = `Я услышал: «${res.text}»`;
      else if (res.stt_error) resultEl.textContent = `Звук записан, но распознать не удалось: ${res.stt_error}`;
      else resultEl.textContent = 'Речь не распознана — говори громче и ближе к микрофону.';
    } catch (e) {
      levelsEl.classList.remove('recording');
      statusEl.classList.remove('recording');
      statusEl.textContent = 'Проверка не удалась';
      throw e;
    }
  });

  $('btn-output-test').onclick = () => withBusy($('btn-output-test'), async () => {
    const res = await api('/api/audio/output-test', { method: 'POST', body: { device: $('output-device').value || 'default' } });
    toast(res.message || 'Проверочный звук проигран', 'ok');
  });

  // голос
  $('btn-save-tts').onclick = () => withBusy($('btn-save-tts'), async () => {
    await saveConfig(ttsPatch());
    fillTab('voice');
  });

  $('btn-tts-test').onclick = () => withBusy($('btn-tts-test'), async () => {
    // сначала сохраняем выбранный голос/скорость (горячие параметры), затем просим пример
    const payload = await api('/api/config', { method: 'PUT', body: ttsPatch() });
    applyConfigResponse(payload);
    fillTab('voice');
    const res = await api('/api/tts-test', { method: 'POST', body: {} });
    toast(`Проигрываю пример (${res.duration_s} с)`, 'ok');
  });

  // ИИ-модель
  $('btn-save-llm').onclick = () => withBusy($('btn-save-llm'), async () => {
    await saveConfig(llmPatch());
    fillTab('llm');
  });

  $('btn-llm-test').onclick = () => withBusy($('btn-llm-test'), async () => {
    const out = $('llm-test-result');
    const payload = await api('/api/config', { method: 'PUT', body: llmPatch() });
    applyConfigResponse(payload);
    fillTab('llm');
    out.className = 'test-result';
    out.textContent = 'Проверяю подключение…';
    try {
      const res = await api('/api/llm-test', { method: 'POST', body: {} });
      if (res.ok) {
        out.classList.add('ok');
        out.textContent = `✓ Модель ответила за ${res.total_ms} мс (первый токен ${res.first_token_ms} мс):\n${res.reply}`;
      } else {
        out.classList.add('err');
        out.textContent = `✗ ${res.message || res.error}`;
      }
    } catch (e) {
      out.classList.add('err');
      out.textContent = `✗ ${e.message}`;
    }
  });

  // команды
  $('btn-save-words').onclick = () => withBusy($('btn-save-words'), async () => {
    await saveConfig(wakeWordsPatch());
    fillTab('commands');
  });

  $('btn-save-abort').onclick = () => withBusy($('btn-save-abort'), async () => {
    await saveConfig({
      commands: {
        abort: linesOf($('abort-phrases')),
        stop_words: linesOf($('stop-words')),
        allow_bare_stop: $('allow-bare-stop').checked,
      },
    });
    fillTab('commands');
  });

  $('btn-save-session-cmds').onclick = () => withBusy($('btn-save-session-cmds'), async () => {
    await saveConfig({ commands: { new_session: linesOf($('new-session-phrases')), fuzzy_threshold: numVal('fuzzy-threshold') } });
    fillTab('commands');
  });

  // настройки
  $('btn-save-session').onclick = () => withBusy($('btn-save-session'), async () => {
    await saveConfig({
      session: {
        idle_timeout_min: numVal('session-idle-timeout'),
        follow_up_s: numVal('session-follow-up'),
        max_turns: intVal('session-max-turns'),
        max_chars: intVal('session-max-chars'),
        persist_history: $('session-persist').checked,
        restore_last_session: $('session-restore').checked,
      },
    });
    fillTab('settings');
  });

  $('btn-save-app').onclick = () => withBusy($('btn-save-app'), async () => {
    await saveConfig({
      app: {
        echo_mode: $('app-echo').checked,
        save_audio_debug: $('app-save-audio').checked,
        log_level: $('app-log-level').value,
      },
    });
    fillTab('settings');
  });

  $('btn-restart-app').onclick = restartApp;

  // логи
  $('btn-logs-refresh').onclick = () => loadLogs();
  $('log-tail').onchange = () => loadLogs();
  $('btn-logs-copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('log-view').textContent || '');
      toast('Лог скопирован', 'ok');
    } catch (e) {
      toast('Не удалось скопировать: браузер запретил доступ к буферу', 'warn');
    }
  };

  // TOML
  $('btn-save-toml').onclick = () => withBusy($('btn-save-toml'), saveToml);
  $('btn-reload-toml').onclick = () => withBusy($('btn-reload-toml'), async () => {
    await loadToml();
    toast('Файл перечитан', 'ok');
  });
}

/* ================== старт ================== */

async function init() {
  applyTheme();
  bindEvents();
  // прямая ссылка на вкладку: http://127.0.0.1:8765/#sound
  const initial = (location.hash || '').replace('#', '');
  if (initial && initial !== 'dashboard' && TAB_TITLES[initial]) showTab(initial);
  window.addEventListener('hashchange', () => {
    const name = (location.hash || '').replace('#', '');
    if (name && name !== app.activeTab && TAB_TITLES[name]) showTab(name);
  });
  await pollState();
  setInterval(pollState, 800);
}

init();
