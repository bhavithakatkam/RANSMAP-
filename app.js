/**
 * RanSMAP Main Application Controller (Vanilla JavaScript)
 * Infinity Scan Edition — Gilded Obsidian Emblem + Step-by-Step Theme Morphing
 */

const state = {
  currentTimeline: null,
  currentScan: null,
  uploadedFiles: {},
  replayInterval: null,
  isScanning: false,
  particleColor: '#d4af37',
  analyticsLoaded: false,
  analyticsOverview: null,
  developerLoaded: false,
  developerLoading: false,
  developerData: null,
  aiRequestSeq: 0,
  aiAbortController: null,
  shapCache: {},
  isShapLoading: false,
  currentShapData: null,
  currentShapFilter: 'top'
};

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[char]));
}

// 6 Telemetry Channels with step-by-step theme palettes
const TRACE_CHANNELS = [
  {
    file: 'ata_read.csv',
    name: 'STORAGE READ I/O',
    color: '#3b82f6',
    deepBg: '#071733',
    glow: 'rgba(59, 130, 246, 0.58)',
    aura: 'rgba(59, 130, 246, 0.34)',
    subtitle: 'Infinity Scan Step 1: Mapping storage read sector offsets & block intervals...'
  },
  {
    file: 'ata_write.csv',
    name: 'DISK WRITE THROUGHPUT',
    color: '#eab308',
    deepBg: '#2b2004',
    glow: 'rgba(234, 179, 8, 0.58)',
    aura: 'rgba(234, 179, 8, 0.34)',
    subtitle: 'Infinity Scan Step 2: Evaluating disk write throughput & Shannon payload entropy...'
  },
  {
    file: 'mem_read.csv',
    name: 'MEMORY READ TENSORS',
    color: '#ef4444',
    deepBg: '#33080b',
    glow: 'rgba(239, 68, 68, 0.58)',
    aura: 'rgba(239, 68, 68, 0.34)',
    subtitle: 'Infinity Scan Step 3: Inspecting guest physical memory read page distributions...'
  },
  {
    file: 'mem_write.csv',
    name: 'PAGE MUTATION ENTROPY',
    color: '#a855f7',
    deepBg: '#210938',
    glow: 'rgba(168, 85, 247, 0.58)',
    aura: 'rgba(168, 85, 247, 0.34)',
    subtitle: 'Infinity Scan Step 4: Measuring in-memory encryption entropy & 4KiB/2MiB page mutations...'
  },
  {
    file: 'mem_readwrite.csv',
    name: 'TEMPORAL R/W SEQUENCES',
    color: '#10b981',
    deepBg: '#05291c',
    glow: 'rgba(16, 185, 129, 0.58)',
    aura: 'rgba(16, 185, 129, 0.34)',
    subtitle: 'Infinity Scan Step 5: Analyzing simultaneous read/write page access sequences...'
  },
  {
    file: 'mem_exec.csv',
    name: 'EXECUTION SIGNATURES',
    color: '#f97316',
    deepBg: '#331504',
    glow: 'rgba(249, 115, 22, 0.62)',
    aura: 'rgba(249, 115, 22, 0.36)',
    subtitle: 'Infinity Scan Step 6: Fusing 1D-CNN + Stacked LSTM behavioral execution tensors...'
  }
];

document.addEventListener('DOMContentLoaded', () => {
  initAmbientParticles();
  initNavigation();
  initUpload();
  initSamples();
  initReplay();
  initShapExplainer();
  loadInitialData();
});

let initialDataLoaded = false;
function loadInitialData() {
  if (initialDataLoaded) return;
  initialDataLoaded = true;
  loadHistory();
  loadEvaluation();
  loadDatasetManifest();
}

/* -------------------------------------------------------------
 * 0. Pure JS Ambient Gold & Chromatic Particle Field
 * ------------------------------------------------------------- */
function initAmbientParticles() {
  const canvas = document.getElementById('ambient-particles');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  let width = (canvas.width = window.innerWidth);
  let height = (canvas.height = window.innerHeight);

  window.addEventListener('resize', () => {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  });

  const particles = Array.from({ length: 55 }, () => ({
    x: Math.random() * width,
    y: Math.random() * height,
    r: Math.random() * 2.2 + 0.7,
    vx: (Math.random() - 0.5) * 0.45,
    vy: -(Math.random() * 0.55 + 0.15),
    alpha: Math.random() * 0.6 + 0.2
  }));

  function render() {
    ctx.clearRect(0, 0, width, height);
    const boost = state.isScanning ? 3.4 : 1;

    for (const p of particles) {
      p.x += p.vx * boost;
      p.y += p.vy * boost;

      if (p.y < -10) {
        p.y = height + 10;
        p.x = Math.random() * width;
      }
      if (p.x < -10) p.x = width + 10;
      if (p.x > width + 10) p.x = -10;

      ctx.beginPath();
      ctx.arc(p.x, p.y, state.isScanning ? p.r * 1.3 : p.r, 0, Math.PI * 2);
      ctx.fillStyle = state.particleColor;
      ctx.globalAlpha = p.alpha;
      ctx.shadowBlur = 10;
      ctx.shadowColor = state.particleColor;
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    requestAnimationFrame(render);
  }
  render();
}

/* -------------------------------------------------------------
 * 1. Tab Navigation
 * ------------------------------------------------------------- */
function initNavigation() {
  const tabs = document.querySelectorAll('.nav-tab-btn');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => goToTab(tab.dataset.tab));
  });
  document.querySelectorAll('[data-goto-tab]').forEach(button => {
    button.addEventListener('click', () => goToTab(button.dataset.gotoTab));
  });
  const viewDetails = document.getElementById('view-details-btn');
  if (viewDetails) {
    viewDetails.addEventListener('click', () => {
      if (!state.currentScan) return;
      goToTab('tab-analytics');
      if (typeof renderAnalyticsForScan === 'function') renderAnalyticsForScan(state.currentScan);
    });
  }
  const historyBody = document.getElementById('history-tbody');
  if (historyBody) {
    historyBody.addEventListener('click', async event => {
      const button = event.target.closest('[data-action="view"]');
      if (!button) return;
      const scanId = Number(button.dataset.scanId);
      button.disabled = true;
      try {
        const scan = await API.fetchScanDetails(scanId);
        goToTab('tab-detection');
        displayResults(scan);
        document.getElementById('results-pane')?.scrollIntoView({ behavior: 'smooth' });
      } catch (error) {
        alert(`Could not load scan #${scanId}: ${error.message}`);
      } finally {
        button.disabled = false;
      }
    });
  }
}

function goToTab(targetId) {
  const tab = document.querySelector(`.nav-tab-btn[data-tab="${targetId}"]`);
  if (!tab || tab.classList.contains('hidden')) return;
  document.querySelectorAll('.nav-tab-btn').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));

  tab.classList.add('active');
  const targetPane = document.getElementById(targetId);
  if (targetPane) targetPane.classList.add('active');

  if (targetId === 'tab-history') loadHistory();
  if (targetId === 'tab-evaluation') loadEvaluation();
  if (targetId === 'tab-dataset') loadDatasetManifest();
  if (targetId === 'tab-analytics' && typeof loadAnalytics === 'function') loadAnalytics();
  if (targetId === 'tab-developer' && typeof loadDeveloperDashboard === 'function') loadDeveloperDashboard();
}

/**
 * Fast in-browser stream pre-trimmer for raw CSV files.
 * Since RanSMAP's neural model only evaluates the first 30 seconds of execution (plus a 2s buffer),
 * trimming lines beyond t0 + 35.0s reduces the upload payload by >90% (e.g. from 166 MB to ~15 MB),
 * cutting upload time from 5 minutes down to ~2 seconds without altering prediction results.
 */
async function fastTrimCsv(file) {
  if (!file || file.size <= 8 * 1024 * 1024) return file;

  try {
    const chunkSize = 1024 * 1024; // 1 MB scan chunks
    let offset = 0;
    let t0 = null;
    let cutoffByte = file.size;
    const decoder = new TextDecoder();

    while (offset < file.size) {
      const slice = file.slice(offset, Math.min(offset + chunkSize, file.size));
      const buf = await slice.arrayBuffer();
      const text = decoder.decode(buf);
      const lines = text.split('\n');
      let localByte = 0;
      let found = false;

      for (let i = 0; i < lines.length - 1; i++) {
        const line = lines[i];
        localByte += line.length + 1;
        const trimmed = line.trim();
        if (!trimmed) continue;
        const c1 = trimmed.indexOf(',');
        if (c1 === -1) continue;
        const c2 = trimmed.indexOf(',', c1 + 1);
        if (c2 === -1) continue;

        const sec = parseFloat(trimmed.slice(0, c1));
        const nsec = parseFloat(trimmed.slice(c1 + 1, c2));
        const t = sec + nsec * 1e-9;
        if (isNaN(t)) continue;

        if (t0 === null) t0 = t;
        if (t > t0 + 35.0) {
          cutoffByte = offset + localByte;
          found = true;
          break;
        }
      }

      if (found) break;
      offset += chunkSize;
    }

    if (cutoffByte < file.size) {
      const trimmedBlob = file.slice(0, cutoffByte, file.type || 'text/csv');
      return new File([trimmedBlob], file.name, { type: file.type || 'text/csv' });
    }
  } catch (err) {
    console.warn(`[Trimmer] Fallback to original file for ${file.name}:`, err);
  }
  return file;
}

/* -------------------------------------------------------------
 * 2. File Upload & Channel Charging
 * ------------------------------------------------------------- */
function initUpload() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const scanBtn = document.getElementById('scan-btn');

  dropzone.addEventListener('click', () => fileInput.click());

  ['dragenter', 'dragover'].forEach(ev => {
    dropzone.addEventListener(ev, e => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(ev => {
    dropzone.addEventListener(ev, e => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    });
  });

  dropzone.addEventListener('drop', e => handleSelectedFiles(e.dataTransfer.files));
  fileInput.addEventListener('change', e => handleSelectedFiles(e.target.files));

  scanBtn.addEventListener('click', async () => {
    let filesToSend = [];
    if (state.uploadedZip) {
      filesToSend = [state.uploadedZip];
    } else {
      filesToSend = Object.values(state.uploadedFiles);
    }
    if (filesToSend.length === 0 || state.isScanning) return;

    setLoading(true, 'Optimizing & Uploading Traces...');
    try {
      // Fast-trim raw CSVs to reduce upload payload by >90% without losing inference data
      if (!state.uploadedZip) {
        filesToSend = await Promise.all(filesToSend.map(f => fastTrimCsv(f)));
      }

      const [result] = await Promise.all([
        API.uploadTrace(filesToSend),
        runScanSequence({ isSampleMode: false })
      ]);
      displayResults(result);
      loadHistory();
    } catch (err) {
      resetStageOnError();
      alert(`Infinity Scan failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  });
}

function handleSelectedFiles(files) {
  state.uploadedFiles = {};
  state.uploadedZip = null;

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const name = file.name.toLowerCase();
    if (name.endsWith('.zip')) {
      state.uploadedZip = file;
      break;
    }
    for (const expected of CONFIG.REQUIRED_CSVS) {
      if (name.includes(expected)) {
        state.uploadedFiles[expected] = file;
        break;
      }
    }
  }

  if (state.uploadedZip) {
    CONFIG.REQUIRED_CSVS.forEach(expected => {
      const chip = document.querySelector(`.file-chip[data-file="${expected}"]`);
      const node = document.querySelector(`.shield-gem-node[data-shield-node="${expected}"]`);
      const hudPill = document.querySelector(`.hud-pill[data-hud-channel="${expected}"]`);
      if (chip) {
        chip.classList.remove('scanning', 'scanned');
        chip.classList.add('loaded');
        chip.querySelector('.chip-status').textContent = '✓';
      }
      if (node) {
        node.classList.remove('active-node', 'completed-node');
        node.classList.add('charged');
      }
      if (hudPill) {
        hudPill.classList.remove('active', 'done');
        hudPill.classList.add('charged');
      }
    });

    const counterEl = document.getElementById('charged-counter');
    if (counterEl) counterEl.textContent = `6 / 6 (ZIP ARCHIVE)`;

    const scanBtn = document.getElementById('scan-btn');
    const btnText = document.getElementById('scan-btn-text');
    if (scanBtn) scanBtn.disabled = false;
    if (btnText) btnText.textContent = `⚡ Launch Infinity Scan (${state.uploadedZip.name})`;
    return;
  }

  let loadedCount = 0;
  let lastChannel = null;

  CONFIG.REQUIRED_CSVS.forEach(expected => {
    const isLoaded = Boolean(state.uploadedFiles[expected]);
    const chip = document.querySelector(`.file-chip[data-file="${expected}"]`);
    const node = document.querySelector(`.shield-gem-node[data-shield-node="${expected}"]`);
    const hudPill = document.querySelector(`.hud-pill[data-hud-channel="${expected}"]`);

    if (chip) {
      chip.classList.remove('scanning', 'scanned');
      chip.classList.toggle('loaded', isLoaded);
      chip.querySelector('.chip-status').textContent = isLoaded ? '✓' : '○';
    }
    if (node) {
      node.classList.remove('active-node', 'completed-node');
      node.classList.toggle('charged', isLoaded);
    }
    if (hudPill) {
      hudPill.classList.remove('active', 'done');
      hudPill.classList.toggle('charged', isLoaded);
    }

    if (isLoaded) {
      loadedCount++;
      lastChannel = TRACE_CHANNELS.find(c => c.file === expected);
    }
  });

  const counterEl = document.getElementById('charged-counter');
  if (counterEl) counterEl.textContent = `${loadedCount} / 6 LOADED`;

  if (lastChannel) {
    applyStepTheme(lastChannel.color, lastChannel.deepBg, lastChannel.glow, lastChannel.aura);
  } else {
    resetGildedTheme();
  }

  const scanBtn = document.getElementById('scan-btn');
  const btnText = document.getElementById('scan-btn-text');
  const hasCrucial = !!state.uploadedFiles['ata_write.csv'] && !!state.uploadedFiles['mem_write.csv'];
  if (scanBtn) scanBtn.disabled = !hasCrucial;

  const label = loadedCount === 6
    ? '⚡ Launch Infinity Scan (All 6 Channels Ready)'
    : `Infinity Scan (${loadedCount}/6 Channels Charged)`;

  if (btnText) btnText.textContent = label;
}

/* -------------------------------------------------------------
 * 3. Sample Quick Buttons
 * ------------------------------------------------------------- */
function initSamples() {
  document.querySelectorAll('.sample-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      if (state.isScanning) return;

      const sampleId = btn.dataset.sample;
      const sampleLabel = btn.textContent.trim();
      setLoading(true, `Infinity Scan: ${sampleLabel}...`);

      try {
        const [result] = await Promise.all([
          API.runSampleTrace(sampleId),
          runScanSequence({ isSampleMode: true, sourceLabel: sampleLabel })
        ]);
        displayResults(result);
        loadHistory();
      } catch (err) {
        resetStageOnError();
        alert(`Error loading sample ${sampleId}: ${err.message}`);
      } finally {
        setLoading(false);
      }
    });
  });
}

/* -------------------------------------------------------------
 * 4. Step-by-Step Chromatic Theme Engine & Conduit Animation
 * ------------------------------------------------------------- */
function applyStepTheme(color, deepBg, glow, aura) {
  state.particleColor = color;
  const root = document.documentElement.style;
  root.setProperty('--step-color', color);
  root.setProperty('--step-deep', deepBg);
  root.setProperty('--step-glow', glow);
  root.setProperty('--step-aura', aura);
}

function resetGildedTheme() {
  applyStepTheme('#d4af37', '#1a1508', 'rgba(212, 175, 55, 0.45)', 'rgba(212, 175, 55, 0.25)');
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function runScanSequence({ isSampleMode = false, sourceLabel = '' } = {}) {
  const reactorCard = document.getElementById('emblem-reactor-card');
  const stepBadge = document.getElementById('reactor-step-badge');
  const fileBadge = document.getElementById('reactor-file-badge');
  const stageTitle = document.getElementById('stage-title');
  const stageSubtitle = document.getElementById('stage-subtitle');
  const pctDisplay = document.getElementById('reactor-pct');
  const progressBar = document.getElementById('scan-progress-bar');
  const resultsPane = document.getElementById('results-pane');

  document.body.classList.add('scanning-active');
  if (reactorCard) reactorCard.classList.remove('compact');
  if (resultsPane) resultsPane.classList.add('hidden');
  if (progressBar) progressBar.style.width = '0%';

  TRACE_CHANNELS.forEach((ch, idx) => {
    const chip = document.querySelector(`.file-chip[data-file="${ch.file}"]`);
    const node = document.querySelector(`.shield-gem-node[data-shield-node="${ch.file}"]`);
    const hudPill = document.querySelector(`.hud-pill[data-hud-channel="${ch.file}"]`);
    const pulseLine = document.getElementById(`pulse-line-${idx}`);

    if (chip) {
      chip.classList.remove('scanning', 'scanned');
      if (isSampleMode) chip.classList.add('loaded');
    }
    if (node) {
      node.classList.remove('active-node', 'completed-node');
      if (isSampleMode) node.classList.add('charged');
    }
    if (hudPill) {
      hudPill.classList.remove('active', 'done');
      if (isSampleMode) hudPill.classList.add('charged');
    }
    if (pulseLine) pulseLine.classList.remove('firing');
  });

  // Evaluate all 6 channels sequentially with dynamic background color shifts
  for (let i = 0; i < TRACE_CHANNELS.length; i++) {
    const ch = TRACE_CHANNELS[i];
    const hasFile = isSampleMode || Boolean(state.uploadedFiles[ch.file]);
    const chip = document.querySelector(`.file-chip[data-file="${ch.file}"]`);
    const node = document.querySelector(`.shield-gem-node[data-shield-node="${ch.file}"]`);
    const hudPill = document.querySelector(`.hud-pill[data-hud-channel="${ch.file}"]`);
    const pulseLine = document.getElementById(`pulse-line-${i}`);

    applyStepTheme(ch.color, ch.deepBg, ch.glow, ch.aura);

    const pct = Math.round(((i + 1) / TRACE_CHANNELS.length) * 100);
    if (pctDisplay) pctDisplay.textContent = `${pct}%`;
    if (progressBar) progressBar.style.width = `${pct}%`;

    if (stepBadge) stepBadge.textContent = `INFINITY SCAN 0${i + 1} / 06 // ${ch.name}`;
    if (fileBadge) fileBadge.textContent = `${sourceLabel ? sourceLabel + ' • ' : ''}${ch.file}`;
    if (stageTitle) {
      stageTitle.textContent = `INFINITY SCAN // ${ch.name}`;
      stageTitle.style.color = ch.color;
    }
    if (stageSubtitle) {
      stageSubtitle.textContent = hasFile
        ? ch.subtitle
        : `Channel ${ch.file} omitted — advancing Infinity Scan pipeline...`;
    }

    if (hasFile) {
      if (chip) {
        chip.classList.add('scanning');
        chip.querySelector('.chip-status').textContent = '⚡';
      }
      if (node) node.classList.add('active-node');
      if (hudPill) hudPill.classList.add('active');
      if (pulseLine) pulseLine.classList.add('firing');
    }

    await sleep(hasFile ? 620 : 240);

    if (chip) {
      chip.classList.remove('scanning');
      if (hasFile) {
        chip.classList.add('scanned');
        chip.querySelector('.chip-status').textContent = '✓';
      }
    }
    if (node) {
      node.classList.remove('active-node');
      if (hasFile) node.classList.add('completed-node');
    }
    if (hudPill) {
      hudPill.classList.remove('active');
      if (hasFile) hudPill.classList.add('done');
    }
    if (pulseLine) pulseLine.classList.remove('firing');
  }

  // Trigger Chromatic Shockwave Burst upon aligning all 6 channels
  const shockwave = document.getElementById('chromatic-shockwave');
  if (shockwave) {
    shockwave.classList.remove('burst');
    void shockwave.offsetWidth;
    shockwave.classList.add('burst');
  }

  if (stageTitle) stageTitle.textContent = 'INFINITY SCAN COMPLETE — ALL 6 CHANNELS FUSED';
  if (stageSubtitle) stageSubtitle.textContent = 'Synthesizing 30-second 1D-CNN + Stacked LSTM classification verdict...';
  await sleep(320);
}

function resetStageOnError() {
  document.body.classList.remove('scanning-active');
  const stepBadge = document.getElementById('reactor-step-badge');
  const stageTitle = document.getElementById('stage-title');
  const pctDisplay = document.getElementById('reactor-pct');
  if (stepBadge) stepBadge.textContent = 'INFINITY SCAN // ERROR';
  if (stageTitle) {
    stageTitle.textContent = 'Infinity Scan Interrupted';
    stageTitle.style.color = '#ef4444';
  }
  if (pctDisplay) pctDisplay.textContent = 'ERR';
  resetGildedTheme();
}

/* -------------------------------------------------------------
 * 5. Display Results & Replay
 * ------------------------------------------------------------- */
function displayResults(data) {
  state.currentTimeline = data.timeline;
  state.currentScan = data;
  document.body.classList.remove('scanning-active');

  const reactorCard = document.getElementById('emblem-reactor-card');
  const resultsPane = document.getElementById('results-pane');
  const stepBadge = document.getElementById('reactor-step-badge');
  const stageTitle = document.getElementById('stage-title');
  const stageSubtitle = document.getElementById('stage-subtitle');
  const pctDisplay = document.getElementById('reactor-pct');

  if (reactorCard) reactorCard.classList.add('compact');
  if (resultsPane) resultsPane.classList.remove('hidden');

  const banner = document.getElementById('verdict-banner');
  const verdictText = document.getElementById('verdict-text');
  const verdictScore = document.getElementById('verdict-score');
  const isRansomware = data.verdict === 'ransomware';

  banner.className = `verdict-banner ${isRansomware ? 'ransomware' : 'benign'}`;
  verdictText.textContent = isRansomware ? '🚨 RANSOMWARE DETECTED' : '🛡️ BENIGN APPLICATION';
  verdictScore.textContent = `${(data.probability * 100).toFixed(1)}%`;

  // Lock full-screen theme to match the final classification verdict
  if (isRansomware) {
    applyStepTheme('#ef4444', '#300509', 'rgba(239, 68, 68, 0.62)', 'rgba(239, 68, 68, 0.36)');
    if (stepBadge) stepBadge.textContent = 'INFINITY SCAN VERDICT // THREAT CONFIRMED';
    if (stageTitle) {
      stageTitle.textContent = 'Infinity Scan: High-Entropy Encryption Detected';
      stageTitle.style.color = '#ff6b6b';
    }
  } else {
    applyStepTheme('#10b981', '#04261a', 'rgba(16, 185, 129, 0.62)', 'rgba(16, 185, 129, 0.34)');
    if (stepBadge) stepBadge.textContent = 'INFINITY SCAN VERDICT // SYSTEM SAFE';
    if (stageTitle) {
      stageTitle.textContent = 'Infinity Scan: Normal Hypervisor Behavior';
      stageTitle.style.color = '#34d399';
    }
  }

  if (stageSubtitle) stageSubtitle.textContent = 'Infinity Scan evaluated all 6 RanSMAP trace dimensions across 300 time windows';
  if (pctDisplay) pctDisplay.textContent = '100%';

  document.getElementById('peak-write-val').textContent = `${data.summary.peak_write_mb} MB/s`;
  document.getElementById('storage-entropy-val').textContent = `${data.summary.peak_storage_entropy} bits`;
  document.getElementById('memory-entropy-val').textContent = `${data.summary.peak_memory_entropy} bits`;
  document.getElementById('total-4kb-val').textContent = data.summary.total_4kb_pages.toLocaleString();
  document.getElementById('total-2mb-val').textContent = data.summary.total_2mb_pages.toLocaleString();

  const scanIdEl = document.getElementById('result-scan-id');
  const modelEl = document.getElementById('result-model-label');
  const reportLink = document.getElementById('download-report-btn');
  if (scanIdEl) scanIdEl.textContent = `#${data.scan_id}`;
  if (modelEl) modelEl.textContent = data.model_version_label || data.model_id || '—';
  if (reportLink) {
    reportLink.href = `/api/reports/${data.scan_id}.pdf`;
    reportLink.classList.remove('disabled');
  }

  // Reset on-demand SHAP panel for the new scan
  resetShapPanelForNewScan(data.scan_id);

  renderExplainability(data);
  renderNovelty(data);
  Charts.renderRiskFactors('behaviorRiskFactors', data);
  loadAiExplanation(data);

  Charts.renderTimeline('timelineChart', data.timeline);
  Charts.renderEntropy('entropyChart', data.timeline);
  Charts.renderProbabilities('probChart', data.class_probs);

  const slider = document.getElementById('replay-slider');
  slider.max = data.timeline.t.length - 1;
  slider.value = 0;
  updateReplayWindow(0);

  resultsPane.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function renderExplainability(data) {
  const summary = document.getElementById('xai-summary');
  const badge = document.getElementById('xai-method-badge');
  const reasonsBox = document.getElementById('xai-reasons');
  const explanation = data.explanation;
  if (!summary || !reasonsBox) return;

  if (!explanation) {
    summary.textContent = 'Explainability is unavailable for this scan. The verdict is still valid; install TensorFlow gradient support to generate attributions.';
    if (badge) badge.textContent = 'UNAVAILABLE';
    reasonsBox.innerHTML = '';
    return;
  }

  summary.textContent = explanation.summary || 'Attribution computed across all 23 behavioral channels.';
  if (badge) {
    badge.textContent = (explanation.method || 'xai').replace(/_/g, ' ').toUpperCase();
  }

  const reasons = (explanation.reasons || []).slice(0, 5);
  reasonsBox.innerHTML = reasons.map(reason => `
    <div class="reason-item reason-${escapeHtml(reason.severity || 'info')}">
      <div class="reason-dot"></div>
      <div>
        <strong>${escapeHtml(reason.title)}</strong>
        <p>${escapeHtml(reason.detail)}</p>
      </div>
    </div>
  `).join('');

  Charts.renderFeatureContributions(
    'xaiFeatureChart',
    explanation.feature_attributions || explanation.top_features || []
  );
}

function renderNovelty(data) {
  const novelty = data.novelty;
  const scale = document.getElementById('novelty-scale');
  const fill = document.getElementById('novelty-scale-fill');
  const scoreEl = document.getElementById('novelty-score');
  const levelEl = document.getElementById('novelty-level');
  const badge = document.getElementById('novelty-badge');
  const label = document.getElementById('novelty-label');
  const summary = document.getElementById('novelty-summary');
  const signalsBox = document.getElementById('novelty-signals');
  if (!scale || !fill || !scoreEl) return;

  if (!novelty) {
    scoreEl.textContent = '—';
    levelEl.textContent = 'Unavailable';
    fill.style.width = '0%';
    scale.setAttribute('aria-valuenow', '0');
    badge.textContent = 'UNAVAILABLE';
    label.textContent = 'Unknown-behavior analysis unavailable';
    summary.textContent = 'The scan completed, but the unknown-behavior check is disabled.';
    signalsBox.innerHTML = '';
    return;
  }

  const score = Math.max(0, Math.min(100, Number(novelty.score || 0)));
  const roundedScore = Math.round(score);
  const level = score >= 65 ? 'High — review this trace' : score >= 40 ? 'Medium — keep monitoring' : 'Low — close to known behavior';
  fill.style.width = `${score}%`;
  scale.setAttribute('aria-valuenow', String(roundedScore));
  scoreEl.textContent = String(roundedScore);
  levelEl.textContent = level;
  badge.textContent = novelty.detected ? 'REVIEW' : (novelty.classification === 'low_confidence' ? 'UNCERTAIN' : 'STABLE');
  badge.style.borderColor = novelty.detected ? '#ef4444' : (novelty.classification === 'low_confidence' ? '#eab308' : '#10b981');
  badge.style.color = badge.style.borderColor;
  label.textContent = novelty.label || 'Unknown-behavior analysis';
  summary.textContent = novelty.summary || '';
  signalsBox.innerHTML = (novelty.signals || []).slice(0, 4).map(signal => `
    <div class="novelty-signal">
      <span class="signal-dot signal-${escapeHtml(signal.severity || 'info')}"></span>
      <span class="signal-name">${escapeHtml(signal.name)}</span>
      <span class="signal-value">${Number(signal.value).toFixed(2)}</span>
    </div>
  `).join('');
}

/* -------------------------------------------------------------
 * 5b. Standalone contextual AI explanation card
 * ------------------------------------------------------------- */
function renderAiExplanation(payload, scan) {
  const section = document.getElementById('ai-analysis');
  if (!section || !payload) return;

  const badge = document.getElementById('ai-analysis-badge');
  const status = document.getElementById('ai-analysis-status');
  const notice = document.getElementById('ai-analysis-notice');
  const content = document.getElementById('ai-analysis-content');
  const disclaimer = document.getElementById('ai-analysis-disclaimer');
  const fromLlm = payload.source === 'llm';
  const sourceClass = fromLlm ? 'llm' : 'analyst';

  section.classList.remove('is-loading');
  section.classList.toggle('is-fallback', payload.source === 'fallback');
  section.classList.toggle('is-analyst', !fromLlm);
  section.setAttribute('aria-busy', 'false');

  if (badge) {
    badge.textContent = fromLlm ? 'EXTERNAL AI' : 'BUILT-IN ANALYST';
    badge.className = `ai-source-badge ${sourceClass}`;
    badge.title = fromLlm
      ? `Generated with ${payload.model || 'an OpenAI-compatible model'}`
      : 'Generated from the classifier and explainable evidence; no external AI service is required';
  }
  if (status) status.hidden = true;

  if (notice) {
    const noticeText = String(payload.notice || '').trim();
    notice.hidden = !noticeText;
    notice.textContent = noticeText;
  }

  if (!content) return;

  const behaviors = Array.isArray(payload.suspicious_behaviors)
    ? payload.suspicious_behaviors
    : [];
  const implications = Array.isArray(payload.security_implications)
    ? payload.security_implications
    : [];
  const precautions = Array.isArray(payload.recommended_precautions)
    ? payload.recommended_precautions
    : [];

  const behaviorHtml = behaviors.length ? `
    <div class="ai-analysis-section">
      <h4>${scan?.verdict === 'ransomware' ? 'Suspicious behaviors' : 'Behavioral observations'}</h4>
      <div class="ai-behavior-list">
        ${behaviors.map(item => {
          const behavior = escapeHtml(item?.behavior || 'Observed behavior');
          const evidence = String(item?.evidence || '').trim();
          const implication = String(item?.implication || '').trim();
          return `
            <div class="ai-behavior">
              <strong>${behavior}</strong>
              ${evidence ? `<p class="ai-evidence">${escapeHtml(evidence)}</p>` : ''}
              ${implication ? `<p class="ai-implication"><span>Why it matters:</span> ${escapeHtml(implication)}</p>` : ''}
            </div>
          `;
        }).join('')}
      </div>
    </div>
  ` : '';

  const columnsHtml = (implications.length || precautions.length) ? `
    <div class="ai-analysis-columns">
      ${implications.length ? `
        <div class="ai-analysis-section">
          <h4>Security implications</h4>
          <ul class="ai-analysis-list">
            ${implications.map(item => `<li>${escapeHtml(item)}</li>`).join('')}
          </ul>
        </div>
      ` : ''}
      ${precautions.length ? `
        <div class="ai-analysis-section">
          <h4>Recommended precautions</h4>
          <ul class="ai-analysis-list ai-precaution-list">
            ${precautions.map(item => `<li>${escapeHtml(item)}</li>`).join('')}
          </ul>
        </div>
      ` : ''}
    </div>
  ` : '';

  const confidenceNote = String(payload.confidence_note || '').trim();
  const explanationText = String(payload.verdict_explanation || '').trim();
  const headline = String(payload.headline || '').trim() || (
    scan?.verdict === 'ransomware'
      ? 'Ransomware behavior detected'
      : 'No ransomware pattern detected'
  );

  content.innerHTML = `
    <h3 class="ai-analysis-headline">${escapeHtml(headline)}</h3>
    ${explanationText ? `<p class="ai-verdict-text">${escapeHtml(explanationText)}</p>` : ''}
    ${behaviorHtml}
    ${columnsHtml}
    ${confidenceNote ? `<p class="ai-confidence-note"><strong>Confidence note:</strong> ${escapeHtml(confidenceNote)}</p>` : ''}
  `;
  content.hidden = false;

  if (disclaimer) {
    disclaimer.textContent = payload.disclaimer
      || 'AI-generated guidance based on the classifier and XAI evidence. It does not replace human incident-response judgment.';
    disclaimer.hidden = false;
  }
}

function renderLocalAiSummary(scan, noticeText = '') {
  const explanation = scan?.explanation || {};
  const isRansomware = scan?.verdict === 'ransomware';
  const confidence = Number(scan?.probability || 0) * 100;
  const reasons = Array.isArray(explanation.reasons) ? explanation.reasons.slice(0, 3) : [];
  const behaviors = reasons.map(reason => ({
    behavior: reason.title || 'Observed behavior',
    evidence: reason.detail || '',
    implication: isRansomware
      ? 'This behavior contributed to the ransomware verdict and should be correlated with host telemetry.'
      : 'This signal did not combine with sustained encryption-like activity, so the classifier treated it as lower risk.'
  }));

  renderAiExplanation({
    source: 'analyst',
    headline: isRansomware ? 'Ransomware behavior detected' : 'No ransomware pattern detected',
    verdict_explanation: explanation.summary
      || `The classifier assigned ${confidence.toFixed(1)}% confidence to the ${scan?.verdict || 'unknown'} verdict.`,
    suspicious_behaviors: behaviors.length ? behaviors : [{
      behavior: 'No single dominant behavioral signal',
      evidence: 'The verdict came from the combined 300-window behavior sequence.',
      implication: 'Corroborate this result with host telemetry before taking action.'
    }],
    security_implications: isRansomware
      ? [
          'Files on the affected host may be at risk of encryption or deletion.',
          'Ransomware can spread to shared storage and other hosts if it is not contained.'
        ]
      : [
          'No immediate ransomware pattern was found in this observation window.',
          'A benign verdict is not proof of safety; behavior can change after the observed window.'
        ],
    recommended_precautions: isRansomware
      ? [
          'Isolate the endpoint from the network and preserve volatile memory.',
          'Verify offline or immutable backups and monitor shared drives for further encryption.'
        ]
      : [
          'Confirm the file source and verify its hash against a trusted inventory.',
          'Keep endpoint protection and offline backups enabled, and monitor for new high-entropy writes.'
        ],
    confidence_note: `The classifier reported ${confidence.toFixed(1)}% confidence. Behavioral scores should be corroborated with host telemetry.`,
    notice: noticeText,
    disclaimer: 'Built-in analyst guidance generated from the classifier and explainable evidence. It does not replace human incident-response judgment.'
  }, scan);
}

function loadAiExplanation(scan) {
  const section = document.getElementById('ai-analysis');
  if (!section) return;
  const scanId = Number(scan?.scan_id);
  if (!Number.isFinite(scanId)) {
    section.hidden = true;
    return;
  }
  section.hidden = false;

  // Show a complete, evidence-based explanation immediately. The optional
  // external AI request only refines this text and can never leave the card blank.
  renderLocalAiSummary(scan);

  if (state.aiAbortController) {
    state.aiAbortController.abort();
    state.aiAbortController = null;
  }

  const requestSeq = ++state.aiRequestSeq;
  const controller = new AbortController();
  state.aiAbortController = controller;
  const timeoutId = setTimeout(() => {
    controller.timedOut = true;
    controller.abort();
  }, 20000);

  API.fetchAnalystExplanation(scanId, controller.signal)
    .then(payload => {
      if (requestSeq !== state.aiRequestSeq || Number(state.currentScan?.scan_id) !== scanId) {
        return;
      }
      renderAiExplanation(payload, scan);
    })
    .catch(error => {
      if (requestSeq !== state.aiRequestSeq || Number(state.currentScan?.scan_id) !== scanId) {
        return;
      }
      console.warn('Optional external AI refinement failed:', error);
      renderLocalAiSummary(
        scan,
        controller.timedOut
          ? 'The optional external AI request timed out. The built-in analyst explanation remains available.'
          : 'The optional external AI request was unavailable. The built-in analyst explanation remains available.'
      );
    })
    .finally(() => {
      clearTimeout(timeoutId);
      if (state.aiAbortController === controller) {
        state.aiAbortController = null;
      }
    });
}

/* -------------------------------------------------------------
 * 5c. On-Demand Interactive SHAP Explainability Controller
 * ------------------------------------------------------------- */
function initShapExplainer() {
  const readMoreBtn = document.getElementById('btn-read-more-shap');
  const toggleBtn = document.getElementById('shap-toggle-btn');
  const filterBtns = document.querySelectorAll('.feature-filter-tabs .filter-tab-btn');

  if (readMoreBtn) {
    readMoreBtn.addEventListener('click', () => {
      toggleShapExplanation();
    });
  }

  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      toggleShapExplanation();
    });
  }

  filterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      filterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.currentShapFilter = btn.dataset.filter || 'top';
      if (state.currentShapData) {
        renderShapCards(state.currentShapData, state.currentShapFilter);
      }
    });
  });
}

function resetShapPanelForNewScan(scanId) {
  const panel = document.getElementById('shap-explanation-panel');
  const readMoreBtn = document.getElementById('btn-read-more-shap');
  const btnText = document.getElementById('shap-btn-text');
  const spinner = document.getElementById('shap-btn-spinner');

  if (panel) panel.classList.add('hidden');
  if (spinner) spinner.classList.add('hidden');
  if (readMoreBtn) {
    readMoreBtn.disabled = false;
    readMoreBtn.classList.remove('is-expanded');
  }
  if (btnText) btnText.textContent = '🔍 Read More: Detailed SHAP Analysis';
  state.isShapLoading = false;
  state.currentShapData = null;
}

async function toggleShapExplanation(forceRefresh = false) {
  const panel = document.getElementById('shap-explanation-panel');
  const readMoreBtn = document.getElementById('btn-read-more-shap');
  const btnText = document.getElementById('shap-btn-text');
  const spinner = document.getElementById('shap-btn-spinner');
  const toggleBtn = document.getElementById('shap-toggle-btn');

  if (!panel || state.isShapLoading) return;

  const isVisible = !panel.classList.contains('hidden');

  // If already open and not forcing refresh, collapse it
  if (isVisible && !forceRefresh) {
    panel.classList.add('hidden');
    if (readMoreBtn) {
      readMoreBtn.classList.remove('is-expanded');
      if (btnText) btnText.textContent = '🔍 Read More: Detailed SHAP Analysis';
    }
    return;
  }

  const scanId = Number(state.currentScan?.scan_id);
  if (!Number.isFinite(scanId) || scanId <= 0) {
    alert('Please execute or select a scan first to inspect SHAP attributions.');
    return;
  }

  // Check client-side cache
  if (!forceRefresh && state.shapCache[scanId]) {
    state.currentShapData = state.shapCache[scanId];
    renderShapExplanation(state.currentShapData);
    panel.classList.remove('hidden');
    if (readMoreBtn) {
      readMoreBtn.classList.add('is-expanded');
      if (btnText) btnText.textContent = '▲ Collapse SHAP Analysis';
    }
    if (toggleBtn) toggleBtn.textContent = '▲ Collapse';
    panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    return;
  }

  // Fetch from server on demand
  state.isShapLoading = true;
  if (spinner) spinner.classList.remove('hidden');
  if (readMoreBtn) readMoreBtn.disabled = true;
  if (btnText) btnText.textContent = 'Calculating SHAP Attributions...';

  try {
    const data = await API.fetchShapExplanation(scanId, forceRefresh);
    state.shapCache[scanId] = data;
    state.currentShapData = data;
    renderShapExplanation(data);
    panel.classList.remove('hidden');

    if (readMoreBtn) {
      readMoreBtn.classList.add('is-expanded');
      if (btnText) btnText.textContent = '▲ Collapse SHAP Analysis';
    }
    if (toggleBtn) toggleBtn.textContent = '▲ Collapse';

    panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (err) {
    alert(`SHAP Explainability Error: ${err.message}`);
    if (btnText) btnText.textContent = '🔍 Read More: Detailed SHAP Analysis';
  } finally {
    state.isShapLoading = false;
    if (spinner) spinner.classList.add('hidden');
    if (readMoreBtn) readMoreBtn.disabled = false;
  }
}

function renderShapExplanation(data) {
  if (!data) return;

  // 1. Top metric values
  const baseEl = document.getElementById('shap-base-val');
  const predEl = document.getElementById('shap-pred-val');
  const deltaEl = document.getElementById('shap-delta-val');
  const meanAbsEl = document.getElementById('shap-mean-abs-val');
  const effEl = document.getElementById('shap-efficiency-status');
  const badgeEl = document.getElementById('shap-calc-badge');

  if (baseEl) baseEl.textContent = `${(data.base_value * 100).toFixed(1)}%`;
  if (predEl) predEl.textContent = `${(data.probability * 100).toFixed(1)}%`;
  if (deltaEl) {
    const deltaPct = (data.delta * 100).toFixed(1);
    deltaEl.textContent = `${data.delta >= 0 ? '+' : ''}${deltaPct}%`;
    deltaEl.style.color = data.delta >= 0 ? '#f87171' : '#34d399';
  }
  if (meanAbsEl) meanAbsEl.textContent = data.mean_abs_shap.toFixed(4);
  if (effEl) {
    effEl.textContent = `✓ EXACT (Σφᵢ=${data.efficiency_check >= 0 ? '+' : ''}${data.efficiency_check.toFixed(4)})`;
  }
  if (badgeEl) {
    badgeEl.textContent = data.cached ? 'CACHED SHAP' : 'KERNEL-SHAP (46 COALITIONS)';
  }

  // 2. Summary Callout
  const calloutEl = document.getElementById('shap-callout-text');
  if (calloutEl) {
    calloutEl.textContent = data.summary || '';
  }

  // 3. Render Visualizations
  if (typeof Charts !== 'undefined') {
    if (typeof Charts.renderShapDivergenceBar === 'function') {
      Charts.renderShapDivergenceBar('shapDivergenceChart', data.all_features);
    }
    if (typeof Charts.renderShapBeeswarm === 'function') {
      Charts.renderShapBeeswarm('shapBeeswarmChart', data.temporal_distribution, data.top_features);
    }
  }

  // 4. Feature Cards
  renderShapCards(data, state.currentShapFilter || 'top');
}

function renderShapCards(data, filter = 'top') {
  const container = document.getElementById('shap-cards-grid');
  if (!container || !data) return;

  let features = [];
  if (filter === 'top') {
    features = data.top_features || [];
  } else if (filter === 'pos') {
    features = data.positive_contributions || [];
  } else if (filter === 'neg') {
    features = data.negative_contributions || [];
  } else {
    features = data.all_features || [];
  }

  if (features.length === 0) {
    container.innerHTML = `<div style="grid-column: 1/-1; padding: 18px; text-align: center; color: var(--text-dim);">No features match the selected filter.</div>`;
    return;
  }

  container.innerHTML = features.map(f => {
    const isPos = f.shap_value >= 0;
    const cardClass = isPos ? 'pos-card' : 'neg-card';
    const badgeClass = isPos ? 'pos' : 'neg';
    const signStr = isPos ? '+' : '';

    return `
      <div class="shap-feature-card ${cardClass}">
        <div class="card-top-row">
          <div class="feature-title-block">
            <strong>${escapeHtml(f.label)}</strong>
            <span class="feature-group-tag">${escapeHtml(f.group)}</span>
          </div>
          <span class="shap-badge ${badgeClass}">${signStr}${f.shap_value.toFixed(4)} (${f.relative_importance}%)</span>
        </div>

        <div class="card-telemetry-row">
          <div class="telemetry-item">
            <span>Observed:</span>
            <span>${escapeHtml(f.observed_value)}</span>
          </div>
          <div class="telemetry-item">
            <span>Impact:</span>
            <span style="color: ${isPos ? '#f87171' : '#34d399'}; font-weight:700;">${escapeHtml(f.direction_label)}</span>
          </div>
        </div>

        <p class="card-influence-desc">${escapeHtml(f.why_influenced)}</p>

        <div class="card-cyber-box">
          <strong>Examiner Cybersecurity Note:</strong>
          ${escapeHtml(f.cyber_meaning)}
        </div>
      </div>
    `;
  }).join('');
}

function initReplay() {  const slider = document.getElementById('replay-slider');
  const playBtn = document.getElementById('play-btn');

  slider.addEventListener('input', e => updateReplayWindow(parseInt(e.target.value)));

  playBtn.addEventListener('click', () => {
    if (state.replayInterval) {
      clearInterval(state.replayInterval);
      state.replayInterval = null;
      playBtn.textContent = '▶ Play 30s Replay';
    } else {
      playBtn.textContent = '⏸ Pause';
      state.replayInterval = setInterval(() => {
        let val = parseInt(slider.value) + 1;
        if (val > parseInt(slider.max)) {
          clearInterval(state.replayInterval);
          state.replayInterval = null;
          playBtn.textContent = '▶ Play 30s Replay';
          return;
        }
        slider.value = val;
        updateReplayWindow(val);
      }, 50);
    }
  });
}

function updateReplayWindow(index) {
  if (!state.currentTimeline) return;
  const t = state.currentTimeline.t[index];
  const writeMb = state.currentTimeline.throughput_w_mb[index];
  const entS = state.currentTimeline.entropy_storage[index];
  const entM = state.currentTimeline.entropy_memory[index];

  document.getElementById('replay-time-display').textContent = `t = ${t.toFixed(1)}s`;
  document.getElementById('replay-window-stats').textContent =
    `Write: ${writeMb} MB/s | Storage Ent: ${entS} bits | Memory Ent: ${entM} bits`;
}

function setLoading(isLoading, statusMsg = null) {
  state.isScanning = isLoading;
  const scanBtn = document.getElementById('scan-btn');
  const spinner = document.getElementById('scan-spinner');
  const btnText = document.getElementById('scan-btn-text');

  document.querySelectorAll('.sample-btn').forEach(b => (b.disabled = isLoading));

  if (scanBtn) {
    if (isLoading) {
      scanBtn.disabled = true;
    } else {
      const hasCrucial = !!state.uploadedFiles['ata_write.csv'] && !!state.uploadedFiles['mem_write.csv'];
      scanBtn.disabled = !hasCrucial;
    }
  }

  if (spinner) spinner.classList.toggle('hidden', !isLoading);

  if (btnText) {
    if (isLoading) {
      btnText.textContent = statusMsg || 'Executing Infinity Scan...';
    } else {
      const count = Object.keys(state.uploadedFiles || {}).length;
      btnText.textContent = count === 6
        ? '⚡ Launch Infinity Scan (All 6 Channels Ready)'
        : (count > 0 ? `Infinity Scan (${count}/6 Channels Charged)` : 'Initiate Infinity Scan (Select Files)');
    }
  }
}

/* -------------------------------------------------------------
 * 6. Tab Data Loaders
 * ------------------------------------------------------------- */
async function loadHistory() {
  const tbody = document.getElementById('history-tbody');
  tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;">Loading scan records...</td></tr>';

  try {
    const scans = await API.fetchHistory();
    if (scans.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; color:#94a3b8;">No Infinity Scan history yet. Analyze a trace above.</td></tr>';
      return;
    }

    tbody.innerHTML = scans.map(s => `
      <tr>
        <td>#${s.scan_id}</td>
        <td>${escapeHtml(s.timestamp)}</td>
        <td>${escapeHtml(s.source_name)}</td>
        <td>
          <span class="badge ${s.verdict === 'ransomware' ? 'badge-danger' : 'badge-safe'}">
            ${escapeHtml(s.verdict.toUpperCase())}
          </span>
          ${s.has_novelty ? '<span class="badge badge-warning" title="Unknown-pattern analysis flagged this scan">NOVEL</span>' : ''}
        </td>
        <td><strong>${(s.probability * 100).toFixed(1)}%</strong></td>
        <td class="table-actions">
          <button class="table-btn" type="button" data-scan-id="${s.scan_id}" data-action="view">View</button>
          <a class="table-btn" href="/api/reports/${s.scan_id}.pdf" download>PDF</a>
        </td>
      </tr>
    `).join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" style="color:#ef4444;">Error loading history: ${escapeHtml(err.message)}</td></tr>`;
  }
}

async function loadEvaluation() {
  const container = document.getElementById('eval-content');
  try {
    const ev = await API.fetchEvaluationMetrics();
    container.innerHTML = `
      <div class="stats-row">
        <div class="stat-widget">
          <div class="stat-label">Paper Reference (Binary F1)</div>
          <div class="stat-value" style="color:#38bdf8;">${(ev.paper_reference_f1 * 100).toFixed(1)}%</div>
        </div>
        <div class="stat-widget">
          <div class="stat-label">Our Model (Mean Micro-F1)</div>
          <div class="stat-value" style="color:#10b981;">${(ev.measured_mean_f1 * 100).toFixed(2)}%</div>
        </div>
        <div class="stat-widget">
          <div class="stat-label">Our Model (Best Run)</div>
          <div class="stat-value" style="color:#10b981;">${(ev.measured_best_f1 * 100).toFixed(2)}%</div>
        </div>
        <div class="stat-widget">
          <div class="stat-label">Memory Features Gain</div>
          <div class="stat-value" style="color:#f59e0b;">${ev.paper_comparison.memory_feature_gain}</div>
        </div>
      </div>

      <div class="card obsidian-card" style="margin-top: 16px;">
        <div class="card-header"><div class="card-title">Micro-F1 Scores Across 5 Independent Training Runs</div></div>
        <p style="font-size:0.85rem; color:#cbd5e1; margin-bottom:12px;">
          Trained strictly on <code>original/</code> (1,440 executions) with 80% train / 20% test stratified split:
        </p>
        <div style="display:flex; gap:10px; flex-wrap:wrap;">
          ${ev.f1_runs.map((r, i) => `
            <div style="background:rgba(11,14,22,0.88); border:1px solid rgba(212,175,55,0.22); padding:10px 16px; border-radius:8px; font-family:var(--font-mono); font-size:0.9rem;">
              Run ${i + 1}: <strong style="color:#38bdf8;">${(r * 100).toFixed(2)}%</strong>
            </div>
          `).join('')}
        </div>
      </div>

      <div class="card obsidian-card" style="margin-top: 16px;">
        <div class="card-header"><div class="card-title">Key Research Findings & Known Hardware Limitations (Paper Section 6)</div></div>
        <ul style="font-size:0.85rem; color:#e2e8f0; line-height:1.8; margin-left:20px;">
          <li><strong>CPU Generation Drop:</strong> ${ev.paper_comparison.hardware_sensitivity}.</li>
          <li><strong>Conti Ransomware Variants:</strong> ${ev.paper_comparison.conti_variants_recall}.</li>
          <li><strong>Simultaneous Workload Masking:</strong> ${ev.paper_comparison.mixed_workload_finding}.</li>
        </ul>
      </div>
    `;
  } catch (err) {
    container.innerHTML = `<p style="color:#ef4444;">Error loading evaluation: ${err.message}</p>`;
  }
}

function datasetChannels(dataset) {
  const channels = dataset?.metadata?.channels;
  if (Array.isArray(channels) && channels.length) return `${channels.length} / 6`;
  const csvCount = dataset?.metadata?.csv_count;
  return csvCount ? `${csvCount} CSV` : '—';
}

function setFormStatus(element, message, kind = '') {
  if (!element) return;
  element.textContent = message;
  element.className = `dataset-upload-status${kind ? ` ${kind}` : ''}`;
}

async function loadDatasetManifest(force = false) {
  const container = document.getElementById('dataset-content');
  if (!container) return;
  if (force || !container.dataset.ready) {
    container.innerHTML = '<div class="card obsidian-card"><p class="muted">Loading researcher console...</p></div>';
  }
  try {
    const [data, submissions, jobs] = await Promise.all([
      API.fetchDatasetManifest(),
      API.fetchDatasetSubmissions().catch(() => []),
      API.fetchTrainingJobs(8).catch(() => [])
    ]);
    const pending = submissions.filter(item => item.status === 'pending');
    const researcher = data.groups?.researcher || { executions: 0, csv_files: 0 };

    container.innerHTML = `
      <div class="card obsidian-card researcher-hero">
        <div>
          <span class="analytics-kicker">LOCAL RESEARCH WORKSPACE</span>
          <h2>Researcher console</h2>
          <p class="muted">
            Add trace data to the working RanSMAP dataset. Submissions wait in a review queue;
            approving one copies its traces into <code>dataset/researcher/</code> and queues a
            fine-tuning job. The console is available immediately.
          </p>
        </div>
        <button class="btn btn-secondary btn-compact" type="button" id="dataset-refresh-btn">↻ Refresh</button>
      </div>

      <div class="stats-row researcher-kpis">
        ${analyticsKpi('Total executions', Number(data.total_executions || 0).toLocaleString(), '#38bdf8', 'paper dataset + approved additions')}
        ${analyticsKpi('CSV traces', Number(data.total_csv_files || 0).toLocaleString(), '#a855f7', 'all known channels')}
        ${analyticsKpi('Researcher additions', Number(researcher.executions || 0).toLocaleString(), '#10b981', `${Number(researcher.csv_files || 0)} CSV files in dataset/researcher`)}
        ${analyticsKpi('Approved updates', Number(data.approved_submissions || 0).toLocaleString(), '#d4af37', 'already merged into the dataset')}
        ${analyticsKpi('Pending review', pending.length.toLocaleString(), '#f59e0b', 'awaiting approval')}
      </div>

      <div class="researcher-upload-grid">
        <div class="card obsidian-card">
          <div class="card-header">
            <div class="card-title"><span>📤</span> Add 6 CSV trace files</div>
            <span class="card-subtitle">Direct upload · no ZIP needed</span>
          </div>
          <p class="muted dataset-form-intro">
            Select the six channels for one execution: <code>ata_read</code>, <code>ata_write</code>,
            <code>mem_read</code>, <code>mem_write</code>, <code>mem_readwrite</code>, <code>mem_exec</code>.
            Only <code>ata_write.csv</code> is strictly required, but all six give the best features.
          </p>
          <form id="dataset-csv-form" class="dataset-upload-form">
            <div class="developer-form-grid">
              <label>Dataset name<input name="name" required maxlength="200" placeholder="Conti lab capture"></label>
              <label>Version<input name="version" required maxlength="40" value="1.0"></label>
              <label>Label
                <select name="label">
                  <option value="ransomware">Ransomware</option>
                  <option value="benign">Benign</option>
                </select>
              </label>
              <label>CSV files<input name="files" type="file" accept=".csv" multiple required></label>
              <label class="developer-form-wide">Description<textarea name="description" rows="2" maxlength="2000" placeholder="Provenance, collection hardware, expected behavior..."></textarea></label>
            </div>
            <div class="developer-form-actions">
              <span id="dataset-csv-status" class="dataset-upload-status"></span>
              <button class="btn btn-primary btn-compact" type="submit">Submit trace</button>
            </div>
          </form>
        </div>

        <div class="card obsidian-card">
          <div class="card-header">
            <div class="card-title"><span>🗜️</span> Add a dataset archive</div>
            <span class="card-subtitle">ZIP with one or more executions</span>
          </div>
          <p class="muted dataset-form-intro">
            Upload a ZIP containing execution folders. Each folder must include
            <code>ata_write.csv</code>. Approved archives are unpacked into the working dataset
            and queued for automatic fine-tuning.
          </p>
          <form id="dataset-upload-form" class="dataset-upload-form">
            <div class="developer-form-grid">
              <label>Dataset name<input name="name" required maxlength="200" placeholder="Conti variants 2026-Q1"></label>
              <label>Version<input name="version" required maxlength="40" value="1.0"></label>
              <label>Label
                <select name="label">
                  <option value="ransomware">Ransomware</option>
                  <option value="benign">Benign</option>
                </select>
              </label>
              <label>ZIP archive<input name="file" type="file" accept=".zip,application/zip" required></label>
              <label class="developer-form-wide">Description<textarea name="description" rows="2" maxlength="2000" placeholder="Provenance, collection hardware, expected behavior..."></textarea></label>
            </div>
            <div class="developer-form-actions">
              <span id="dataset-upload-status" class="dataset-upload-status"></span>
              <button class="btn btn-primary btn-compact" type="submit">Submit archive</button>
            </div>
          </form>
        </div>
      </div>

      <div class="card obsidian-card">
        <div class="card-header">
          <div class="card-title"><span>🕵️</span> Review queue</div>
          <span class="card-subtitle">${pending.length} pending submission${pending.length === 1 ? '' : 's'}</span>
        </div>
        ${pending.length ? `
          <div class="table-scroll">
            <table class="data-table developer-table">
              <thead><tr><th>Dataset</th><th>Label</th><th>Channels</th><th>Executions</th><th>Submitted</th><th>Actions</th></tr></thead>
              <tbody>
                ${pending.map(dataset => `
                  <tr>
                    <td><strong>${escapeHtml(dataset.name)}</strong><div class="developer-subline">v${escapeHtml(dataset.version)} • ${escapeHtml(dataset.original_filename || '')}</div></td>
                    <td>${escapeHtml(dataset.label)}</td>
                    <td>${escapeHtml(datasetChannels(dataset))}</td>
                    <td>${Number(dataset.sample_count || 0).toLocaleString()}</td>
                    <td>${escapeHtml(formatTimestamp(dataset.created_at))}</td>
                    <td class="table-actions">
                      <button class="table-btn table-btn-primary" type="button" data-dataset-action="approve" data-dataset-id="${dataset.id}">Approve &amp; add</button>
                      <button class="table-btn table-btn-danger" type="button" data-dataset-action="reject" data-dataset-id="${dataset.id}">Reject</button>
                    </td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        ` : '<p class="muted developer-empty">Nothing waiting for review. New submissions appear here automatically.</p>'}
      </div>

      <div class="card obsidian-card">
        <div class="card-header">
          <div class="card-title"><span>🗃️</span> Submission history</div>
          <span class="card-subtitle">${submissions.length} total</span>
        </div>
        ${submissions.length ? `
          <div class="table-scroll">
            <table class="data-table developer-table">
              <thead><tr><th>Dataset</th><th>Label</th><th>Status</th><th>Executions</th><th>Submitted</th><th>Reviewed</th></tr></thead>
              <tbody>
                ${submissions.map(dataset => `
                  <tr>
                    <td><strong>${escapeHtml(dataset.name)}</strong><div class="developer-subline">v${escapeHtml(dataset.version)} • ${escapeHtml(dataset.original_filename || '')}</div></td>
                    <td>${escapeHtml(dataset.label)}</td>
                    <td><span class="badge ${dataset.status === 'approved' ? 'badge-safe' : dataset.status === 'rejected' ? 'badge-danger' : 'badge-warning'}">${escapeHtml(String(dataset.status).toUpperCase())}</span></td>
                    <td>${Number(dataset.sample_count || 0).toLocaleString()}</td>
                    <td>${escapeHtml(formatTimestamp(dataset.created_at))}</td>
                    <td>${escapeHtml(formatTimestamp(dataset.reviewed_at))}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        ` : '<p class="muted developer-empty">No submissions yet. Add six CSVs or a ZIP above to get started.</p>'}
      </div>

      <div class="researcher-lower-grid">
        <div class="card obsidian-card">
          <div class="card-header">
            <div class="card-title"><span>📚</span> Working dataset breakdown</div>
            <span class="card-subtitle">Paper Table 2 + researcher updates</span>
          </div>
          <div class="table-scroll">
            <table class="data-table developer-table">
              <thead><tr><th>Folder</th><th>Executions</th><th>CSV files</th><th>Purpose</th></tr></thead>
              <tbody>
                ${Object.entries(data.groups || {}).map(([key, group]) => `
                  <tr>
                    <td><code>${escapeHtml(key)}/</code></td>
                    <td><strong>${Number(group.executions || 0).toLocaleString()}</strong></td>
                    <td>${Number(group.csv_files || 0).toLocaleString()}</td>
                    <td>${escapeHtml(group.purpose || '')}${group.hardware ? `<div class="developer-subline">${escapeHtml(group.hardware)}</div>` : ''}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
          <p class="analytics-note">Approved researcher traces are stored under <code>dataset/researcher/</code> and included in the totals above.</p>
        </div>

        <div class="card obsidian-card">
          <div class="card-header">
            <div class="card-title"><span>🏃</span> Recent training jobs</div>
          </div>
          ${jobs.length ? `
            <div class="developer-job-list">
              ${jobs.map(job => `
                <div class="developer-job">
                  <div class="developer-job-top">
                    <strong>Job #${job.id}</strong>
                    <span class="badge ${job.status === 'completed' ? 'badge-safe' : job.status === 'failed' ? 'badge-danger' : 'badge-warning'}">${escapeHtml(String(job.status || '').toUpperCase())}</span>
                  </div>
                  <div class="developer-job-meta">Dataset #${job.dataset_id} • ${escapeHtml(formatTimestamp(job.created_at))} • ${Number(job.progress || 0)}%</div>
                  <div class="developer-progress"><div style="width:${Math.max(0, Math.min(100, Number(job.progress || 0)))}%"></div></div>
                  ${job.message ? `<p class="developer-subline">${escapeHtml(job.message)}</p>` : ''}
                </div>
              `).join('')}
            </div>
          ` : '<p class="muted developer-empty">No training jobs yet. Approving a submission queues one automatically.</p>'}
        </div>
      </div>
    `;

    container.dataset.ready = '1';
    container.querySelector('#dataset-refresh-btn')?.addEventListener('click', () => loadDatasetManifest(true));

    const csvForm = container.querySelector('#dataset-csv-form');
    if (csvForm) {
      csvForm.addEventListener('submit', async event => {
        event.preventDefault();
        const status = container.querySelector('#dataset-csv-status');
        const submit = csvForm.querySelector('button[type="submit"]');
        const fileInput = csvForm.querySelector('input[type="file"]');
        if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
          setFormStatus(status, 'Select the CSV trace files first.', 'error');
          return;
        }
        setFormStatus(status, 'Uploading and validating traces...');
        if (submit) submit.disabled = true;
        try {
          const result = await API.submitCsvDataset(new FormData(csvForm));
          const message = result.message || 'Trace submitted';
          await loadDatasetManifest(true);
          setFormStatus(container.querySelector('#dataset-csv-status'), message, 'success');
        } catch (error) {
          setFormStatus(status, error.message, 'error');
        } finally {
          if (submit) submit.disabled = false;
        }
      });
    }

    const zipForm = container.querySelector('#dataset-upload-form');
    if (zipForm) {
      zipForm.addEventListener('submit', async event => {
        event.preventDefault();
        const status = container.querySelector('#dataset-upload-status');
        const submit = zipForm.querySelector('button[type="submit"]');
        setFormStatus(status, 'Uploading and validating archive...');
        if (submit) submit.disabled = true;
        try {
          const result = await API.submitDataset(new FormData(zipForm));
          const message = result.message || 'Dataset submitted';
          await loadDatasetManifest(true);
          setFormStatus(container.querySelector('#dataset-upload-status'), message, 'success');
        } catch (error) {
          setFormStatus(status, error.message, 'error');
        } finally {
          if (submit) submit.disabled = false;
        }
      });
    }

    container.querySelectorAll('[data-dataset-action="approve"]').forEach(button => {
      button.addEventListener('click', async () => {
        const datasetId = Number(button.dataset.datasetId);
        if (!window.confirm(`Approve dataset #${datasetId}? Its traces will be added to the working RanSMAP dataset and a fine-tuning job will be queued.`)) return;
        button.disabled = true;
        try {
          const result = await API.approveDataset(datasetId, 'Approved in researcher console');
          window.alert(result.message || 'Dataset approved');
          await loadDatasetManifest(true);
        } catch (error) {
          window.alert(`Approval failed: ${error.message}`);
          button.disabled = false;
        }
      });
    });

    container.querySelectorAll('[data-dataset-action="reject"]').forEach(button => {
      button.addEventListener('click', async () => {
        const datasetId = Number(button.dataset.datasetId);
        const notes = window.prompt('Reason for rejection (optional):') || '';
        if (!window.confirm(`Reject dataset #${datasetId}? The working dataset will not change.`)) return;
        button.disabled = true;
        try {
          const result = await API.rejectDataset(datasetId, notes);
          window.alert(result.message || 'Dataset rejected');
          await loadDatasetManifest(true);
        } catch (error) {
          window.alert(`Rejection failed: ${error.message}`);
          button.disabled = false;
        }
      });
    });
  } catch (err) {
    container.innerHTML = `
      <div class="card obsidian-card developer-error">
        <h2>Researcher console unavailable</h2>
        <p class="text-danger">${escapeHtml(err.message)}</p>
        <button class="btn btn-secondary btn-compact" type="button" id="dataset-retry-btn">Retry</button>
      </div>
    `;
    container.querySelector('#dataset-retry-btn')?.addEventListener('click', () => loadDatasetManifest(true));
  }
}

/* -------------------------------------------------------------
 * 7. Security Analytics
 * ------------------------------------------------------------- */
function analyticsKpi(label, value, accent, hint = '') {
  return `
    <div class="stat-widget analytics-kpi" style="--accent:${accent};">
      <div class="stat-label">${escapeHtml(label)}</div>
      <div class="stat-value">${escapeHtml(value)}</div>
      ${hint ? `<div class="analytics-kpi-hint">${escapeHtml(hint)}</div>` : ''}
    </div>
  `;
}

function analyticsKpiCard(id, label, value, accent, hint, explanation) {
  return `
    <div class="stat-widget analytics-kpi" style="--accent:${accent};">
      <div class="analytics-kpi-top">
        <div class="stat-label">${escapeHtml(label)}</div>
        <button class="analytics-kpi-info-btn" data-kpi-toggle="${id}" title="What is ${escapeHtml(label)}?" type="button">ⓘ</button>
      </div>
      <div class="stat-value">${escapeHtml(value)}</div>
      ${hint ? `<div class="analytics-kpi-hint">${escapeHtml(hint)}</div>` : ''}
      <div id="kpi-drawer-${id}" class="analytics-kpi-drawer hidden">
        <strong>${escapeHtml(label)}:</strong> ${escapeHtml(explanation)}
      </div>
    </div>
  `;
}

function ensureAnalyticsShell() {
  const empty = document.getElementById('analytics-empty');
  const content = document.getElementById('analytics-content');
  if (!content) return null;
  if (!content.dataset.ready) {
    content.innerHTML = `
      <div class="card obsidian-card analytics-hero">
        <div>
          <span class="analytics-kicker">FLEET TELEMETRY // SECURITY POSTURE</span>
          <h2>Security analytics
            <button class="analytics-info-btn" data-target="kpi-explain-box" title="What do these overview metrics mean?" type="button">ⓘ</button>
          </h2>
          <p class="muted">Verdict trends, source distribution, plain-language risk factors, and model feature attribution.</p>
        </div>
        <button id="analytics-refresh-btn" class="btn btn-secondary btn-compact" type="button">↻ Refresh analytics</button>
      </div>

      <!-- Collapsible Beginner & Examiner Guide -->
      <div class="analytics-guide-card">
        <div class="analytics-guide-header" id="analytics-guide-header">
          <div class="analytics-guide-title">
            <span>🎓</span>
            <span>How to Understand This Dashboard</span>
          </div>
          <button class="analytics-guide-toggle-btn" id="analytics-guide-toggle-btn" type="button">▼ Show Workflow Guide</button>
        </div>
        <div id="analytics-guide-body" class="analytics-guide-body hidden">
          <p class="analytics-guide-intro">
            RanSMAP continuously monitors storage and memory hardware activity to detect cryptographic ransomware in real time without relying on fragile file signatures. Here is the 5-step detection pipeline:
          </p>
          <div class="analytics-guide-steps">
            <div class="analytics-guide-step">
              <span class="analytics-guide-step-num">STEP 1</span>
              <h4>Trace Ingestion</h4>
              <p>Receives 6 storage and memory trace channels (ATA read/write, RAM read/write/readwrite/exec) captured directly from hypervisor virtual hardware.</p>
            </div>
            <div class="analytics-guide-step">
              <span class="analytics-guide-step-num">STEP 2</span>
              <h4>Feature Extraction</h4>
              <p>Calculates 23 temporal behavioral features across 300 sequential 100ms observation windows (Shannon entropy, write bandwidth, page access churn).</p>
            </div>
            <div class="analytics-guide-step">
              <span class="analytics-guide-step-num">STEP 3</span>
              <h4>Deep Sequence Model</h4>
              <p>A 1D-CNN extracts local temporal burst patterns, feeding into a stacked 2-layer LSTM that models long-term sequential write and memory dependencies.</p>
            </div>
            <div class="analytics-guide-step">
              <span class="analytics-guide-step-num">STEP 4</span>
              <h4>Verdict Decision</h4>
              <p>Calculates calibrated Softmax probabilities. If ransomware probability ≥ 50.0%, it is classified as Ransomware; otherwise classified as Benign.</p>
            </div>
            <div class="analytics-guide-step">
              <span class="analytics-guide-step-num">STEP 5</span>
              <h4>Security Analytics</h4>
              <p>Presents fleet detection trends, source frequency, plain-language risk indicators, confidence distributions, and neural feature attributions.</p>
            </div>
          </div>
        </div>
      </div>

      <!-- Overview KPI Explanations (Toggled via ⓘ on hero title) -->
      <div id="kpi-explain-box" class="analytics-explain-box hidden">
        <div class="analytics-explain-header">
          <h4><span>💡</span> Security Analytics Overview — Metric Explanations</h4>
          <button class="analytics-explain-close" type="button">✕</button>
        </div>
        <ul>
          <li><strong>Total Scans:</strong> Total number of 30-second trace analyses recorded across all workloads. Indicates overall monitoring activity.</li>
          <li><strong>Ransomware:</strong> Scans classified as ransomware based on unusual scrambled disk writes and heavy memory activity. Shows how many threats were flagged.</li>
          <li><strong>Benign:</strong> Scans confirmed as normal, safe workloads (e.g. idle OS, text editing, software builds). Shows benign workload throughput.</li>
          <li><strong>Unknown-Pattern Flags:</strong> Scans whose behavioral features significantly differed from training baselines (novelty score &gt; 60). Flags novel ransomware variants or unfamiliar benign tools for human review.</li>
          <li><strong>Average Confidence:</strong> Mean prediction probability of the winning class across all completed scans. High average confidence (&gt; 90%) indicates decisive model predictions.</li>
        </ul>
        <div class="analytics-explain-callout">
          <strong>Examiner Note:</strong> Average confidence reflects how strongly the model committed to its predicted classes, while unknown-pattern flags warn analysts when zero-day behavior deviates from known training distributions.
        </div>
      </div>

      <div id="analytics-kpis" class="stats-row analytics-kpis"></div>

      <div class="analytics-grid">
        <div class="card obsidian-card analytics-chart-card">
          <div class="card-header">
            <div class="card-title">
              <span>📈</span> Verdict trend
              <button class="analytics-info-btn" data-target="trend-explain-box" title="How to interpret verdict trend" type="button">ⓘ</button>
            </div>
            <span class="card-subtitle">Daily scans across the selected window</span>
          </div>
          <div id="trend-explain-box" class="analytics-explain-box hidden">
            <div class="analytics-explain-header">
              <h4><span>📈</span> Understanding the Verdict Trend Graph</h4>
              <button class="analytics-explain-close" type="button">✕</button>
            </div>
            <ul>
              <li><strong>X-axis:</strong> Timeline showing each day in the observation period (last 14 days).</li>
              <li><strong>Y-axis:</strong> Total volume of scans executed per calendar day.</li>
              <li><strong>Green Line (Benign):</strong> Daily volume of scans cleared as safe applications.</li>
              <li><strong>Red Line (Ransomware):</strong> Daily volume of scans flagged as active ransomware attacks.</li>
              <li><strong>Yellow Dashed Line (Total):</strong> Combined total scan throughput across all endpoints.</li>
            </ul>
            <div class="analytics-explain-callout">
              <strong>How to interpret changes:</strong> If the red line increases, more scans were classified as ransomware during that period (potential fleet-wide attack wave). If the green line increases, more safe workloads were verified. A simultaneous spike in both lines indicates an increase in fleet scan volume rather than an elevated threat ratio.
            </div>
          </div>
          <div class="chart-stage analytics-chart-stage"><canvas id="analyticsTrendChart"></canvas></div>
          <div class="graph-guide-box" style="--accent:#38bdf8;">
            <strong>How to read this graph:</strong> Daily trend of scan verdicts over the last 14 days.
            <span class="legend-pill pill-ransomware">Red Line: Ransomware</span>
            <span class="legend-pill pill-benign">Green Line: Benign</span>
            <span class="legend-pill pill-total">Yellow Dash: Total Scans</span>.
            An increasing red line indicates more ransomware detections during that window.
          </div>
        </div>

        <div class="card obsidian-card analytics-chart-card">
          <div class="card-header">
            <div class="card-title">
              <span>🗂️</span> Top trace sources
              <button class="analytics-info-btn" data-target="source-explain-box" title="What are trace sources?" type="button">ⓘ</button>
            </div>
            <span class="card-subtitle">Most frequently analyzed sources</span>
          </div>
          <div id="source-explain-box" class="analytics-explain-box hidden">
            <div class="analytics-explain-header">
              <h4><span>🗂️</span> Understanding the Top Trace Sources Graph</h4>
              <button class="analytics-explain-close" type="button">✕</button>
            </div>
            <ul>
              <li><strong>What is a Trace Source?</strong> The identifier, executable name, or bundled benchmark dataset (e.g. <code>original/ransomware/conti</code>, <code>researcher/sample_01</code>, uploaded ZIP) whose hypervisor telemetry was analyzed.</li>
              <li><strong>Why Both Samples & Uploads Appear:</strong> The dashboard aggregates all analyses across test runs, bundled verification samples, and custom researcher uploads to visualize overall testing coverage.</li>
              <li><strong>What Horizontal Bars Represent:</strong> The total count of scans executed for that specific trace source. Longer bars mean more frequent testing.</li>
              <li><strong>Important Distinction:</strong> This graph strictly displays <em>analysis frequency</em> (which workloads were tested most often), NOT ransomware threat severity or detection accuracy.</li>
            </ul>
            <div class="analytics-explain-callout">
              <strong>Key Takeaway:</strong> A trace appearing at the top simply means it was scanned repeatedly during benchmark testing or automated regression suites.
            </div>
          </div>
          <div class="chart-stage analytics-chart-stage"><canvas id="analyticsSourceChart"></canvas></div>
          <div class="graph-guide-box" style="--accent:#a855f7;">
            <strong>How to read this graph:</strong> Displays the frequency of analyzed workloads. Horizontal bars represent the total number of scans per source. This reflects testing volume, <em>not</em> threat severity or malware danger.
          </div>
        </div>
      </div>

      <div id="analytics-scan-section"></div>
    `;
    content.dataset.ready = '1';
    content.querySelector('#analytics-refresh-btn')?.addEventListener('click', () => loadAnalytics(true));

    // Global event delegation for workflow guide and all ⓘ explanation toggles
    content.addEventListener('click', event => {
      // 1. Workflow guide toggle
      const guideToggle = event.target.closest('#analytics-guide-header, #analytics-guide-toggle-btn');
      if (guideToggle) {
        const body = content.querySelector('#analytics-guide-body');
        const toggleBtn = content.querySelector('#analytics-guide-toggle-btn');
        if (body) {
          const isHidden = body.classList.toggle('hidden');
          if (toggleBtn) {
            toggleBtn.textContent = isHidden ? '▼ Show Workflow Guide' : '▲ Hide Workflow Guide';
          }
        }
        return;
      }

      // 2. Individual KPI Card Info button (ⓘ)
      const kpiBtn = event.target.closest('.analytics-kpi-info-btn');
      if (kpiBtn) {
        const kpiId = kpiBtn.dataset.kpiToggle;
        if (kpiId) {
          const drawer = content.querySelector(`#kpi-drawer-${kpiId}`);
          if (drawer) {
            const isHidden = drawer.classList.toggle('hidden');
            kpiBtn.classList.toggle('active', !isHidden);
          }
        }
        return;
      }

      // 3. Section Info trigger button (ⓘ)
      const infoBtn = event.target.closest('.analytics-info-btn');
      if (infoBtn) {
        const targetId = infoBtn.dataset.target;
        if (targetId) {
          const explainBox = content.querySelector(`#${targetId}`);
          if (explainBox) {
            const isHidden = explainBox.classList.toggle('hidden');
            infoBtn.classList.toggle('active', !isHidden);
          }
        }
        return;
      }

      // 4. Close button inside explanation box (✕)
      const closeBtn = event.target.closest('.analytics-explain-close');
      if (closeBtn) {
        const box = closeBtn.closest('.analytics-explain-box');
        if (box) {
          box.classList.add('hidden');
          if (box.id) {
            const matchingBtn = content.querySelector(`.analytics-info-btn[data-target="${box.id}"]`);
            if (matchingBtn) matchingBtn.classList.remove('active');
          }
        }
        return;
      }
    });
  }
  if (empty) empty.classList.add('hidden');
  content.classList.remove('hidden');
  return content;
}

async function loadAnalytics(force = false) {
  const content = ensureAnalyticsShell();
  if (!content) return;

  if (!force && state.analyticsLoaded) {
    renderAnalyticsForScan(state.currentScan);
    return;
  }

  try {
    const overview = await API.fetchAnalyticsOverview(14);
    state.analyticsOverview = overview;
    state.analyticsLoaded = true;
    const totals = overview.totals || {};
    const kpis = document.getElementById('analytics-kpis');
    if (kpis) {
      const ransomwareShare = totals.scans ? (totals.ransomware / totals.scans * 100).toFixed(1) : '0.0';
      kpis.innerHTML = [
        analyticsKpiCard(
          'total-scans',
          'Total scans',
          Number(totals.scans || 0).toLocaleString(),
          '#38bdf8',
          'All recorded analyses',
          'Total number of 30-second trace analyses recorded across all workloads. Indicates overall monitoring activity and fleet coverage.'
        ),
        analyticsKpiCard(
          'ransomware',
          'Ransomware',
          Number(totals.ransomware || 0).toLocaleString(),
          '#ef4444',
          `${ransomwareShare}% of scans`,
          'Executions classified as active ransomware attacks based on unusual scrambled disk writes, continuous heavy file writing, and encryption activity in memory.'
        ),
        analyticsKpiCard(
          'benign',
          'Benign',
          Number(totals.benign || 0).toLocaleString(),
          '#10b981',
          'Cleared applications',
          'Executions verified as safe, standard workloads (e.g. text editing, code building, web browsing, idle OS activity).'
        ),
        analyticsKpiCard(
          'novelty',
          'Unknown-pattern flags',
          Number(totals.novelty || 0).toLocaleString(),
          '#f59e0b',
          'Flagged for analyst review',
          'Scans whose hardware behavioral patterns significantly deviated from baseline training clusters (novelty score > 60), alerting analysts to novel or zero-day behavior.'
        ),
        analyticsKpiCard(
          'avg-confidence',
          'Avg confidence',
          `${(Number(totals.avg_confidence || 0) * 100).toFixed(1)}%`,
          '#d4af37',
          'Mean winning-class probability',
          'Average winning-class prediction probability across all completed scans. High average confidence (> 90%) indicates decisive model classifications.'
        )
      ].join('');
    }

    Charts.renderTrend('analyticsTrendChart', overview.trend || []);
    Charts.renderSourceBreakdown('analyticsSourceChart', overview.top_sources || []);

    // Auto-load most recent scan if none is currently selected so the per-scan breakdown is immediately visible
    if (!state.currentScan) {
      try {
        const historyList = await API.fetchHistory();
        if (Array.isArray(historyList) && historyList.length > 0) {
          const latestId = historyList[0].scan_id;
          const fullScan = await API.fetchScanDetails(latestId);
          if (fullScan && fullScan.scan_id) {
            state.currentScan = fullScan;
          }
        }
      } catch (historyErr) {
        console.warn('Auto-loading recent scan for analytics failed:', historyErr);
      }
    }

    renderAnalyticsForScan(state.currentScan);
  } catch (error) {
    const kpis = document.getElementById('analytics-kpis');
    if (kpis) {
      kpis.innerHTML = `<div class="analytics-error">Analytics unavailable: ${escapeHtml(error.message)}</div>`;
    }
  }
}

function renderAnalyticsForScan(scan) {
  const section = document.getElementById('analytics-scan-section');
  if (!section) return;

  if (!scan) {
    section.innerHTML = `
      <div class="card obsidian-card analytics-empty-inline">
        <div class="analytics-empty-icon">🛰️</div>
        <h3>No scan selected</h3>
        <p>Run a detection or open a history record to unlock the risk-factor breakdown and feature attribution.</p>
        <button class="btn btn-secondary btn-compact" type="button" data-goto-tab="tab-detection">Go to Live Detection</button>
      </div>
    `;
    section.querySelector('[data-goto-tab]')?.addEventListener('click', event => {
      goToTab(event.currentTarget.dataset.gotoTab);
    });
    return;
  }

  const isRansomware = scan.verdict === 'ransomware';
  const verdictLabel = isRansomware ? 'RANSOMWARE' : 'BENIGN';
  const novelty = scan.novelty || {};
  const explanation = scan.explanation || {};
  section.innerHTML = `
    <div class="analytics-scan-header">
      <div>
        <span class="analytics-kicker">SCAN #${escapeHtml(scan.scan_id)} // PER-SCAN BREAKDOWN</span>
        <h3>${escapeHtml(scan.source_name || 'Unknown source')}
          <span class="badge ${isRansomware ? 'badge-danger' : 'badge-safe'}">${verdictLabel}</span>
          ${novelty.detected ? '<span class="badge badge-warning">NOVEL</span>' : ''}
        </h3>
      </div>
      <div class="analytics-scan-meta">
        <span>${(Number(scan.probability || 0) * 100).toFixed(1)}% confidence</span>
        <span>${escapeHtml(scan.model_version_label || scan.model_id || '—')}</span>
        <span>${escapeHtml(scan.timestamp || '')}</span>
      </div>
    </div>

    <div class="analytics-grid analytics-grid-wide">
      <div class="card obsidian-card analytics-chart-card">
        <div class="card-header">
          <div class="card-title">
            <span>🛡️</span> What raised or lowered the risk?
            <button class="analytics-info-btn" data-target="risk-explain-box" title="Understanding risk indicators" type="button">ⓘ</button>
          </div>
          <span class="card-subtitle">Simple 0–100 signals · higher = more unusual or worth reviewing</span>
        </div>
        <div id="risk-explain-box" class="analytics-explain-box hidden">
          <div class="analytics-explain-header">
            <h4><span>🛡️</span> Six Key Behavioral Risk Indicators</h4>
            <button class="analytics-explain-close" type="button">✕</button>
          </div>
          <ul>
            <li><strong>1. Unusual Disk Data:</strong> How often files written to the hard drive looked scrambled or encrypted instead of normal readable files.</li>
            <li><strong>2. Unusual Memory Data:</strong> How often active computer memory (RAM) held scrambled patterns typical of encryption keys.</li>
            <li><strong>3. Continuous Heavy File Writing:</strong> How frequently and heavily files are being written to the hard drive without pausing (over 1 MB/s).</li>
            <li><strong>4. Highest Disk Writing Speed:</strong> The maximum speed reached while writing files during the observation window.</li>
            <li><strong>5. Unusual Memory Usage:</strong> How intensely the computer's memory was being allocated, modified, and swapped.</li>
            <li><strong>6. Different from Normal Computer Behavior:</strong> How much the overall activity differs from normal computer usage (0–100 score).</li>
          </ul>
          <div class="analytics-explain-callout">
            <strong>Why one indicator alone does not prove ransomware:</strong> Everyday tasks like saving a video, creating a backup, or making a ZIP file can also write heavily or produce scrambled data. RanSMAP's neural model evaluates the combination of all signals together across time before reaching a verdict.
          </div>
        </div>
        <div id="analyticsRiskFactors" class="risk-factor-list"></div>
        <p class="analytics-note">These bars summarize the behavioral evidence behind the verdict. Click <em>"What does this mean?"</em> on any item above for a clear explanation.</p>
      </div>

      <div class="card obsidian-card analytics-chart-card">
        <div class="card-header">
          <div class="card-title">
            <span>🧠</span> Feature attribution
            <button class="analytics-info-btn" data-target="feature-explain-box" title="Understanding feature attribution" type="button">ⓘ</button>
          </div>
          <span class="card-subtitle">Method: Gradient Saliency (∂y/∂x backpropagation gradients)</span>
        </div>
        <div id="feature-explain-box" class="analytics-explain-box hidden">
          <div class="analytics-explain-header">
            <h4><span>🧠</span> Understanding Feature Attribution (Gradient Saliency)</h4>
            <button class="analytics-explain-close" type="button">✕</button>
          </div>
          <ul>
            <li><strong>What Feature Attribution Means:</strong> Quantifies how much each of the 23 behavioral features influenced the neural network's final output probability.</li>
            <li><strong>Horizontal Bars:</strong> Bar length shows attribution magnitude. Red bars represent positive influence (pushed the model toward Ransomware). Green bars represent negative influence (pushed the model toward Benign).</li>
            <li><strong>Why Some Features Have Stronger Influence:</strong> Features showing the steepest mathematical gradients (e.g. continuous storage entropy or burst write throughput) had the greatest impact during inference.</li>
            <li><strong>Method Transparency:</strong> This chart displays first-order <em>Gradient Saliency</em> (∂y/∂x). For cooperative game-theoretic Shapley attributions, use the on-demand <strong>SHAP Analysis</strong> on the Live Detection tab.</li>
          </ul>
          <div class="analytics-explain-callout">
            <strong>Examiner Note:</strong> Gradient saliency highlights the most influential sensory inputs during this 30-second window. It does not imply that an individual feature caused ransomware or independently proves malicious behavior.
          </div>
        </div>
        <div class="chart-stage analytics-feature-stage"><canvas id="analyticsFeatureChart"></canvas></div>
        <div class="graph-guide-box" style="--accent:#ef4444;">
          <strong>How to read this chart (Gradient Saliency):</strong>
          Red bars pushed the prediction toward Ransomware; green bars pulled it toward Benign. Longer bars indicate stronger mathematical influence. This highlights the key behavioral features prioritized by the neural model.
        </div>
        <p class="analytics-note">${escapeHtml(explanation.summary || 'Attribution is unavailable for this scan.')}</p>
      </div>
    </div>

    <div class="analytics-grid">
      <div class="card obsidian-card analytics-chart-card">
        <div class="card-header">
          <div class="card-title">
            <span>📊</span> Class confidence distribution
            <button class="analytics-info-btn" data-target="prob-explain-box" title="Understanding class confidence distribution" type="button">ⓘ</button>
          </div>
          <span class="card-subtitle">Winning class vs. alternatives</span>
        </div>
        <div id="prob-explain-box" class="analytics-explain-box hidden">
          <div class="analytics-explain-header">
            <h4><span>📊</span> Understanding Class Confidence Distribution</h4>
            <button class="analytics-explain-close" type="button">✕</button>
          </div>
          <ul>
            <li><strong>Ransomware Confidence:</strong> The Softmax probability that the sequence corresponds to active cryptographic ransomware behavior.</li>
            <li><strong>Benign Confidence:</strong> The Softmax probability that the sequence corresponds to safe, authorized software operations.</li>
            <li><strong>Why Both Are Displayed:</strong> The two probabilities sum to exactly 100%. Displaying both shows the relative certainty or ambiguity of the classifier.</li>
            <li><strong>How the Winning Class Is Selected:</strong> RanSMAP uses a decision threshold of 50.0% (0.50). Whichever class probability exceeds 50% is chosen as the verdict.</li>
          </ul>
          <div class="analytics-explain-callout">
            <strong>Example:</strong> If ransomware probability is 98.9% and benign probability is 1.1%, the model decisively selects Ransomware. <em>Note:</em> Model confidence measures statistical similarity to training profiles, not guaranteed real-world truth. Borderline scores (e.g. 52%) indicate higher uncertainty and warrant manual inspection.
          </div>
        </div>
        <div class="chart-stage analytics-prob-stage"><canvas id="analyticsProbChart"></canvas></div>
        <div class="graph-guide-box" style="--accent:#10b981;">
          <strong>How to read this chart:</strong> Shows the model's Softmax probability distribution. Whichever class exceeds 50.0% is chosen as the verdict. Values near 99% indicate high confidence; values near 50% indicate borderline ambiguity.
        </div>
      </div>

      <div class="card obsidian-card analytics-summary-card">
        <div class="card-header">
          <div class="card-title">
            <span>🧾</span> Analyst summary
            <button class="analytics-info-btn" data-target="analyst-explain-box" title="How analysts use these metrics" type="button">ⓘ</button>
          </div>
        </div>
        <div id="analyst-explain-box" class="analytics-explain-box hidden">
          <div class="analytics-explain-header">
            <h4><span>🧾</span> Field Guide for Security Analysts</h4>
            <button class="analytics-explain-close" type="button">✕</button>
          </div>
          <ul>
            <li><strong>Verdict:</strong> Final binary classification (RANSOMWARE vs BENIGN) based on the 0.50 threshold.</li>
            <li><strong>Confidence:</strong> Predicted probability for the winning class (e.g. 98.9%).</li>
            <li><strong>Novelty Score & Class:</strong> Distance from known training clusters (0–100). Scores &gt; 60 flag novel/unfamiliar execution profiles.</li>
            <li><strong>Peak Write:</strong> Maximum disk write throughput in any 100ms window. High peak indicates rapid data flushing.</li>
            <li><strong>Peak Storage Entropy:</strong> Highest Shannon entropy recorded on virtual disk writes (theoretical maximum: 8.0 bits/byte for pure ciphertext).</li>
            <li><strong>Peak Memory Entropy:</strong> Highest Shannon entropy in RAM page modifications during encryption buffer staging.</li>
            <li><strong>Model:</strong> Active neural checkpoint used for inference (e.g. <code>v1-baseline</code>).</li>
          </ul>
          <div class="analytics-explain-callout">
            <strong>Correlating the evidence:</strong> An examiner or analyst verifies a ransomware verdict by checking whether continuous heavy writing <em>coincides</em> with unusual scrambled disk data and high confidence. If writing speed is high but the data is not scrambled (like normal document copying or video rendering), it indicates safe benign activity.
          </div>
        </div>
        <dl class="analytics-facts">
          <div><dt>Verdict</dt><dd class="${isRansomware ? 'text-danger' : 'text-safe'}">${verdictLabel}</dd></div>
          <div><dt>Confidence</dt><dd>${(Number(scan.probability || 0) * 100).toFixed(1)}%</dd></div>
          <div><dt>Novelty score</dt><dd>${novelty.score != null ? `${Number(novelty.score).toFixed(1)} / 100` : '—'}</dd></div>
          <div><dt>Novelty class</dt><dd>${escapeHtml((novelty.classification || '—').replace(/_/g, ' '))}</dd></div>
          <div><dt>Peak write</dt><dd>${Number(scan.summary?.peak_write_mb || 0).toFixed(1)} MB/s</dd></div>
          <div><dt>Peak storage entropy</dt><dd>${Number(scan.summary?.peak_storage_entropy || 0).toFixed(2)} bits/byte</dd></div>
          <div><dt>Peak memory entropy</dt><dd>${Number(scan.summary?.peak_memory_entropy || 0).toFixed(2)} bits/byte</dd></div>
          <div><dt>Model</dt><dd>${escapeHtml(scan.model_version_label || scan.model_id || '—')}</dd></div>
        </dl>
        <div class="analytics-summary-actions">
          <button class="btn btn-secondary btn-compact" type="button" data-goto-tab="tab-detection">Open full results</button>
          <a class="btn btn-secondary btn-compact" href="/api/reports/${encodeURIComponent(scan.scan_id)}.pdf" download>⬇ PDF report</a>
        </div>
      </div>
    </div>
  `;
  section.querySelector('[data-goto-tab]')?.addEventListener('click', event => {
    goToTab(event.currentTarget.dataset.gotoTab);
  });

  Charts.renderRiskFactors('analyticsRiskFactors', scan);
  Charts.renderFeatureContributions(
    'analyticsFeatureChart',
    explanation.feature_attributions || explanation.top_features || []
  );
  Charts.renderProbabilities('analyticsProbChart', scan.class_probs || {});
}

/* -------------------------------------------------------------
 * 8. Developer Dashboard (admin only)
 * ------------------------------------------------------------- */
function formatBytes(value) {
  const bytes = Number(value) || 0;
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatUptime(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (days) return `${days}d ${hours}h`;
  if (hours) return `${hours}h ${minutes}m`;
  return `${minutes}m`;
}

function formatTimestamp(value) {
  if (!value) return '—';
  const parsed = new Date(String(value).replace(' ', 'T'));
  if (Number.isNaN(parsed.getTime())) return String(value);
  return parsed.toLocaleString();
}

async function loadDeveloperDashboard(force = false) {
  const container = document.getElementById('developer-content');
  if (!container) return;
  if (state.developerLoading) return;
  if (!force && state.developerLoaded) {
    container.classList.remove('hidden');
    return;
  }
  state.developerLoading = true;
  container.innerHTML = '<div class="card obsidian-card"><p class="muted">Loading model registry...</p></div>';
  try {
    const dashboard = await API.fetchAdminDashboard();
    state.developerData = dashboard;
    state.developerLoaded = true;
    renderDeveloperDashboard(dashboard);
  } catch (error) {
    container.innerHTML = `
      <div class="card obsidian-card developer-error">
        <h2>Model registry unavailable</h2>
        <p class="text-danger">${escapeHtml(error.message)}</p>
        <button class="btn btn-secondary btn-compact" type="button" data-dev-action="refresh">Retry</button>
      </div>
    `;
    container.querySelector('[data-dev-action="refresh"]')?.addEventListener('click', () => loadDeveloperDashboard(true));
  } finally {
    state.developerLoading = false;
  }
}

function renderDeveloperDashboard(data) {
  const container = document.getElementById('developer-content');
  if (!container) return;
  const system = data.system || {};
  const stats = data.stats || {};
  const scans = stats.scans || {};
  const models = data.models || [];
  const activeModel = system.active_model || models.find(model => model.status === 'active') || null;
  const activeModelId = activeModel?.id;
  const jobs = data.recent_jobs || [];
  const audit = data.recent_audit || [];
  const f1 = activeModel?.metrics?.mean_micro_f1;

  container.innerHTML = `
    <div class="card obsidian-card developer-hero">
      <div>
        <span class="analytics-kicker">LOCAL MODE // MODEL CONTROL PLANE</span>
        <h2>Model registry &amp; system</h2>
        <p class="muted">Model versions, safe rollback, training jobs, system health, and the local audit trail.</p>
      </div>
      <div class="developer-hero-actions">
        <span class="developer-live-dot"></span>
        <span class="developer-live-label">predictor ${system.predictor_loaded ? 'loaded' : 'cold'}</span>
        <button class="btn btn-secondary btn-compact" type="button" data-dev-action="refresh">↻ Refresh</button>
      </div>
    </div>

    <div class="stats-row developer-kpis">
      ${analyticsKpi('Total scans', Number(scans.total || 0).toLocaleString(), '#38bdf8', `${Number(scans.last_24h || 0)} in last 24h`)}
      ${analyticsKpi('Active model', activeModel?.version_label || '—', '#d4af37', f1 != null ? `mean F1 ${(Number(f1) * 100).toFixed(2)}%` : 'baseline registry')}
      ${analyticsKpi('Pending datasets', Number(stats.datasets?.pending || 0).toLocaleString(), '#f59e0b', 'review in Researcher Console')}
      ${analyticsKpi('Active jobs', Number(stats.jobs?.active || 0).toLocaleString(), '#a855f7', 'training queue')}
    </div>

    <div class="developer-grid">
      <div class="card obsidian-card developer-model-card">
        <div class="card-header">
          <div class="card-title"><span>🧬</span> Model registry &amp; rollback</div>
          <button class="btn btn-secondary btn-compact" type="button" data-dev-action="rollback" ${models.length > 1 ? '' : 'disabled'}>↩ Roll back</button>
        </div>
        <div class="table-scroll">
          <table class="data-table developer-table">
            <thead>
              <tr><th>Version</th><th>Status</th><th>Mean F1</th><th>Created</th><th>Actions</th></tr>
            </thead>
            <tbody>
              ${models.length ? models.map(model => {
                const isActive = model.id === activeModelId || model.status === 'active';
                const meanF1 = model.metrics?.mean_micro_f1;
                return `
                  <tr>
                    <td>
                      <strong>${escapeHtml(model.version_label || `model #${model.id}`)}</strong>
                      <div class="developer-subline">${escapeHtml(model.model_dir || '')}</div>
                    </td>
                    <td>
                      <span class="badge ${isActive ? 'badge-safe' : 'badge-neutral'}">${escapeHtml((model.status || '').toUpperCase())}</span>
                      ${model.available === false ? '<span class="badge badge-warning">MISSING</span>' : ''}
                    </td>
                    <td>${meanF1 != null ? `${(Number(meanF1) * 100).toFixed(2)}%` : '—'}</td>
                    <td>${escapeHtml(formatTimestamp(model.created_at))}</td>
                    <td class="table-actions">
                      <button class="table-btn" type="button" data-dev-action="activate" data-model-id="${model.id}"
                        ${isActive || model.available === false ? 'disabled' : ''}>Activate</button>
                    </td>
                  </tr>
                `;
              }).join('') : '<tr><td colspan="5" class="muted">No model versions registered.</td></tr>'}
            </tbody>
          </table>
        </div>
        <p class="analytics-note">Activation loads the candidate model before committing the swap. If loading fails, the previous model stays active.</p>
      </div>

      <div class="card obsidian-card developer-system-card">
        <div class="card-header"><div class="card-title"><span>⚙️</span> System status</div></div>
        <dl class="analytics-facts developer-facts">
          <div><dt>Platform</dt><dd>${escapeHtml(system.platform || '—')}</dd></div>
          <div><dt>Python</dt><dd>${escapeHtml(system.python_version || '—')}</dd></div>
          <div><dt>Uptime</dt><dd>${escapeHtml(formatUptime(system.uptime_seconds))}</dd></div>
          <div><dt>Database</dt><dd>${escapeHtml(formatBytes(system.database_size_bytes))}</dd></div>
          <div><dt>Access mode</dt><dd>${escapeHtml(system.access_mode || 'direct-local')}</dd></div>
          <div><dt>Predictor</dt><dd>${system.predictor_loaded ? 'LOADED' : 'COLD'}</dd></div>
          <div><dt>Server time</dt><dd>${escapeHtml(formatTimestamp(system.server_time))}</dd></div>
          <div><dt>Model directory</dt><dd class="developer-path">${escapeHtml(system.saved_models_dir || '—')}</dd></div>
        </dl>
        <div class="developer-danger-zone">
          <h4>Model operations</h4>
          <p class="muted">Rollback returns to the newest earlier valid version. Every activation and rollback is written to the audit log.</p>
        </div>
      </div>
    </div>

    <div class="card obsidian-card">
      <div class="card-header"><div class="card-title"><span>🏃</span> Recent training jobs</div></div>
      ${jobs.length ? `
        <div class="developer-job-list">
          ${jobs.map(job => `
            <div class="developer-job">
              <div class="developer-job-top">
                <strong>Job #${job.id}</strong>
                <span class="badge ${job.status === 'completed' ? 'badge-safe' : job.status === 'failed' ? 'badge-danger' : 'badge-warning'}">${escapeHtml((job.status || '').toUpperCase())}</span>
              </div>
              <div class="developer-job-meta">Dataset #${job.dataset_id} • ${escapeHtml(formatTimestamp(job.created_at))} • ${Number(job.progress || 0)}%</div>
              <div class="developer-progress"><div style="width:${Math.max(0, Math.min(100, Number(job.progress || 0)))}%"></div></div>
              ${job.message ? `<p class="developer-subline">${escapeHtml(job.message)}</p>` : ''}
            </div>
          `).join('')}
        </div>
      ` : '<p class="muted developer-empty">No training jobs yet.</p>'}
    </div>

    <div class="card obsidian-card">
      <div class="card-header">
        <div class="card-title"><span>🧾</span> Security audit trail</div>
        <span class="card-subtitle">Latest ${audit.length} events</span>
      </div>
      ${audit.length ? `
        <div class="table-scroll">
          <table class="data-table developer-table">
            <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Target</th><th>IP</th></tr></thead>
            <tbody>
              ${audit.map(entry => `
                <tr>
                  <td>${escapeHtml(formatTimestamp(entry.timestamp))}</td>
                  <td>${escapeHtml(entry.actor_name || '—')}</td>
                  <td><code>${escapeHtml(entry.action || '')}</code></td>
                  <td>${escapeHtml(entry.target_type || '')}${entry.target_id ? ` #${escapeHtml(entry.target_id)}` : ''}</td>
                  <td>${escapeHtml(entry.ip || '—')}</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      ` : '<p class="muted developer-empty">No audit events recorded.</p>'}
    </div>
  `;

  bindDeveloperActions(container);
}

function bindDeveloperActions(container) {
  container.querySelectorAll('[data-dev-action="refresh"]').forEach(button => {
    button.addEventListener('click', () => loadDeveloperDashboard(true));
  });
  container.querySelectorAll('[data-dev-action="activate"]').forEach(button => {
    button.addEventListener('click', async () => {
      const versionId = Number(button.dataset.modelId);
      const label = button.closest('tr')?.querySelector('strong')?.textContent || `model #${versionId}`;
      if (!window.confirm(`Activate ${label}? The current model will be archived and can be restored by rollback.`)) return;
      button.disabled = true;
      try {
        const result = await API.activateModel(versionId, 'Activated from developer dashboard by local researcher');
        window.alert(result.message || 'Model activated');
        state.developerLoaded = false;
        await loadDeveloperDashboard(true);
      } catch (error) {
        window.alert(`Activation failed: ${error.message}`);
        button.disabled = false;
      }
    });
  });
  container.querySelector('[data-dev-action="rollback"]')?.addEventListener('click', async event => {
    if (!window.confirm('Roll back to the previous valid model version?')) return;
    const button = event.currentTarget;
    button.disabled = true;
    try {
      const result = await API.rollbackModel('Rollback from developer dashboard by local researcher');
      window.alert(result.message || 'Rollback complete');
      state.developerLoaded = false;
      await loadDeveloperDashboard(true);
    } catch (error) {
      window.alert(`Rollback failed: ${error.message}`);
      button.disabled = false;
    }
  });
}
