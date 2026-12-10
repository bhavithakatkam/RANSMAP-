/**
 * RanSMAP Chart Rendering Module (vendored Chart.js 4.4.1)
 *
 * Visual language: obsidian glass cards, gilded accents, chromatic risk states.
 * All renderers are defensive: missing canvases or empty data simply no-op so a
 * partial scan payload never breaks the rest of the dashboard.
 */
const Charts = (() => {
  const instances = {};

  const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[char]));

  const PALETTE = {
    gold: '#d4af37',
    goldSoft: 'rgba(212, 175, 55, 0.18)',
    cyan: '#38bdf8',
    amber: '#f59e0b',
    violet: '#a855f7',
    emerald: '#10b981',
    red: '#ef4444',
    rose: '#f87171',
    text: '#e2e8f0',
    muted: '#94a3b8',
    grid: 'rgba(148, 163, 184, 0.12)'
  };

  const BENIGN_CLASSES = new Set(['benign', 'AESCrypt', 'Firefox', 'Idle', 'Office', 'SDelete', 'Zip']);

  function destroy(key) {
    if (instances[key]) {
      instances[key].destroy();
      delete instances[key];
    }
  }

  function niceCanvas(canvasId) {
    return document.getElementById(canvasId) || null;
  }

  function verticalGradient(ctx, chartArea, topColor, bottomColor) {
    if (!chartArea) return 'rgba(56, 189, 248, 0.08)';
    const gradient = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
    gradient.addColorStop(0, topColor);
    gradient.addColorStop(1, bottomColor);
    return gradient;
  }

  /**
   * Crosshair overlay for time-series charts. Draws a hairline at the active
   * index plus a soft glow, and mirrors the active timestamp into the parent
   * [data-chart-readout] element when present.
   */
  const crosshairPlugin = {
    id: 'ransmapCrosshair',
    afterDatasetsDraw(chart) {
      const active = chart.tooltip?.getActiveElements?.() || [];
      if (!active.length) return;
      const { ctx, chartArea } = chart;
      const x = active[0].element.x;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x, chartArea.top);
      ctx.lineTo(x, chartArea.bottom);
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(212, 175, 55, 0.85)';
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x, chartArea.top);
      ctx.lineTo(x, chartArea.bottom);
      ctx.lineWidth = 5;
      ctx.strokeStyle = 'rgba(212, 175, 55, 0.12)';
      ctx.stroke();

      const readout = chart.canvas.parentElement?.querySelector('[data-chart-readout]');
      if (readout) {
        const label = chart.data.labels?.[active[0].index] ?? '';
        const parts = active.map(item => {
          const dataset = chart.data.datasets[item.datasetIndex] || {};
          return `${dataset.label || 'Series'}: ${Number(item.parsed.y).toFixed(2)}`;
        });
        readout.textContent = `${label} • ${parts.join('  |  ')}`;
        readout.classList.add('active');
      }
      ctx.restore();
    }
  };

  function baseLegend(display = true) {
    return {
      display,
      position: 'top',
      align: 'end',
      labels: {
        color: PALETTE.text,
        usePointStyle: true,
        pointStyle: 'circle',
        boxWidth: 7,
        boxHeight: 7,
        padding: 14,
        font: { size: 10, weight: '600' }
      }
    };
  }

  function baseTooltip() {
    return {
      backgroundColor: 'rgba(7, 10, 18, 0.94)',
      borderColor: 'rgba(212, 175, 55, 0.45)',
      borderWidth: 1,
      titleColor: '#f8fafc',
      bodyColor: '#cbd5e1',
      padding: 10,
      cornerRadius: 8,
      displayColors: true,
      boxWidth: 7,
      boxHeight: 7,
      usePointStyle: true
    };
  }

  return {
    PALETTE,

    /**
     * Simple disk write-speed chart. One series, one axis, no dual-scale reading.
     */
    renderTimeline(canvasId, timeline) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !timeline || !Array.isArray(timeline.t)) return;
      destroy('timeline');

      const labels = timeline.t.map(value => `${value}s`);
      const size = canvas.parentElement?.clientHeight || 280;

      instances.timeline = new Chart(canvas, {
        type: 'line',
        data: {
          labels,
          datasets: [
            {
              label: 'Disk write speed (MB/s)',
              data: timeline.throughput_w_mb,
              borderColor: PALETTE.cyan,
              borderWidth: 2.4,
              tension: 0.25,
              pointRadius: 0,
              pointHoverRadius: 4,
              pointHoverBackgroundColor: PALETTE.cyan,
              pointHoverBorderColor: '#fff',
              fill: 'origin',
              backgroundColor: context => verticalGradient(
                context.chart.ctx,
                context.chart.chartArea,
                'rgba(56, 189, 248, 0.28)',
                'rgba(56, 189, 248, 0.01)'
              )
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 450 },
          interaction: { mode: 'index', intersect: false },
          layout: { padding: { top: 4, right: 6 } },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...baseTooltip(),
              callbacks: {
                title: items => `t = ${items[0]?.label || '0s'}`,
                label: item => `Written: ${Number(item.parsed.y).toFixed(2)} MB/s`
              }
            }
          },
          scales: {
            x: {
              grid: { color: PALETTE.grid, drawTicks: false },
              border: { color: 'rgba(148, 163, 184, 0.2)' },
              ticks: { color: PALETTE.muted, maxTicksLimit: 16, font: { size: 9 } }
            },
            y: {
              beginAtZero: true,
              title: { display: true, text: 'MB/s', color: PALETTE.cyan, font: { size: 10, weight: '600' } },
              grid: { color: PALETTE.grid },
              border: { display: false },
              ticks: { color: PALETTE.muted, font: { size: 9 } }
            }
          }
        },
        plugins: [crosshairPlugin]
      });

      canvas.style.height = `${size}px`;
    },

    /**
     * Simple entropy chart: disk vs memory on one 0..8 scale plus a single
     * "looks encrypted" threshold line at 7.0.
     */
    renderEntropy(canvasId, timeline) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !timeline || !Array.isArray(timeline.t)) return;
      destroy('entropy');

      const labels = timeline.t.map(value => `${value}s`);
      const size = canvas.parentElement?.clientHeight || 260;
      const threshold = timeline.t.map(() => 7);

      instances.entropy = new Chart(canvas, {
        type: 'line',
        data: {
          labels,
          datasets: [
            {
              label: 'Disk writes',
              data: timeline.entropy_storage,
              borderColor: PALETTE.amber,
              borderWidth: 2,
              tension: 0.25,
              pointRadius: 0,
              pointHoverRadius: 4
            },
            {
              label: 'Memory writes',
              data: timeline.entropy_memory,
              borderColor: PALETTE.violet,
              borderWidth: 2,
              tension: 0.25,
              pointRadius: 0,
              pointHoverRadius: 4
            },
            {
              label: 'Encrypted-looking threshold (7.0)',
              data: threshold,
              borderColor: PALETTE.red,
              borderWidth: 1.4,
              borderDash: [6, 4],
              pointRadius: 0,
              pointHoverRadius: 0
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 450 },
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: {
              ...baseLegend(),
              labels: { ...baseLegend().labels, font: { size: 10, weight: '600' } }
            },
            tooltip: {
              ...baseTooltip(),
              callbacks: {
                title: items => `t = ${items[0]?.label || '0s'}`,
                label: item => `${item.dataset.label}: ${Number(item.parsed.y).toFixed(2)} / 8`
              }
            }
          },
          scales: {
            x: {
              grid: { color: PALETTE.grid, drawTicks: false },
              border: { color: 'rgba(148, 163, 184, 0.2)' },
              ticks: { color: PALETTE.muted, maxTicksLimit: 16, font: { size: 9 } }
            },
            y: {
              min: 0,
              max: 8,
              title: { display: true, text: 'entropy (0 = plain · 8 = random)', color: PALETTE.muted, font: { size: 10 } },
              grid: { color: PALETTE.grid },
              border: { display: false },
              ticks: { color: PALETTE.muted, stepSize: 2, font: { size: 9 } }
            }
          }
        },
        plugins: [crosshairPlugin]
      });

      canvas.style.height = `${size}px`;
    },

    /**
     * Plain-language risk factors rendered as simple horizontal bars. Each row
     * explains what the number means in one sentence.
     */
    renderRiskFactors(containerId, scan) {
      const container = document.getElementById(containerId);
      if (!container || !scan) return;

      const summary = scan.summary || {};
      const timeline = scan.timeline || {};
      const storage = Array.isArray(timeline.entropy_storage) ? timeline.entropy_storage : [];
      const memory = Array.isArray(timeline.entropy_memory) ? timeline.entropy_memory : [];
      const writeSpeeds = Array.isArray(timeline.throughput_w_mb) ? timeline.throughput_w_mb : [];
      const clamp = value => Math.max(0, Math.min(100, Number(value) || 0));
      const shareAbove = (values, threshold) => values.length
        ? (values.filter(value => Number(value) >= threshold).length / values.length) * 100
        : 0;

      const pageChurn = clamp(
        (Number(summary.total_4kb_pages || 0) * 1.8 +
          Number(summary.total_2mb_pages || 0) * 0.02 +
          Number(summary.total_mmio_pages || 0) * 0.001) / 1.6
      );

      const factors = [
        {
          id: 'disk-entropy',
          label: 'Unusual disk data',
          value: clamp(shareAbove(storage, 7.0)),
          detail: 'Measures how much of the file data written to disk looks scrambled or encrypted rather than regular text or files.',
          whatMeasures: 'How often files written to the hard drive looked scrambled or encrypted instead of normal readable files.',
          whyMatters: 'Normal files like Word documents, photos, and system files have familiar patterns. When ransomware locks files, it encrypts them into scrambled, random-looking data.',
          interpret: 'Low (under 40): Normal daily work, like typing or browsing. Medium (40–65): Compressed files or media. High (above 65): Strong sign that files are being encrypted in bulk.',
          limitation: 'Legitimate actions like creating a ZIP file also write scrambled data, so RanSMAP checks other clues before deciding.'
        },
        {
          id: 'mem-entropy',
          label: 'Unusual memory data',
          value: clamp(shareAbove(memory, 7.0)),
          detail: 'Measures how much of the computer’s RAM contains scrambled data typical of active encryption keys.',
          whatMeasures: 'How often the computer’s active memory (RAM) held scrambled data while software was running.',
          whyMatters: 'Before ransomware locks files on the disk, it generates secret encryption keys and stages scrambled data in the computer’s memory.',
          interpret: 'Low (under 40): Normal memory usage. Medium (40–65): Heavy background apps or video playback. High (above 65): Strong indicator that encryption keys are actively being generated in RAM.',
          limitation: 'Browsing secure HTTPS websites or streaming protected video also uses encrypted data in memory temporarily.'
        },
        {
          id: 'sustained-writes',
          label: 'Continuous heavy file writing',
          value: clamp(shareAbove(writeSpeeds, 1.0)),
          detail: 'Measures how continuously files are being written to disk at high speed without stopping.',
          whatMeasures: 'How frequently and heavily files are being written to the hard drive without pausing (over 1 MB every second).',
          whyMatters: 'Normal users write files in short bursts, such as saving a document. Ransomware writes nonstop to lock thousands of files as fast as possible.',
          interpret: 'Low (under 40): Normal office work or browsing. Medium (40–65): Downloading a large file or installing software. High (above 65): Nonstop writing that strongly suggests mass file tampering.',
          limitation: 'Copying a large folder or downloading a game also writes continuously, which is why speed is always checked alongside data randomness.'
        },
        {
          id: 'peak-write',
          label: 'Highest disk writing speed',
          value: clamp(Number(summary.peak_write_mb || 0) / 400 * 100),
          detail: `The fastest burst reached ${Number(summary.peak_write_mb || 0).toFixed(1)} MB/s. Short bursts are common in normal computer use.`,
          whatMeasures: `The maximum speed reached while writing files to disk in any split-second window (${Number(summary.peak_write_mb || 0).toFixed(1)} MB/s).`,
          whyMatters: 'Shows how aggressively files are being written. Modern ransomware pushes disk speed to the limit to encrypt as many files as it can before getting detected.',
          interpret: 'Low (under 100 MB/s): Typical everyday activity. High (above 250 MB/s): Rapid burst of file writing that warrants inspection.',
          limitation: 'Saving a large video or exporting a 3D model can create high write bursts without being malicious.'
        },
        {
          id: 'page-churn',
          label: 'Unusual memory usage',
          value: pageChurn,
          detail: 'Measures how rapidly the computer’s memory is being allocated, modified, and swapped.',
          whatMeasures: 'How intensely the running program grabbed, modified, and released blocks of computer memory (RAM).',
          whyMatters: 'Ransomware creates multiple background workers to rapidly load victim files into memory, scramble them, and write them back out.',
          interpret: 'Low (under 40): Standard app usage. Medium (40–65): Running many browser tabs or heavier programs. High (above 65): Aggressive memory usage typical of mass file scrambling.',
          limitation: 'Memory-heavy tools like software compilers, photo editors, and databases also use large amounts of memory.'
        },
        {
          id: 'novelty-score',
          label: 'Different from normal computer behavior',
          value: clamp(Number(scan.novelty?.score || 0)),
          detail: 'Measures how much this activity differs from normal computer behavior RanSMAP learned during training.',
          whatMeasures: 'A score from 0 to 100 showing how much this activity differs from normal computer usage.',
          whyMatters: 'Helps detect brand-new (zero-day) ransomware that antivirus tools have never seen before by spotting abnormal execution patterns.',
          interpret: 'Low (under 40): Familiar everyday computer use. Medium (40–65): Slightly unusual activity. High (above 65): Very unfamiliar behavior that should be reviewed.',
          limitation: 'Installing a new software update or running an unusual utility can also differ from normal patterns without being harmful.'
        }
      ];

      container.innerHTML = factors.map(factor => {
        const value = Math.round(factor.value);
        const level = value >= 65 ? 'high' : value >= 40 ? 'medium' : 'low';
        const status = level === 'high' ? 'High' : level === 'medium' ? 'Medium' : 'Low';
        return `
          <div class="risk-factor ${level}">
            <div class="risk-factor-top">
              <span class="risk-factor-label">${escapeHtml(factor.label)}</span>
              <span class="risk-factor-reading">
                <span class="risk-factor-value">${value}<small>/100</small></span>
                <span class="risk-factor-status">${status}</span>
              </span>
            </div>
            <div class="risk-factor-track" role="progressbar" aria-label="${escapeHtml(factor.label)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${value}">
              <div class="risk-factor-fill" style="width:${value}%"></div>
            </div>
            <p class="risk-factor-detail">${escapeHtml(factor.detail)}</p>
            <button type="button" class="risk-factor-details-btn" data-factor-toggle="${factor.id}">What does this mean?</button>
            <div id="factor-exp-${factor.id}" class="risk-factor-expandable hidden">
              <p><strong>What it measures:</strong> ${escapeHtml(factor.whatMeasures)}</p>
              <p><strong>Why it matters:</strong> ${escapeHtml(factor.whyMatters)}</p>
              <p><strong>Interpretation:</strong> ${escapeHtml(factor.interpret)}</p>
              <p><strong>Important limit:</strong> ${escapeHtml(factor.limitation)}</p>
            </div>
          </div>
        `;
      }).join('');

      container.querySelectorAll('.risk-factor-details-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
          const fid = e.currentTarget.dataset.factorToggle;
          const exp = container.querySelector(`#factor-exp-${fid}`);
          if (exp) {
            const isHidden = exp.classList.toggle('hidden');
            e.currentTarget.textContent = isHidden ? 'What does this mean?' : '▲ Hide explanation';
          }
        });
      });
    },

    /**
     * Class-probability doughnut with the leading class rendered in the center.
     */
    renderProbabilities(canvasId, classProbs) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !classProbs) return;
      destroy('probabilities');

      const entries = Object.entries(classProbs)
        .map(([label, value]) => ({ label, value: Number(value) || 0 }))
        .sort((a, b) => b.value - a.value);
      if (!entries.length) return;

      const colors = entries.map(entry => BENIGN_CLASSES.has(entry.label) ? PALETTE.emerald : PALETTE.red);
      const leader = entries[0];

      const centerText = {
        id: 'ransmapDoughnutCenter',
        afterDraw(chart) {
          const { ctx, chartArea } = chart;
          if (!chartArea) return;
          const x = (chartArea.left + chartArea.right) / 2;
          const y = (chartArea.top + chartArea.bottom) / 2;
          ctx.save();
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = '#f8fafc';
          ctx.font = '800 18px "Segoe UI", system-ui, sans-serif';
          ctx.fillText(`${(leader.value * 100).toFixed(1)}%`, x, y - 4);
          ctx.fillStyle = PALETTE.muted;
          ctx.font = '600 9px "Segoe UI", system-ui, sans-serif';
          ctx.fillText(leader.label.toUpperCase().slice(0, 18), x, y + 14);
          ctx.restore();
        }
      };

      instances.probabilities = new Chart(canvas, {
        type: 'doughnut',
        data: {
          labels: entries.map(entry => entry.label),
          datasets: [{
            data: entries.map(entry => Math.round(entry.value * 1000) / 10),
            backgroundColor: colors.map(color => color === PALETTE.red ? 'rgba(239, 68, 68, 0.82)' : 'rgba(16, 185, 129, 0.8)'),
            borderColor: '#0b0e16',
            borderWidth: 2,
            hoverOffset: 6
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '64%',
          animation: { animateRotate: true, duration: 650 },
          plugins: {
            legend: {
              position: 'right',
              labels: {
                color: PALETTE.text,
                usePointStyle: true,
                pointStyle: 'circle',
                boxWidth: 7,
                boxHeight: 7,
                padding: 10,
                font: { size: 10 },
                generateLabels(chart) {
                  const dataset = chart.data.datasets[0];
                  return chart.data.labels.map((label, index) => ({
                    text: `${label} — ${dataset.data[index]}%`,
                    fillStyle: dataset.backgroundColor[index],
                    strokeStyle: dataset.backgroundColor[index],
                    lineWidth: 0,
                    pointStyle: 'circle',
                    hidden: false,
                    index
                  }));
                }
              }
            },
            tooltip: {
              ...baseTooltip(),
              callbacks: { label: item => `${item.label}: ${item.parsed}% confidence` }
            }
          }
        },
        plugins: [centerText]
      });
    },

    /**
     * Diverging feature-attribution bars. Red pushes toward ransomware risk,
     * green pulls away from it.
     */
    renderFeatureContributions(canvasId, features) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !Array.isArray(features) || !features.length) return;
      destroy('features');

      const top = features.slice(0, 8).slice().reverse();
      const labels = top.map(feature => feature.label || feature.key || 'feature');
      const values = top.map(feature => Number(feature.importance_pct) || 0);
      const decreases = top.map(feature => String(feature.direction || '').includes('decreases'));

      instances.features = new Chart(canvas, {
        type: 'bar',
        data: {
          labels,
          datasets: [{
            data: values,
            backgroundColor: decreases.map(flag => flag ? 'rgba(16, 185, 129, 0.78)' : 'rgba(239, 68, 68, 0.82)'),
            borderColor: decreases.map(flag => flag ? '#34d399' : '#f87171'),
            borderWidth: 1,
            borderRadius: 5,
            barPercentage: 0.72
          }]
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 550 },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...baseTooltip(),
              callbacks: {
                label: item => {
                  const feature = top[item.dataIndex] || {};
                  return [
                    `${feature.importance_pct || 0}% of attribution`,
                    feature.direction || '',
                    `Observed: ${feature.value ?? '—'} ${feature.unit || ''}`,
                    feature.description || ''
                  ].filter(Boolean);
                }
              }
            }
          },
          scales: {
            x: {
              beginAtZero: true,
              grid: { color: PALETTE.grid },
              border: { display: false },
              ticks: { color: PALETTE.muted, callback: value => `${value}%`, font: { size: 9 } }
            },
            y: {
              grid: { display: false },
              border: { display: false },
              ticks: { color: PALETTE.text, font: { size: 10, weight: '600' } }
            }
          }
        }
      });
    },

    /**
     * Fleet trend: stacked verdict counts per day.
     */
    renderTrend(canvasId, trend) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !Array.isArray(trend) || !trend.length) return;
      destroy('trend');

      const labels = trend.map(point => point.day?.slice(5) || point.day);
      instances.trend = new Chart(canvas, {
        type: 'line',
        data: {
          labels,
          datasets: [
            {
              label: 'Benign',
              data: trend.map(point => point.benign),
              borderColor: PALETTE.emerald,
              backgroundColor: 'rgba(16, 185, 129, 0.14)',
              fill: true,
              tension: 0.3,
              borderWidth: 2,
              pointRadius: 2
            },
            {
              label: 'Ransomware',
              data: trend.map(point => point.ransomware),
              borderColor: PALETTE.red,
              backgroundColor: 'rgba(239, 68, 68, 0.14)',
              fill: true,
              tension: 0.3,
              borderWidth: 2,
              pointRadius: 2
            },
            {
              label: 'Total scans',
              data: trend.map(point => point.total),
              borderColor: PALETTE.gold,
              borderDash: [5, 3],
              tension: 0.3,
              borderWidth: 1.5,
              pointRadius: 0
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: baseLegend(),
            tooltip: baseTooltip()
          },
          scales: {
            x: {
              grid: { color: PALETTE.grid, drawTicks: false },
              border: { display: false },
              ticks: { color: PALETTE.muted, font: { size: 9 } }
            },
            y: {
              beginAtZero: true,
              grid: { color: PALETTE.grid },
              border: { display: false },
              ticks: { color: PALETTE.muted, precision: 0, font: { size: 9 } }
            }
          }
        }
      });
    },

    /**
     * Source distribution doughnut for the fleet analytics tab.
     */
    renderSourceBreakdown(canvasId, sources) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !Array.isArray(sources) || !sources.length) return;
      destroy('sources');

      const colors = ['#d4af37', '#38bdf8', '#a855f7', '#10b981', '#f59e0b', '#f87171', '#64748b', '#eab308'];
      instances.sources = new Chart(canvas, {
        type: 'bar',
        data: {
          labels: sources.map(source => source.source),
          datasets: [{
            data: sources.map(source => source.count),
            backgroundColor: sources.map((_, index) => `${colors[index % colors.length]}cc`),
            borderColor: sources.map((_, index) => colors[index % colors.length]),
            borderWidth: 1,
            borderRadius: 5,
            barPercentage: 0.7
          }]
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: baseTooltip()
          },
          scales: {
            x: {
              beginAtZero: true,
              grid: { color: PALETTE.grid },
              border: { display: false },
              ticks: { color: PALETTE.muted, precision: 0, font: { size: 9 } }
            },
            y: {
              grid: { display: false },
              border: { display: false },
              ticks: { color: PALETTE.text, font: { size: 10 } }
            }
          }
        }
      });
    },

    /**
     * Authentic KernelSHAP Diverging Horizontal Bar Chart.
     * Displays signed feature attributions pushing toward ransomware (positive, red)
     * or pulling toward benign (negative, green).
     */
    renderShapDivergenceBar(canvasId, features) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !Array.isArray(features) || !features.length) return;
      destroy('shapDivergence');

      const top = features.slice(0, 10).slice().reverse();
      const labels = top.map(f => f.label || f.key);
      const values = top.map(f => Number(f.shap_value) || 0);
      const isPos = top.map(f => f.shap_value >= 0);

      instances.shapDivergence = new Chart(canvas, {
        type: 'bar',
        data: {
          labels,
          datasets: [{
            data: values,
            backgroundColor: isPos.map(p => p ? 'rgba(239, 68, 68, 0.85)' : 'rgba(16, 185, 129, 0.85)'),
            borderColor: isPos.map(p => p ? '#ef4444' : '#10b981'),
            borderWidth: 1.5,
            borderRadius: 4,
            barPercentage: 0.75
          }]
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 600 },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...baseTooltip(),
              callbacks: {
                label: item => {
                  const f = top[item.dataIndex] || {};
                  return [
                    `SHAP Attribution: ${f.shap_value > 0 ? '+' : ''}${Number(f.shap_value).toFixed(4)}`,
                    `Relative Impact: ${f.relative_importance || 0}%`,
                    `Observed: ${f.observed_value || '—'}`,
                    f.direction_label || (f.shap_value >= 0 ? 'Increased Ransomware Risk' : 'Supported Benign')
                  ];
                }
              }
            }
          },
          scales: {
            x: {
              grid: { color: PALETTE.grid },
              border: { display: true, color: 'rgba(212, 175, 55, 0.4)' },
              ticks: { color: PALETTE.muted, callback: v => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)), font: { size: 10 } }
            },
            y: {
              grid: { display: false },
              border: { display: false },
              ticks: { color: PALETTE.text, font: { size: 11, weight: '600' } }
            }
          }
        }
      });
    },

    /**
     * SHAP Beeswarm / Temporal Distribution visualization.
     * Plots feature attribution distributions across temporal execution epochs.
     */
    renderShapBeeswarm(canvasId, points, topFeatures) {
      const canvas = niceCanvas(canvasId);
      if (!canvas || !Array.isArray(points) || !points.length) return;
      destroy('shapBeeswarm');

      // Unique features in order
      const featLabels = (topFeatures || []).slice(0, 8).map(f => f.label || f.key).reverse();
      const labelMap = {};
      featLabels.forEach((lbl, idx) => { labelMap[lbl] = idx; });

      const scatterData = [];
      const pointColors = [];
      const pointBorderColors = [];

      points.forEach(pt => {
        const yBase = labelMap[pt.feature_label];
        if (yBase === undefined) return;
        const jitter = (Math.random() - 0.5) * 0.32;
        const xVal = Number(pt.shap_value) || 0;
        scatterData.push({
          x: xVal,
          y: yBase + jitter,
          meta: pt
        });

        if (pt.direction === 'positive') {
          pointColors.push('rgba(239, 68, 68, 0.78)');
          pointBorderColors.push('#ff7878');
        } else {
          pointColors.push('rgba(56, 189, 248, 0.78)');
          pointBorderColors.push('#38bdf8');
        }
      });

      instances.shapBeeswarm = new Chart(canvas, {
        type: 'scatter',
        data: {
          datasets: [{
            data: scatterData,
            backgroundColor: pointColors,
            borderColor: pointBorderColors,
            borderWidth: 1.5,
            pointRadius: 6,
            pointHoverRadius: 9
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 600 },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...baseTooltip(),
              callbacks: {
                label: item => {
                  const pt = item.raw.meta || {};
                  return [
                    `${pt.feature_label} (${pt.time_window || ''})`,
                    `Window SHAP: ${pt.shap_value > 0 ? '+' : ''}${pt.shap_value}`,
                    `Window Value: ${pt.formatted_value || pt.raw_value}`,
                    pt.direction === 'positive' ? 'Elevated threat signal' : 'Benign pattern'
                  ];
                }
              }
            }
          },
          scales: {
            x: {
              grid: { color: PALETTE.grid },
              border: { color: 'rgba(212, 175, 55, 0.4)' },
              title: { display: true, text: 'SHAP Value (Impact on Ransomware Verdict)', color: PALETTE.muted, font: { size: 10 } },
              ticks: { color: PALETTE.muted, callback: v => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)), font: { size: 10 } }
            },
            y: {
              min: -0.6,
              max: featLabels.length - 0.4,
              grid: { color: 'rgba(148, 163, 184, 0.08)' },
              border: { display: false },
              ticks: {
                stepSize: 1,
                callback: val => featLabels[Math.round(val)] || '',
                color: PALETTE.text,
                font: { size: 11, weight: '600' }
              }
            }
          }
        }
      });
    }
  };
})();
