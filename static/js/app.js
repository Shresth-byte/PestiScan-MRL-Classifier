/* app.js — PestiScan prediction form logic */

(function () {
  'use strict';

  const form       = document.getElementById('predict-form');
  const btn        = document.getElementById('predict-btn');
  const resultIdle = document.getElementById('result-idle');
  const resultBody = document.getElementById('result-body');
  const concenIn   = document.getElementById('concen');
  const tolIn      = document.getElementById('tolerance');
  const ratioDisp  = document.getElementById('ratio-display');
  const ratioFill  = document.getElementById('ratio-fill');

  // ── Ratio bar live update ─────────────────────────────────────────────
  function updateRatio() {
    const c = parseFloat(concenIn?.value) || 0;
    const t = parseFloat(tolIn?.value) || 1;
    const ratio = c / Math.max(t, 1e-9);
    const pct   = Math.min(ratio / 2, 1) * 100; // cap at 2×

    if (ratioDisp) ratioDisp.textContent = ratio.toFixed(3) + '×';
    if (ratioFill)  ratioFill.style.width = pct + '%';
  }

  concenIn?.addEventListener('input', updateRatio);
  tolIn?.addEventListener('input', updateRatio);
  updateRatio();

  // ── Gauge arc helper ──────────────────────────────────────────────────
  function setGauge(probPct, color) {
    const arc  = document.getElementById('gauge-arc');
    const text = document.getElementById('gauge-pct');
    if (!arc || !text) return;
    // The arc total length ≈ 283 (π * r = π * 90)
    const total  = 283;
    const offset = total - (probPct / 100) * total;
    arc.style.strokeDashoffset = offset;
    arc.style.stroke = color;
    text.textContent = probPct.toFixed(1) + '%';
    text.style.fill = color;
  }

  // ── Insight grid ──────────────────────────────────────────────────────
  function buildInsights(formData, prob) {
    const concen  = parseFloat(formData.get('concen')) || 0;
    const tol     = parseFloat(formData.get('tolerance')) || 1;
    const lod     = parseFloat(formData.get('lod')) || 0;
    const origin  = formData.get('origin');
    const claim   = formData.get('claim');
    const tclass  = formData.get('testclass');
    const ratio   = concen / Math.max(tol, 1e-9);

    const items = [
      {
        label: 'Conc/MRL Ratio',
        value: ratio.toFixed(4) + '×',
        cls: ratio > 0.8 ? 'bad' : ratio > 0.5 ? '' : 'good',
      },
      {
        label: 'Concentration',
        value: concen + ' ppm',
        cls: '',
      },
      {
        label: 'MRL Tolerance',
        value: tol + ' ppm',
        cls: '',
      },
      {
        label: 'LOD/MRL Ratio',
        value: (lod / Math.max(tol, 1e-9)).toFixed(4),
        cls: '',
      },
      {
        label: 'Test Class',
        value: tclass === 'E' ? 'ENFORCEMENT ⚠' : 'Standard',
        cls: tclass === 'E' ? 'bad' : 'good',
      },
      {
        label: 'Claim',
        value: {'NC':'None','PO':'Organic','PP':'Pesticide-Free','OT':'Other'}[claim] || claim,
        cls: claim === 'PO' || claim === 'PP' ? 'good' : '',
      },
    ];

    const grid = document.getElementById('insight-grid');
    if (!grid) return;
    grid.innerHTML = items.map(i => `
      <div class="insight-item">
        <div class="insight-label">${i.label}</div>
        <div class="insight-value ${i.cls}">${i.value}</div>
      </div>
    `).join('');
  }

  // ── Form submit ───────────────────────────────────────────────────────
  form?.addEventListener('submit', async (e) => {
    e.preventDefault();

    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Predicting…';

    const fd = new FormData(form);

    try {
      const res  = await fetch('/predict', { method: 'POST', body: fd });
      const contentType = res.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error(`Server returned ${res.status} ${res.statusText || 'non-JSON response'}`);
      }
      const data = await res.json();

      if (!res.ok || data.error) {
        alert(data.error || `Prediction failed with status ${res.status}`);
        return;
      }

      // Show result panel
      resultIdle.style.display = 'none';
      resultBody.style.display = 'block';
      resultBody.classList.remove('fade-in');
      void resultBody.offsetWidth;
      resultBody.classList.add('fade-in');

      // Verdict badge
      const badge = document.getElementById('verdict-badge');
      const icon  = document.getElementById('verdict-icon');
      const risk  = document.getElementById('verdict-risk');
      const msg   = document.getElementById('verdict-msg');

      badge.className = 'verdict-badge';
      if (data.risk_color === 'danger')  badge.classList.add('v-danger');
      if (data.risk_color === 'success') badge.classList.add('v-success');
      if (data.risk_color === 'warning') badge.classList.add('v-warning');

      const iconMap = { LOW: '✔', MEDIUM: '⚠', HIGH: '✖' };
      const colorMap = { LOW: '#3fb950', MEDIUM: '#e3b341', HIGH: '#f85149' };

      icon.textContent = iconMap[data.risk_label] || '?';
      icon.style.color = colorMap[data.risk_label];
      risk.textContent = data.risk_label + ' RISK';
      risk.style.color = colorMap[data.risk_label];
      msg.textContent  = data.message;

      // Gauge
      setGauge(data.probability, colorMap[data.risk_label]);

      // Insights
      buildInsights(fd, data.probability);

    } catch (err) {
      alert('Prediction failed: ' + err.message);
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<span class="btn-icon">◈</span> Run Prediction';
    }
  });

})();
