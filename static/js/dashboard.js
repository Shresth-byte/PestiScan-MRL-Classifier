/* dashboard.js — PestiScan dashboard feature chart */

(async function () {
  'use strict';

  const container = document.getElementById('coef-chart');
  if (!container) return;

  try {
    const res  = await fetch('/api/feature_importance');
    const data = await res.json();
    if (data.error) { container.innerHTML = `<p style="color:var(--subtle)">${data.error}</p>`; return; }

    const { features, coefficients } = data;
    const maxAbs = Math.max(...coefficients.map(Math.abs));

    // Zero line in center
    let html = `<div class="coef-bar-row" style="margin-bottom:0">
      <div class="coef-feature" style="font-size:.65rem;color:var(--subtle)">Feature</div>
      <div class="coef-track" style="background:transparent">
        <div class="coef-zero-line"></div>
        <div style="position:absolute;left:calc(50% - 20px);bottom:-18px;font-size:.6rem;color:var(--subtle)">0</div>
        <div style="position:absolute;left:0;bottom:-18px;font-size:.6rem;color:var(--danger)">Decreases Risk</div>
        <div style="position:absolute;right:0;bottom:-18px;font-size:.6rem;color:var(--success)">Increases Risk</div>
      </div>
      <div class="coef-val" style="font-size:.65rem;color:var(--subtle)">Coef</div>
    </div>`;

    features.forEach((feat, i) => {
      const coef  = coefficients[i];
      const pct   = (Math.abs(coef) / maxAbs) * 45; // max 45% of half-track
      const isPos = coef > 0;
      const isZero = coef === 0;
      const cls   = isZero ? 'zero' : isPos ? 'pos' : 'neg';

      const displayName = feat
        .replace(/_/g, ' ')
        .replace('log ', 'log ')
        .replace('concen to tol ratio', 'conc/MRL ratio')
        .replace('is enforcement', 'enforcement test')
        .replace('state ', 'state: ');

      html += `
        <div class="coef-bar-row">
          <div class="coef-feature" title="${feat}">${displayName}</div>
          <div class="coef-track">
            <div class="coef-zero-line"></div>
            <div class="coef-fill ${cls}" style="width:${isZero ? '2px' : pct + '%'}"></div>
          </div>
          <div class="coef-val">${coef === 0 ? '0 (pruned)' : coef.toFixed(4)}</div>
        </div>
      `;
    });

    container.innerHTML = html;

  } catch (err) {
    container.innerHTML = `<p style="color:var(--subtle)">Failed to load feature data.</p>`;
  }
})();
