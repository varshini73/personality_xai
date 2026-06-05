// static/app.js  — shared across all pages

const TRAIT_COLORS = {
  Openness: '#60d0f0', Conscientiousness: '#c8f060',
  Extraversion: '#f0c060', Agreeableness: '#b060f0', Neuroticism: '#f06060'
};

const SAMPLES = {
  introvert: "I spend most of my weekends reading, writing in my journal, or working on personal projects alone. I find large social gatherings extremely tiring and need days to recover from them. My best conversations happen one-on-one, where I can really think deeply and express my ideas without feeling rushed or overwhelmed by noise.",
  extrovert: "I absolutely love being around people! Weekends are for parties, meetups, and spontaneous adventures. I get my best ideas when I am talking things through with others and I feel completely energized by social interaction. The more people the better — I genuinely thrive in group settings and love meeting strangers.",
  ambivert: "I enjoy both social time and quiet time depending on my mood and the situation. Sometimes I love going out with friends and being the life of the party, and other times I need a quiet night alone to recharge and think. I can adapt to most environments and feel comfortable in groups or by myself."
};

// ── Shared render function ─────────────────────────────────────────────────

function renderResults(data, showShap = true) {
  const { personality, confidence, description, annotated_words,
          top_positive_words, top_negative_words, big_five, probabilities } = data;

  // Banner
  const typeEl = document.getElementById('personalityType');
  typeEl.textContent = personality;
  typeEl.className = `personality-type ${personality}`;
  document.getElementById('confidenceScore').textContent = confidence;
  const descEl = document.getElementById('personalityDesc');
  if (descEl) descEl.textContent = description || '';

  // Probability bars
  const probBars = document.getElementById('probBars');
  if (probBars && probabilities) {
    probBars.innerHTML = Object.entries(probabilities).map(([cls, pct]) => `
      <div class="prob-row">
        <div class="prob-label"><span>${cls}</span><span>${pct}%</span></div>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill ${cls}" data-w="${pct}" style="width:0%"></div>
        </div>
      </div>`).join('');
  }

  // Big Five bars
  const traitList = document.getElementById('traitList');
  traitList.innerHTML = '';
  for (const [trait, score] of Object.entries(big_five)) {
    const color = TRAIT_COLORS[trait] || '#c8f060';
    traitList.innerHTML += `
      <div class="trait-row">
        <div class="trait-header">
          <span class="trait-name">${trait}</span>
          <span class="trait-score" style="color:${color}">${score}%</span>
        </div>
        <div class="trait-bar-bg">
          <div class="trait-bar-fill" style="background:${color}" data-width="${score}"></div>
        </div>
      </div>`;
  }

  // Animate bars
  requestAnimationFrame(() => {
    document.querySelectorAll('.trait-bar-fill').forEach(el => {
      el.style.width = el.dataset.width + '%';
    });
    document.querySelectorAll('.prob-bar-fill').forEach(el => {
      el.style.width = el.dataset.w + '%';
    });
  });

  // SHAP words
  const shapWordsEl = document.getElementById('shapWords');
  if (showShap && top_positive_words && top_negative_words) {
    shapWordsEl.innerHTML = `
      <div class="shap-word-group">
        <div class="shap-group-label pos">↑ Supporting words</div>
        <div class="shap-pills">${top_positive_words.slice(0,12).map(([w]) =>
          `<span class="shap-pill pos">${w}</span>`).join('')}</div>
      </div>
      <div class="shap-word-group">
        <div class="shap-group-label neg">↓ Opposing words</div>
        <div class="shap-pills">${top_negative_words.slice(0,12).map(([w]) =>
          `<span class="shap-pill neg">${w}</span>`).join('')}</div>
      </div>`;

    // Annotated text
    const annotatedSection = document.getElementById('annotatedSection');
    if (annotatedSection && annotated_words) {
      annotatedSection.style.display = 'block';
      const classMap = {
        pos_high:'w-pos-high', pos_medium:'w-pos-med', pos_low:'w-pos-low',
        neg_high:'w-neg-high', neg_medium:'w-neg-med', neg_low:'w-neg-low', neutral:''
      };
      document.getElementById('highlightedText').innerHTML =
        annotated_words.map(item =>
          `<span class="${classMap[item.type] || ''}" title="SHAP: ${item.value}">${item.word}</span> `
        ).join('');
    }
  } else {
    shapWordsEl.innerHTML = '<p style="color:var(--muted);font-size:14px;">SHAP word analysis is available for text-based methods only.</p>';
  }

  const resultsEl = document.getElementById('results');
  resultsEl.style.display = 'block';
  resultsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function showError(id, msg) {
  const el = document.getElementById(id);
  if (el) { el.textContent = msg; el.style.display = 'block'; }
}
function hideError(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = 'none';
}
function showLoading(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = 'flex';
}
function hideLoading(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = 'none';
}