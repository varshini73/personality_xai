// static/analysis.js
const textarea = document.getElementById('inputText');
const charCount = document.getElementById('charCount');

textarea.addEventListener('input', () => {
  charCount.textContent = `${textarea.value.length} / 5000`;
});

function loadSample(type) {
  textarea.value = SAMPLES[type];
  charCount.textContent = `${textarea.value.length} / 5000`;
}

function clearAnalysis() {
  textarea.value = '';
  charCount.textContent = '0 / 5000';
  document.getElementById('results').style.display = 'none';
  hideError('errorBox');
}

async function runTextAnalysis() {
  const text = textarea.value.trim();
  const btn = document.getElementById('analyzeBtn');
  hideError('errorBox');
  document.getElementById('results').style.display = 'none';

  if (text.length < 20) {
    showError('errorBox', 'Please enter at least 20 characters for a meaningful analysis.');
    return;
  }

  btn.disabled = true;
  showLoading('loadingBox');

  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Analysis failed.');
    renderResults(data, true);
    // Show inline result first, then offer full page
    setTimeout(() => { window.location.href = '/results'; }, 1800);
  } catch (err) {
    showError('errorBox', err.message);
  } finally {
    btn.disabled = false;
    hideLoading('loadingBox');
  }
}