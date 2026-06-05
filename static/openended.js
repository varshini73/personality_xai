// static/openended.js
function updateOECount(id) {
  const ta = document.getElementById(id);
  const counter = document.getElementById('count_' + id);
  if (ta && counter) counter.textContent = `${ta.value.length} / 500`;
}

function resetOE() {
  ['a1','a2','a3','a4','a5'].forEach(id => {
    const ta = document.getElementById(id);
    if (ta) ta.value = '';
    updateOECount(id);
  });
  document.getElementById('results').style.display = 'none';
  hideError('oeError');
}

async function submitOpenEnded() {
  hideError('oeError');
  document.getElementById('results').style.display = 'none';

  const answers = {};
  let emptyCount = 0;
  ['a1','a2','a3','a4','a5'].forEach(id => {
    const val = (document.getElementById(id)?.value || '').trim();
    answers[id] = val;
    if (val.length < 5) emptyCount++;
  });

  if (emptyCount > 0) {
    showError('oeError', 'Please answer all 5 questions with meaningful responses (at least a few words each).');
    return;
  }

  const btn = document.getElementById('oeBtn');
  btn.disabled = true;
  showLoading('oeLoading');

  try {
    const res = await fetch('/api/openended', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({answers})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Analysis failed.');
    renderResults(data, true);
    setTimeout(() => { window.location.href = '/results'; }, 1800);
  } catch (err) {
    showError('oeError', err.message);
  } finally {
    btn.disabled = false;
    hideLoading('oeLoading');
  }
}