// static/quiz.js
const TOTAL_Q = 25;

function updateProgress() {
  const answered = new Set();
  document.querySelectorAll('#quizForm input[type=radio]:checked').forEach(r => {
    answered.add(r.name);
    const card = r.closest('.quiz-card');
    if (card) card.classList.add('answered');
  });
  const count = answered.size;
  document.getElementById('progressFill').style.width = (count / TOTAL_Q * 100) + '%';
  document.getElementById('progressText').textContent = `${count} / ${TOTAL_Q} answered`;
}

function resetQuiz() {
  document.getElementById('quizForm').reset();
  document.querySelectorAll('.quiz-card').forEach(c => c.classList.remove('answered'));
  document.getElementById('results').style.display = 'none';
  hideError('quizError');
  updateProgress();
}

async function submitQuiz() {
  hideError('quizError');
  document.getElementById('results').style.display = 'none';

  const answers = {};
  let missing = [];
  for (let i = 1; i <= TOTAL_Q; i++) {
    const selected = document.querySelector(`input[name="q${i}"]:checked`);
    if (!selected) missing.push(`Q${i}`);
    else answers[`q${i}`] = parseInt(selected.value);
  }

  if (missing.length > 0) {
    showError('quizError', `Please answer all questions. Missing: ${missing.join(', ')}`);
    document.querySelector('.quiz-card:not(.answered)')?.scrollIntoView({behavior:'smooth'});
    return;
  }

  const btn = document.getElementById('quizBtn');
  btn.disabled = true;
  showLoading('quizLoading');

  try {
    const res = await fetch('/api/quiz', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({answers})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Quiz scoring failed.');
    renderResults(data, false);
    // Also redirect to full results page after short delay
    setTimeout(() => { window.location.href = '/results'; }, 1800);
  } catch (err) {
    showError('quizError', err.message);
  } finally {
    btn.disabled = false;
    hideLoading('quizLoading');
  }
}