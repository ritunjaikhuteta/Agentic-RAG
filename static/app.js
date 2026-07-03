/* ============================================================
   Agentic RAG — Frontend Application Logic
   Manages SSE connection, pipeline state, and UI rendering
   ============================================================ */

/* ── DOM refs ── */
const questionInput = document.getElementById('questionInput');
const sendBtn       = document.getElementById('sendBtn');
const sendIcon      = document.getElementById('sendIcon');
const loadingIcon   = document.getElementById('loadingIcon');
const apiKeyInput   = document.getElementById('apiKeyInput');
const keyStatus     = document.getElementById('keyStatus');
const stepsFeed     = document.getElementById('stepsFeed');
const answerCard    = document.getElementById('answerCard');
const answerBody    = document.getElementById('answerBody');
const answerBadge   = document.getElementById('answerBadge');
const statRewrites  = document.getElementById('statRewrites');
const statGens      = document.getElementById('statGens');
const statWebSearch = document.getElementById('statWebSearch');
const copyBtn       = document.getElementById('copyBtn');

/* ── Pipeline node elements (keyed by node name) ── */
const NODE_IDS = [
  'transform_query',
  'retrieve',
  'grade_documents',
  'web_search',
  'generate',
  'finalize_best_effort',
];

const nodeEls = {};
NODE_IDS.forEach(id => {
  nodeEls[id] = document.getElementById(`node-${id}`);
});

/* ── State ── */
let activeSSE = null;
let isRunning = false;
let lastGeneration = '';

/* ── Helpers ── */
function setNodeState(name, state) {
  const el = nodeEls[name];
  if (!el) return;
  el.classList.remove('running', 'done', 'error');
  // remove shimmer
  el.querySelector('.node-shimmer')?.remove();
  if (state === 'running') {
    el.classList.add('running');
    const shimmer = document.createElement('div');
    shimmer.className = 'node-shimmer';
    el.appendChild(shimmer);
  } else if (state === 'done') {
    el.classList.add('done');
  } else if (state === 'error') {
    el.classList.add('error');
  }
}

function resetAllNodes() {
  NODE_IDS.forEach(id => setNodeState(id, 'idle'));
}

function addStep(dotClass, title, detailHTML) {
  // Remove empty state if present
  const empty = stepsFeed.querySelector('.empty-state');
  if (empty) empty.remove();

  const el = document.createElement('div');
  el.className = 'step-item';
  el.innerHTML = `
    <div class="step-dot ${dotClass}"></div>
    <div class="step-content">
      <div class="step-title">${title}</div>
      <div class="step-detail">${detailHTML}</div>
    </div>
  `;
  stepsFeed.appendChild(el);
  stepsFeed.scrollTop = stepsFeed.scrollHeight;
}

function docChipsHTML(docs, variant = 'keep') {
  if (!docs || docs.length === 0) return '<em>No documents</em>';
  return '<div class="doc-chips">' + docs.map(d =>
    `<span class="doc-chip ${variant}" title="${escHtml(d.snippet || '')}">${escHtml(d.id)} · ${escHtml(d.source.split('/').pop())}</span>`
  ).join('') + '</div>';
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function setLoading(loading) {
  isRunning = loading;
  sendBtn.disabled = loading;
  questionInput.disabled = loading;
  sendIcon.style.display  = loading ? 'none' : 'block';
  loadingIcon.style.display = loading ? 'block' : 'none';
  sendBtn.classList.toggle('loading', loading);
}

function resetUI() {
  stepsFeed.innerHTML = `
    <div class="empty-state">
      <div class="emoji">🔍</div>
      <p>Ask a question to see the pipeline in action</p>
    </div>
  `;
  answerCard.classList.remove('visible');
  answerBody.innerHTML = '';
  resetAllNodes();
  statRewrites.textContent  = '—';
  statGens.textContent      = '—';
  statWebSearch.textContent = '—';
  lastGeneration = '';
}

/* ── API key status ── */
function updateKeyStatus() {
  const val = apiKeyInput.value.trim();
  if (val.startsWith('gsk_') && val.length > 20) {
    keyStatus.textContent = '✓ Groq key ready';
    keyStatus.className   = 'key-status ok';
  } else if (val === '') {
    keyStatus.textContent = 'Using GROQ_API_KEY env var';
    keyStatus.className   = 'key-status';
  } else {
    keyStatus.textContent = '⚠ Invalid format (expect gsk_...)';
    keyStatus.className   = 'key-status missing';
  }
}

apiKeyInput.addEventListener('input', updateKeyStatus);
updateKeyStatus();

/* ── Auto-resize textarea ── */
questionInput.addEventListener('input', () => {
  questionInput.style.height = 'auto';
  questionInput.style.height = Math.min(questionInput.scrollHeight, 160) + 'px';
});

questionInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    submitQuery();
  }
});

/* ── Example chip clicks ── */
document.querySelectorAll('.example-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    questionInput.value = chip.dataset.query;
    questionInput.dispatchEvent(new Event('input'));
    questionInput.focus();
  });
});

/* ── Copy button ── */
copyBtn.addEventListener('click', async () => {
  if (!lastGeneration) return;
  await navigator.clipboard.writeText(lastGeneration).catch(() => {});
  copyBtn.textContent = '✓ Copied!';
  setTimeout(() => { copyBtn.innerHTML = '📋 Copy'; }, 2000);
});

/* ── Send button ── */
sendBtn.addEventListener('click', submitQuery);

/* ── SSE event handlers ── */
const EVENT_HANDLERS = {
  node_transform_query(data) {
    setNodeState('transform_query', 'running');
    setTimeout(() => setNodeState('transform_query', 'done'), 400);
    addStep('transform', '🔄 Query Transformed',
      `Original: <code>${escHtml(data.original)}</code><br>
       Rewritten: <code>${escHtml(data.rewritten)}</code>`
    );
  },

  node_retrieve(data) {
    setNodeState('retrieve', 'running');
    setTimeout(() => setNodeState('retrieve', 'done'), 400);
    addStep('retrieve', `📚 Retrieved ${data.doc_count} Candidate Document${data.doc_count !== 1 ? 's' : ''}`,
      docChipsHTML(data.documents, 'keep')
    );
  },

  node_grade_documents(data) {
    setNodeState('grade_documents', 'running');
    setTimeout(() => setNodeState('grade_documents', 'done'), 400);
    const kept   = data.documents || [];
    const detail = data.web_search_needed
      ? `<span style="color:#fbbf24">⚠ No relevant docs — falling back to web search</span>`
      : `${kept.length} document${kept.length !== 1 ? 's' : ''} passed grading:<br>${docChipsHTML(kept, 'keep')}`;
    addStep('grade', '🎯 Documents Graded', detail);
  },

  node_web_search(data) {
    setNodeState('web_search', 'running');
    setTimeout(() => setNodeState('web_search', 'done'), 400);
    addStep('web', '🌐 Web Search Fallback',
      `Fetched ${data.doc_count} result(s):<br>${docChipsHTML(data.documents, 'web')}`
    );
  },

  node_generate(data) {
    setNodeState('generate', 'running');
    setTimeout(() => setNodeState('generate', 'done'), 400);
    addStep('generate', `✍️ Generated Answer (attempt ${data.generation_count})`,
      `${data.generation.length} characters synthesized`
    );
    lastGeneration = data.generation;
  },

  node_finalize_best_effort(data) {
    setNodeState('finalize_best_effort', 'running');
    setTimeout(() => setNodeState('finalize_best_effort', 'done'), 400);
    addStep('finalize', '⚠️ Best-Effort Finalized',
      'Retry budget exhausted — answer marked as provisional.'
    );
    lastGeneration = data.generation;
  },

  done(data) {
    // Stats
    statRewrites.textContent  = data.transform_count  ?? '—';
    statGens.textContent      = data.generation_count ?? '—';
    statWebSearch.textContent = data.used_web_search  ? 'Yes' : 'No';

    // Final generation from this event (most authoritative)
    if (data.generation) lastGeneration = data.generation;

    // Detect provisional answer (finalize_best_effort appends a caveat)
    const isProvisional = lastGeneration.includes('treat it as provisional');

    // Render the answer
    showAnswer(lastGeneration, data.used_web_search, isProvisional);

    addStep('done', '✅ Pipeline Complete', isProvisional
      ? 'Answer could not be fully verified — marked as provisional.'
      : 'Answer verified and ready.');
    setLoading(false);
  },

  error(data) {
    addStep('error', '❌ Error', escHtml(data.message || 'Unknown error'));
    NODE_IDS.forEach(id => {
      if (nodeEls[id].classList.contains('running')) setNodeState(id, 'error');
    });
    setLoading(false);
  },
};

function showAnswer(text, usedWebSearch, provisional) {
  if (!text) return;
  answerCard.classList.add('visible');

  // Determine badge
  if (provisional) {
    answerBadge.className = 'answer-badge provisional';
    answerBadge.innerHTML = '⚠ Provisional';
  } else {
    answerBadge.className = 'answer-badge verified';
    answerBadge.innerHTML = '✓ Verified Answer';
  }

  const webBadge = document.getElementById('webBadge');
  if (usedWebSearch) {
    webBadge.style.display = 'flex';
  } else {
    webBadge.style.display = 'none';
  }

  // Parse citations like [kb-1], [web-1] into badge spans
  const cited = text.replace(/\[(kb-\d+|web-\d+)\]/g, (_, id) =>
    `<span class="citation">${id}</span>`
  );

  // Render markdown
  if (window.marked) {
    answerBody.innerHTML = window.marked.parse(cited, { breaks: true });
  } else {
    // fallback: simple newline → <br>
    answerBody.innerHTML = cited.replace(/\n/g, '<br>');
  }

  answerCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ── Main submit ── */
async function submitQuery() {
  const question = questionInput.value.trim();
  if (!question || isRunning) return;

  // Cancel any existing SSE
  if (activeSSE) { activeSSE.abort(); activeSSE = null; }

  resetUI();
  setLoading(true);

  const apiKey = apiKeyInput.value.trim() || null;

  try {
    const controller = new AbortController();
    activeSSE = controller;

    const response = await fetch('/api/query', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ question, api_key: apiKey }),
      signal:  controller.signal,
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(err.detail || `HTTP ${response.status}`);
    }

    const reader  = response.body.getReader();
    const decoder = new TextDecoder();
    let   buffer  = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // SSE messages are separated by double-newlines
      const parts = buffer.split('\n\n');
      buffer = parts.pop(); // keep incomplete trailing chunk

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data:')) continue;
        try {
          const data = JSON.parse(line.slice(5).trim());
          const handler = EVENT_HANDLERS[data.type];
          if (handler) handler(data);
        } catch { /* malformed event — skip */ }
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      addStep('error', '❌ Connection Error', escHtml(err.message));
    }
    setLoading(false);
  } finally {
    activeSSE = null;
  }
}
