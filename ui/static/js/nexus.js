/**
 * NEXUS AI — Frontend Controller
 * Pure logic. No decoration. All functionality intact.
 */

const NexusApp = {
    isProcessing: false,
    messageCount: 0,
    statsInterval: null,

    init() {
        this.setupEventListeners();
        this.setWelcomeTime();
        this.loadStats();
        this.startStatsPolling();
        this.autoResizeTextarea();
    },

    setupEventListeners() {
        const sendBtn = document.getElementById('sendBtn');
        if (sendBtn) sendBtn.addEventListener('click', () => this.sendQuery());

        const input = document.getElementById('queryInput');
        if (input) {
            input.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    this.sendQuery();
                }
            });
            input.addEventListener('input', () => this.autoResizeTextarea());
        }

        const newChatBtn = document.getElementById('btnNewChat');
        if (newChatBtn) newChatBtn.addEventListener('click', () => this.newChat());

        const statsBtn = document.getElementById('btnStats');
        if (statsBtn) statsBtn.addEventListener('click', () => this.showStatsModal());

        const memoryBtn = document.getElementById('btnMemory');
        if (memoryBtn) memoryBtn.addEventListener('click', (e) => { e.preventDefault(); this.showMemoryModal(); });

        const menuToggle = document.getElementById('menuToggle');
        if (menuToggle) menuToggle.addEventListener('click', () => {
            document.getElementById('sidebar').classList.toggle('open');
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') this.closeModal();
        });
    },

    // ── QUERY ────────────────────────────────────────

    async sendQuery() {
        const input = document.getElementById('queryInput');
        const query = input.value.trim();
        if (!query || this.isProcessing) return;

        input.value = '';
        this.autoResizeTextarea();
        this.addUserMessage(query);
        this.showTyping();
        this.isProcessing = true;
        this.setStatus('Processing...');
        document.getElementById('sendBtn').disabled = true;

        const startTime = Date.now();

        try {
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query })
            });

            const data = await response.json();
            const elapsed = Date.now() - startTime;
            this.hideTyping();
            this.addNexusMessage(data, elapsed);

            const timeEl = document.getElementById('responseTime');
            if (timeEl) timeEl.textContent = `${data.time_ms || elapsed}ms`;

        } catch (error) {
            this.hideTyping();
            this.addNexusMessage({
                response: 'Connection error. Is the NEXUS server running?',
                type: 'error',
                confidence: 0,
                time_ms: Date.now() - startTime
            });
        }

        this.isProcessing = false;
        this.setStatus('Ready');
        document.getElementById('sendBtn').disabled = false;
        input.focus();
    },

    // ── MESSAGES ─────────────────────────────────────

    addUserMessage(content) {
        const container = document.getElementById('chatMessages');
        if (!container) return;
        this.messageCount++;
        const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const div = document.createElement('div');
        div.className = 'message user-message';
        div.innerHTML = `
            <div class="message-avatar">You</div>
            <div class="message-content">
                <div class="message-body">${this.escapeHtml(content)}</div>
            </div>`;
        container.appendChild(div);
        this.scrollToBottom();
    },

    addNexusMessage(data, elapsedMs) {
        const container = document.getElementById('chatMessages');
        if (!container) return;
        this.messageCount++;
        const msgId = this.messageCount;
        const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

        const content = data.response || 'No response generated.';
        const confidence = data.confidence || 0;
        const timeMs = data.time_ms || elapsedMs || 0;
        const hasProof = data.proof && data.proof.steps && data.proof.steps.length > 0;
        const learned = data.learned;
        const offerLearn = data.offer_learn === true;
        const whyLine = (data.why_line || '').trim();
        const primarySource = (data.primary_source || '').trim();
        const trustLabel = (data.trust_label || '').trim();
        const trustIcon = data.trust_icon || '';
        const suggestFollowup = (data.suggest_followup || '').trim();
        const isWelcome = data.type === 'greeting';
        const skipFooter = ['greeting', 'gratitude', 'farewell', 'help', 'error'].includes(data.type);
        const subject = (data.metadata && data.metadata.parsed_subject) || '';

        // Confidence class
        let confClass = 'confidence-low';
        if (confidence >= 0.8) confClass = 'confidence-high';
        else if (confidence >= 0.5) confClass = 'confidence-medium';

        // Footer badges
        let footerHtml = '';
        if (!skipFooter) {
            let badges = [];
            badges.push(`<span class="confidence-badge ${confClass}">${(confidence * 100).toFixed(0)}% conf</span>`);
            if (trustLabel) badges.push(`<span class="trust-badge">${this.escapeHtml(trustLabel)}</span>`);
            if (learned) badges.push(`<span class="new-knowledge-badge">Learned</span>`);
            if (hasProof) badges.push(`<span class="proof-link" onclick="NexusApp.toggleProof(${msgId})">Reasoning</span>`);
            if (data.llm_formatted) badges.push(`<span class="llm-badge" title="Response formatted by LLM">LLM</span>`);
            badges.push(`<span class="response-time-badge">${timeMs.toFixed(0)}ms</span>`);
            if (subject && ['knowledge_bundle', 'factual'].includes(data.type)) {
                badges.push(`<span class="correct-fact-link" onclick="NexusApp.showCorrectFactModal('${this.escapeHtml(subject)}', ${msgId})">Correct fact</span>`);
            }
            footerHtml = `<div class="message-footer">${badges.join('')}</div>`;
        }

        // Citation
        let citationHtml = '';
        if (primarySource && ['knowledge_bundle', 'factual'].includes(data.type)) {
            const srcDisplay = primarySource
                .replace('wikipedia_continuous', 'Wikipedia')
                .replace('wikipedia_targeted', 'Wikipedia')
                .replace('wikipedia:', '');
            const wikiUrl = subject
                ? `https://en.wikipedia.org/wiki/${encodeURIComponent(subject.replace(/ /g, '_'))}`
                : '#';
            citationHtml = `<div class="inline-citation">
                <a class="citation-link" href="${wikiUrl}" target="_blank" rel="noopener">
                    Source: ${this.escapeHtml(srcDisplay || subject)}
                </a>
                <span class="citation-verified">Verified</span>
            </div>`;
        }

        // Why line
        let metaHtml = '';
        if (whyLine) metaHtml += `<div class="message-why">${this.escapeHtml(whyLine)}</div>`;

        // Action chips
        let actionChips = '';
        if (offerLearn) {
            actionChips = `<div class="action-chips">
                <button type="button" class="chip-btn chip-yes" onclick="NexusApp.sendQueryWithText('yes')">Yes, look it up</button>
                <button type="button" class="chip-btn chip-no" onclick="NexusApp.sendQueryWithText('no')">No</button>
            </div>`;
        } else if (suggestFollowup) {
            const safe = suggestFollowup.replace(/"/g, '&quot;');
            actionChips = `<div class="action-chips"><button type="button" class="chip-btn" onclick="NexusApp.sendQueryWithText('${safe}')">${this.escapeHtml(suggestFollowup)}</button></div>`;
        }

        // Proof panel
        let proofHtml = '';
        if (hasProof) {
            const steps = data.proof.steps || [];
            const stepsHtml = steps.slice(0, 8).map((step, i) => {
                const desc = step.description || step.fact || step.text || JSON.stringify(step);
                return `<div class="proof-step"><span class="proof-step-num">${i + 1}.</span><span class="proof-step-text">${this.escapeHtml(String(desc))}</span></div>`;
            }).join('');
            const sources = data.proof.sources || [];
            const sourceLine = sources.length
                ? `<div class="proof-source">Sources: ${sources.slice(0, 3).map(s => this.escapeHtml(s)).join(', ')}</div>`
                : '';
            proofHtml = `<div class="proof-panel" id="proof-${msgId}" style="display:none">
                <div class="proof-header" onclick="NexusApp.toggleProof(${msgId})">Reasoning Chain <span>&#9650;</span></div>
                <div class="proof-body">${stepsHtml}${sourceLine}</div>
            </div>`;
        }

        const div = document.createElement('div');
        div.className = `message nexus-message${isWelcome ? ' welcome-message' : ''}`;
        div.id = `msg-${msgId}`;
        div.innerHTML = `
            <div class="message-avatar">NX</div>
            <div class="message-content">
                <div class="message-header">
                    <span class="message-sender">Nexus AI</span>
                    <span class="message-time">${now}</span>
                </div>
                <div class="message-body">${this.formatResponse(content)}</div>
                ${citationHtml}
                ${metaHtml}
                ${actionChips}
                ${proofHtml}
                ${footerHtml}
            </div>`;

        if (data.grounding) div.dataset.grounding = JSON.stringify(data.grounding);

        container.appendChild(div);
        this.scrollToBottom();
    },

    // ── FACT CORRECTION ───────────────────────────────

    showCorrectFactModal(subject, msgId) {
        const existing = document.getElementById('correctFactModal');
        if (existing) existing.remove();

        const modal = document.createElement('div');
        modal.id = 'correctFactModal';
        modal.className = 'modal-overlay';
        modal.onclick = (e) => { if (e.target === modal) modal.remove(); };
        modal.innerHTML = `
            <div class="modal-container">
                <div class="modal-header">
                    <span class="modal-title">Correct a Fact</span>
                    <button class="modal-close" onclick="document.getElementById('correctFactModal').remove()">&#215;</button>
                </div>
                <div class="modal-body">
                    <p style="color:var(--t1);margin-bottom:16px;font-size:12px;line-height:1.6">
                        Correct wrong information about <strong style="color:var(--t0)">${this.escapeHtml(subject)}</strong>.
                        Your correction updates the knowledge graph permanently.
                    </p>
                    <div style="display:flex;flex-direction:column;gap:10px">
                        <div>
                            <div class="section-label">Relation / Property</div>
                            <input id="cf-relation" placeholder="e.g. founded_by, located_in, invented_by"
                                style="width:100%;padding:9px 12px;background:var(--s0);border:1px solid var(--d1);color:var(--t0);font-family:var(--f-mono);font-size:12px;outline:none;letter-spacing:.02em">
                        </div>
                        <div>
                            <div class="section-label">Wrong value (optional)</div>
                            <input id="cf-old" placeholder="Current wrong value"
                                style="width:100%;padding:9px 12px;background:var(--s0);border:1px solid var(--d1);color:var(--t0);font-family:var(--f-mono);font-size:12px;outline:none;letter-spacing:.02em">
                        </div>
                        <div>
                            <div class="section-label">Correct value *</div>
                            <input id="cf-new" placeholder="The correct value"
                                style="width:100%;padding:9px 12px;background:var(--s0);border:1px solid var(--d1);color:var(--t0);font-family:var(--f-mono);font-size:12px;outline:none;letter-spacing:.02em">
                        </div>
                    </div>
                    <div id="cf-status" style="margin-top:10px;font-size:11px;font-family:var(--f-mono)"></div>
                    <div style="display:flex;gap:8px;margin-top:18px;justify-content:flex-end">
                        <button onclick="document.getElementById('correctFactModal').remove()"
                            class="btn-icon">Cancel</button>
                        <button onclick="NexusApp.submitCorrection('${this.escapeHtml(subject)}')"
                            style="padding:7px 18px;background:var(--t0);color:var(--s0);border:none;cursor:pointer;font-family:var(--f-mono);font-size:11px;letter-spacing:.08em;text-transform:uppercase;font-weight:600">
                            Submit
                        </button>
                    </div>
                </div>
            </div>`;
        document.body.appendChild(modal);
        document.getElementById('cf-new').focus();
    },

    async submitCorrection(subject) {
        const relation = (document.getElementById('cf-relation')?.value || '').trim();
        const oldVal = (document.getElementById('cf-old')?.value || '').trim();
        const newVal = (document.getElementById('cf-new')?.value || '').trim();
        const status = document.getElementById('cf-status');

        if (!newVal) {
            if (status) status.innerHTML = `<span style="color:var(--err)">Please enter the correct value.</span>`;
            return;
        }

        if (status) status.innerHTML = `<span style="color:var(--t2)">Submitting...</span>`;

        try {
            const resp = await fetch('/api/knowledge/correct', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ subject, relation: relation || 'related_to', old_value: oldVal, new_value: newVal })
            });
            const data = await resp.json();
            if (data.status === 'corrected') {
                if (status) status.innerHTML = `<span style="color:var(--ok)">Correction saved.</span>`;
                setTimeout(() => document.getElementById('correctFactModal')?.remove(), 1800);
            } else {
                if (status) status.innerHTML = `<span style="color:var(--err)">Error: ${data.error || 'Failed to save'}</span>`;
            }
        } catch (e) {
            if (status) status.innerHTML = `<span style="color:var(--err)">Network error: ${e.message}</span>`;
        }
    },

    // ── MEMORY MODAL ──────────────────────────────────

    async showMemoryModal() {
        const existing = document.getElementById('memoryModal');
        if (existing) existing.remove();

        const modal = document.createElement('div');
        modal.id = 'memoryModal';
        modal.className = 'modal-overlay';
        modal.onclick = (e) => { if (e.target === modal) modal.remove(); };
        modal.innerHTML = `
            <div class="modal-container">
                <div class="modal-header">
                    <span class="modal-title">Memory</span>
                    <button class="modal-close" onclick="document.getElementById('memoryModal').remove()">&#215;</button>
                </div>
                <div class="modal-body">
                    <div style="display:flex;gap:0;margin-bottom:14px">
                        <input id="mem-search" placeholder="Search past conversations..."
                            style="flex:1;padding:9px 12px;background:var(--s0);border:1px solid var(--d1);border-right:none;color:var(--t0);font-family:var(--f-mono);font-size:12px;outline:none">
                        <button onclick="NexusApp.searchMemory()"
                            style="padding:9px 16px;background:var(--t0);color:var(--s0);border:none;cursor:pointer;font-family:var(--f-mono);font-size:10px;letter-spacing:.08em;text-transform:uppercase;font-weight:600">
                            Search
                        </button>
                    </div>
                    <div id="mem-results" style="max-height:420px;overflow-y:auto">
                        <div style="color:var(--t2);text-align:center;padding:24px;font-size:11px;font-family:var(--f-mono)">Loading sessions...</div>
                    </div>
                </div>
            </div>`;
        document.body.appendChild(modal);
        document.getElementById('mem-search').addEventListener('keydown', e => {
            if (e.key === 'Enter') NexusApp.searchMemory();
        });
        this.loadMemorySessions();
    },

    async loadMemorySessions() {
        const container = document.getElementById('mem-results');
        if (!container) return;
        try {
            const resp = await fetch('/api/memory/sessions?limit=15');
            const data = await resp.json();
            const sessions = data.sessions || [];
            if (!sessions.length) {
                container.innerHTML = '<div style="color:var(--t2);text-align:center;padding:24px;font-size:11px;font-family:var(--f-mono)">No past sessions.</div>';
                return;
            }
            container.innerHTML = sessions.map(s => {
                const date = new Date(s.started_at).toLocaleString();
                return `<div style="padding:10px 12px;border-bottom:1px solid var(--d0);cursor:pointer;transition:background .12s"
                    onclick="NexusApp.loadSessionMessages('${s.id}')"
                    onmouseover="this.style.background='var(--s2)'"
                    onmouseout="this.style.background='transparent'">
                    <div style="font-size:12px;color:var(--t0);font-family:var(--f-mono)">${date}</div>
                    <div style="font-size:10px;color:var(--t2);margin-top:2px;font-family:var(--f-mono);letter-spacing:.04em">${s.turn_count} messages</div>
                </div>`;
            }).join('');
        } catch (e) {
            container.innerHTML = `<div style="color:var(--err);font-size:11px;padding:16px;font-family:var(--f-mono)">Error: ${e.message}</div>`;
        }
    },

    async searchMemory() {
        const q = document.getElementById('mem-search')?.value?.trim();
        const container = document.getElementById('mem-results');
        if (!container || !q) return;
        try {
            const resp = await fetch(`/api/memory/search?q=${encodeURIComponent(q)}&limit=20`);
            const data = await resp.json();
            const results = data.results || [];
            if (!results.length) {
                container.innerHTML = `<div style="color:var(--t2);text-align:center;padding:24px;font-size:11px;font-family:var(--f-mono)">No results for "${this.escapeHtml(q)}"</div>`;
                return;
            }
            container.innerHTML = results.map(r => {
                const date = new Date(r.timestamp).toLocaleString();
                return `<div style="padding:10px 12px;border-bottom:1px solid var(--d0)">
                    <div style="font-size:10px;color:var(--t2);font-family:var(--f-mono);letter-spacing:.04em">${date} · ${r.role}</div>
                    <div style="color:var(--t1);margin-top:4px;font-size:12px;font-family:var(--f-mono)">${this.escapeHtml(r.content.slice(0, 200))}${r.content.length > 200 ? '…' : ''}</div>
                    ${r.topic ? `<div style="font-size:10px;color:var(--t2);margin-top:3px;font-family:var(--f-mono);letter-spacing:.04em">Topic: ${this.escapeHtml(r.topic)}</div>` : ''}
                </div>`;
            }).join('');
        } catch (e) {
            container.innerHTML = `<div style="color:var(--err);font-size:11px;padding:16px;font-family:var(--f-mono)">Error: ${e.message}</div>`;
        }
    },

    async loadSessionMessages(sessionId) {
        const container = document.getElementById('mem-results');
        if (!container) return;
        try {
            const resp = await fetch(`/api/memory/messages?session_id=${sessionId}&limit=50`);
            const data = await resp.json();
            const msgs = data.messages || [];
            container.innerHTML = `
                <button onclick="NexusApp.loadMemorySessions()"
                    class="btn-icon" style="margin-bottom:12px">&#8592; Sessions</button>` +
                msgs.map(m => {
                    const date = new Date(m.timestamp).toLocaleString();
                    return `<div style="padding:10px 12px;border-bottom:1px solid var(--d0)">
                        <div style="font-size:10px;color:var(--t2);font-family:var(--f-mono);letter-spacing:.04em">${date} · ${m.role}</div>
                        <div style="color:var(--t1);margin-top:4px;font-size:12px;font-family:var(--f-mono)">${this.escapeHtml(m.content.slice(0, 300))}${m.content.length > 300 ? '…' : ''}</div>
                    </div>`;
                }).join('');
        } catch (e) {
            container.innerHTML = `<div style="color:var(--err);font-size:11px;padding:16px;font-family:var(--f-mono)">Error: ${e.message}</div>`;
        }
    },

    // ── PROOF / HELPERS ───────────────────────────────

    toggleProof(msgId) {
        const panel = document.getElementById(`proof-${msgId}`);
        if (!panel) return;
        const isHidden = panel.style.display === 'none';
        panel.style.display = isHidden ? 'block' : 'none';
        const link = document.querySelector(`#msg-${msgId} .proof-link`);
        if (link) link.textContent = isHidden ? 'Hide reasoning' : 'Reasoning';
    },

    sendQueryWithText(text) {
        const input = document.getElementById('queryInput');
        if (!input) return;
        input.value = text;
        this.sendQuery();
    },

    formatResponse(text) {
        if (!text) return '';

        let html = this.escapeHtml(text)
            .replace(/^### (.+)$/gm, '<h4>$1</h4>')
            .replace(/^## (.+)$/gm, '<h3>$1</h3>')
            .replace(/^# (.+)$/gm, '<h2>$1</h2>')
            .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
            .replace(/_(.+?)_/g, '<em>$1</em>')
            .replace(/`(.+?)`/g, '<code>$1</code>')
            .replace(/^[•\-\*] (.+)$/gm, '<li>$1</li>')
            .replace(/^\d+\. (.+)$/gm, '<li>$1</li>')
            .replace(/^---$/gm, '<hr>')
            .replace(/\n\n/g, '</p><p>')
            .replace(/\n/g, '<br>');

        html = html.replace(/(<li>.*?<\/li>)+/gs, '<ul>$&</ul>');

        if (!html.match(/^<(?:h[1-4]|ul|p|hr|div)/)) {
            html = '<p>' + html + '</p>';
        }

        return html;
    },

    escapeHtml(text) {
        if (typeof text !== 'string') return String(text || '');
        return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    },

    // ── TYPING ───────────────────────────────────────

    showTyping() {
        const container = document.getElementById('chatMessages');
        if (!container) return;
        const typing = document.createElement('div');
        typing.className = 'message nexus-message';
        typing.id = 'typingIndicator';
        typing.innerHTML = `
            <div class="message-avatar">NX</div>
            <div class="message-content">
                <div class="typing-indicator"><span></span><span></span><span></span></div>
            </div>`;
        container.appendChild(typing);
        this.scrollToBottom();
    },

    hideTyping() {
        const typing = document.getElementById('typingIndicator');
        if (typing) typing.remove();
    },

    // ── STATS ────────────────────────────────────────

    async loadStats() {
        try {
            const response = await fetch('/api/stats');
            const data = await response.json();
            this.updateSidebarStats(data);
        } catch (e) { /* server not ready */ }
    },

    updateSidebarStats(data) {
        const graph = data.graph || {};
        const learning = data.learning || {};

        const el = (id, val) => {
            const e = document.getElementById(id);
            if (e && val !== undefined) e.textContent = val;
        };

        el('statConcepts', (graph.total_nodes || 0).toLocaleString());
        el('statFacts', (graph.total_edges || 0).toLocaleString());

        const wikiStats = learning.wikipedia || {};
        const isActive = !!wikiStats.articles_fetched || Object.keys(learning).length > 0;
        const learnEl = document.getElementById('statLearning');
        if (learnEl) {
            if (isActive) {
                learnEl.className = 'stat-value active-indicator';
                learnEl.textContent = 'Active';
            } else {
                learnEl.className = 'stat-value';
                learnEl.style.color = 'var(--t2)';
                learnEl.textContent = 'Idle';
            }
        }
    },

    startStatsPolling() {
        this.statsInterval = setInterval(() => this.loadStats(), 5000);
    },

    async showStatsModal() {
        try {
            const response = await fetch('/api/stats');
            const data = await response.json();
            this.renderStatsModal(data);
        } catch (e) {
            this.renderStatsModal({});
        }
    },

    renderStatsModal(data) {
        const graph = data.graph || {};
        const learning = data.learning || {};
        const engine = data.engine || {};
        const wiki = learning.wikipedia || {};

        const modal = document.createElement('div');
        modal.className = 'modal-overlay';
        modal.id = 'statsModal';
        modal.onclick = (e) => { if (e.target === modal) this.closeModal(); };
        modal.innerHTML = `
            <div class="modal">
                <div class="modal-header">
                    <span class="modal-title">System Stats</span>
                    <button class="modal-close" onclick="NexusApp.closeModal()">&#215;</button>
                </div>
                <div class="modal-body">
                    <div class="stat-grid">
                        <div class="stat-card">
                            <div class="stat-card-label">Concepts</div>
                            <div class="stat-card-value">${(graph.total_nodes || 0).toLocaleString()}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-card-label">Facts</div>
                            <div class="stat-card-value">${(graph.total_edges || 0).toLocaleString()}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-card-label">Queries</div>
                            <div class="stat-card-value">${(engine.queries_processed || 0).toLocaleString()}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-card-label">Articles</div>
                            <div class="stat-card-value">${(wiki.articles_fetched || 0).toLocaleString()}</div>
                        </div>
                    </div>
                    <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--d0)">
                        <p style="font-size:10px;color:var(--t2);font-family:var(--f-mono);letter-spacing:.04em;line-height:1.6">
                            Local &amp; Private — All computation runs on your machine. No queries sent to the cloud.
                        </p>
                        <div class="confidence-legend" style="margin-top:12px">
                            <div class="legend-item"><div class="legend-dot high"></div>High &ge;80%</div>
                            <div class="legend-item"><div class="legend-dot medium"></div>Med 50-79%</div>
                            <div class="legend-item"><div class="legend-dot low"></div>Low &lt;50%</div>
                        </div>
                    </div>
                </div>
            </div>`;
        document.body.appendChild(modal);
    },

    closeModal() {
        const modal = document.getElementById('statsModal');
        if (modal) modal.remove();
    },

    // ── UI HELPERS ────────────────────────────────────

    setWelcomeTime() {
        const el = document.getElementById('welcomeTime');
        if (el) el.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    },

    setStatus(text) {
        const el = document.getElementById('statusText');
        if (el) el.textContent = text;
    },

    scrollToBottom() {
        const c = document.getElementById('chatMessages');
        if (c) c.scrollTop = c.scrollHeight;
    },

    autoResizeTextarea() {
        const el = document.getElementById('queryInput');
        if (!el) return;
        el.style.height = 'auto';
        el.style.height = Math.min(el.scrollHeight, 140) + 'px';
    },

    newChat() {
        const container = document.getElementById('chatMessages');
        if (!container) return;
        container.innerHTML = '';
        this.messageCount = 0;
        this.addNexusMessage({
            response: 'New session started. What would you like to know?',
            type: 'greeting',
            confidence: 1.0,
            time_ms: 0
        });
    }
};

// Global for inline onclick handlers
function askQuestion(q) {
    const input = document.getElementById('queryInput');
    if (input) {
        input.value = q;
        NexusApp.sendQuery();
    }
}

document.addEventListener('DOMContentLoaded', () => NexusApp.init());