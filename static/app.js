// DOM Elements
const searchForm = document.getElementById("searchForm");
const searchInput = document.getElementById("searchInput");
const clearButton = document.getElementById("clearButton");
const heroSection = document.getElementById("heroSection");
const searchLayout = document.getElementById("searchLayout");

// Results Panel Elements
const tfidfMeta = document.getElementById("tfidfMeta");
const tfidfResultsList = document.getElementById("tfidfResultsList");
const cbowMeta = document.getElementById("cbowMeta");
const cbowResultsList = document.getElementById("cbowResultsList");
const sgMeta = document.getElementById("sgMeta");
const sgResultsList = document.getElementById("sgResultsList");

// Analysis Panel Elements
const queryDetailsList = document.getElementById("queryDetailsList");
const documentsList = document.getElementById("documentsList");

// Explorer Elements
const explorerForm = document.getElementById("explorerForm");
const explorerInput = document.getElementById("explorerInput");
const explorerResults = document.getElementById("explorerResults");
const cbowVocabStatus = document.getElementById("cbowVocabStatus");
const sgVocabStatus = document.getElementById("sgVocabStatus");
const cbowSimilarityList = document.getElementById("cbowSimilarityList");
const sgSimilarityList = document.getElementById("sgSimilarityList");

const dashboardTotalQueries = document.getElementById("dashboardTotalQueries");
const dashboardTotalResults = document.getElementById("dashboardTotalResults");
const dashboardRelevantCount = document.getElementById("dashboardRelevantCount");
const dashboardTopTechnique = document.getElementById("dashboardTopTechnique");
const dashboardCurrentQueryState = document.getElementById("dashboardCurrentQueryState");
const dashboardCurrentSummary = document.getElementById("dashboardCurrentSummary");
const dashboardHistoryList = document.getElementById("dashboardHistoryList");

const defaultQuery = (window.APP_CONFIG && window.APP_CONFIG.defaultQuery) || "";
const LABEL_STORAGE_KEY = "stki_result_labels_v1";
const QUERY_HISTORY_STORAGE_KEY = "stki_query_history_v1";

let searchTimer = null;
let activeRequest = null;
let currentHighlightTerms = [];
let lastIssuedQuery = null;
let lastCompletedQuery = null;
let currentQueryContext = "";
let resultLabels = loadResultLabels();
let queryHistory = loadQueryHistory();
let lastRenderedPayload = null;

const SEARCH_DEBOUNCE_MS = 320;
const MIN_QUERY_LENGTH = 2;

function loadResultLabels() {
    try {
        const rawValue = window.localStorage.getItem(LABEL_STORAGE_KEY);
        const parsed = rawValue ? JSON.parse(rawValue) : {};
        const normalized = {};

        Object.entries(parsed).forEach(([key, value]) => {
            const parts = key.split("::");
            if (parts.length !== 3) {
                return;
            }

            const normalizedKey = [
                normalizeLabelQuery(parts[0]),
                normalizeTechniqueKey(parts[1]),
                String(parts[2] || "unknown"),
            ].join("::");

            normalized[normalizedKey] = value;
        });

        if (Object.keys(normalized).length !== Object.keys(parsed).length) {
            window.localStorage.setItem(LABEL_STORAGE_KEY, JSON.stringify(normalized));
        }

        return normalized;
    } catch (error) {
        console.warn("Failed to load result labels:", error);
        return {};
    }
}

function saveResultLabels() {
    try {
        window.localStorage.setItem(LABEL_STORAGE_KEY, JSON.stringify(resultLabels));
    } catch (error) {
        console.warn("Failed to save result labels:", error);
    }
}

function loadQueryHistory() {
    try {
        const rawValue = window.localStorage.getItem(QUERY_HISTORY_STORAGE_KEY);
        return rawValue ? JSON.parse(rawValue) : [];
    } catch (error) {
        console.warn("Failed to load query history:", error);
        return [];
    }
}

function saveQueryHistory() {
    try {
        window.localStorage.setItem(QUERY_HISTORY_STORAGE_KEY, JSON.stringify(queryHistory));
    } catch (error) {
        console.warn("Failed to save query history:", error);
    }
}

function normalizeLabelQuery(query) {
    return String(query || "").trim().toLowerCase();
}

function normalizeTechniqueKey(technique) {
    const value = String(technique || "").trim().toLowerCase();

    if (value === "tf-idf" || value === "tfidf") {
        return "tfidf";
    }

    if (value === "word2vec (cbow)" || value === "cbow") {
        return "cbow";
    }

    if (value === "word2vec (skip-gram)" || value === "skip-gram" || value === "skipgram") {
        return "skipgram";
    }

    return value.replace(/\s+/g, "-");
}

function getLabelKey(query, technique, docId) {
    return [normalizeLabelQuery(query), normalizeTechniqueKey(technique), docId || "unknown"].join("::");
}

function getResultLabel(query, technique, docId) {
    return resultLabels[getLabelKey(query, technique, docId)] || "";
}

function getLabelClass(label) {
    if (!label) {
        return "is-empty";
    }

    return `is-${String(label).trim().toLowerCase().replace(/\s+/g, "-")}`;
}

function setResultLabel(query, technique, docId, label) {
    const key = getLabelKey(query, technique, docId);

    if (!label) {
        delete resultLabels[key];
    } else {
        resultLabels[key] = label;
    }

    saveResultLabels();
}

function formatTimestamp(value) {
    if (!value) {
        return "-";
    }

    try {
        return new Date(value).toLocaleString("id-ID", {
            dateStyle: "short",
            timeStyle: "short",
        });
    } catch (error) {
        return "-";
    }
}

function techniqueLabel(technique) {
    return {
        tfidf: "TF-IDF",
        cbow: "CBOW",
        skipgram: "Skip-gram",
    }[technique] || technique;
}

function techniqueKeyFromColumn(columnName) {
    return normalizeTechniqueKey(columnName);
}

function summarizeTechniqueResultCount(entry) {
    const resultCounts = entry.result_counts || {};
    return ["tfidf", "w2v_cbow", "w2v_skipgram"]
        .map((technique) => `${techniqueLabel(technique === "w2v_cbow" ? "cbow" : technique === "w2v_skipgram" ? "skipgram" : technique)}: ${resultCounts[technique] || 0}`)
        .join(" | ");
}

function recordQueryHistory(payload) {
    const query = String(payload?.query || "").trim();
    if (!query) {
        return;
    }

    const historyEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        query,
        recordedAt: new Date().toISOString(),
        totalDocuments: payload.total_documents || 0,
        result_counts: payload.result_count || {},
        results: {
            tfidf: (payload.results?.tfidf || []).map((result) => ({
                doc_id: result.doc_id,
                title: result.title,
                score: result.score,
            })),
            w2v_cbow: (payload.results?.w2v_cbow || []).map((result) => ({
                doc_id: result.doc_id,
                title: result.title,
                score: result.score,
            })),
            w2v_skipgram: (payload.results?.w2v_skipgram || []).map((result) => ({
                doc_id: result.doc_id,
                title: result.title,
                score: result.score,
            })),
        },
    };

    queryHistory = [historyEntry, ...queryHistory].slice(0, 50);
    saveQueryHistory();
}

function getTechniqueStatsForResults(query, resultsByTechnique) {
    const stats = {
        tfidf: { relevant: 0, notRelevant: 0, labeled: 0, total: (resultsByTechnique.tfidf || []).length },
        cbow: { relevant: 0, notRelevant: 0, labeled: 0, total: (resultsByTechnique.w2v_cbow || []).length },
        skipgram: { relevant: 0, notRelevant: 0, labeled: 0, total: (resultsByTechnique.w2v_skipgram || []).length },
    };

    [
        ["tfidf", resultsByTechnique.tfidf || []],
        ["cbow", resultsByTechnique.w2v_cbow || []],
        ["skipgram", resultsByTechnique.w2v_skipgram || []],
    ].forEach(([technique, results]) => {
        results.forEach((result) => {
            const label = getResultLabel(query, technique, result.doc_id);
            if (label) {
                stats[technique].labeled += 1;
            }
            if (label === "relevan") {
                stats[technique].relevant += 1;
            } else if (label === "tidak relevan") {
                stats[technique].notRelevant += 1;
            }
        });
    });

    return stats;
}

function pickBestTechnique(stats) {
    const ranking = ["tfidf", "cbow", "skipgram"].map((technique) => {
        const current = stats[technique];
        const score = current.relevant - current.notRelevant;
        const ratio = current.labeled > 0 ? current.relevant / current.labeled : 0;

        return {
            technique,
            ...current,
            score,
            ratio,
        };
    });

    ranking.sort((left, right) => {
        if (right.score !== left.score) {
            return right.score - left.score;
        }
        if (right.relevant !== left.relevant) {
            return right.relevant - left.relevant;
        }
        if (right.ratio !== left.ratio) {
            return right.ratio - left.ratio;
        }
        return right.total - left.total;
    });

    return ranking[0];
}

function renderTechniqueSummary(stats) {
    return ["tfidf", "cbow", "skipgram"]
        .map((technique) => {
            const current = stats[technique];
            return `
                <div class="dashboard-technique-chip ${current.relevant > current.notRelevant ? "is-leading" : ""}">
                    <strong>${escapeHtml(techniqueLabel(technique))}</strong>
                    <span>${current.relevant} relevan / ${current.notRelevant} tidak relevan</span>
                    <small>${current.labeled} dilabeli dari ${current.total} hasil</small>
                </div>
            `;
        })
        .join("");
}

function renderDashboard() {
    const totalQueries = queryHistory.length;
    const totalResults = queryHistory.reduce((sum, entry) => {
        const counts = entry.result_counts || {};
        return sum + (counts.tfidf || 0) + (counts.w2v_cbow || 0) + (counts.w2v_skipgram || 0);
    }, 0);

    const labeledValues = Object.values(resultLabels);
    const relevantCount = labeledValues.filter((value) => value === "relevan").length;

    dashboardTotalQueries.textContent = String(totalQueries);
    dashboardTotalResults.textContent = String(totalResults);
    dashboardRelevantCount.textContent = String(relevantCount);

    if (lastRenderedPayload && currentQueryContext) {
        const queryStats = getTechniqueStatsForResults(currentQueryContext, lastRenderedPayload.results || {});
        const verdict = pickBestTechnique(queryStats);
        dashboardTopTechnique.textContent = verdict && verdict.labeled > 0 ? techniqueLabel(verdict.technique) : "Belum ada label";
        dashboardCurrentQueryState.textContent = `Query: ${currentQueryContext}`;
        dashboardCurrentSummary.innerHTML = `
            <div class="dashboard-current-verdict">
                <span class="dashboard-verdict-badge ${verdict && verdict.labeled > 0 ? "is-live" : "is-empty"}">
                    ${verdict && verdict.labeled > 0 ? `Terbaik: ${escapeHtml(techniqueLabel(verdict.technique))}` : "Belum ada label"}
                </span>
                <p>${verdict && verdict.labeled > 0
                    ? `Skor relevansi: ${verdict.score}. Relevant ${verdict.relevant}, tidak relevan ${verdict.notRelevant}.`
                    : "Label relevan/tidak relevan belum cukup untuk menentukan teknik paling relevan."}
                </p>
                <div class="dashboard-technique-grid">
                    ${renderTechniqueSummary(queryStats)}
                </div>
            </div>
        `;
    } else {
        dashboardTopTechnique.textContent = "-";
        dashboardCurrentQueryState.textContent = "Belum ada query";
        dashboardCurrentSummary.innerHTML = '<div class="result-empty">Jalankan query lalu beri label relevan/tidak relevan untuk melihat teknik paling relevan.</div>';
    }

    if (!queryHistory.length) {
        dashboardHistoryList.innerHTML = '<div class="result-empty">History query akan muncul di sini setelah Anda menjalankan pencarian.</div>';
        return;
    }

    dashboardHistoryList.innerHTML = queryHistory
        .slice(0, 10)
        .map((entry, index) => {
            const stats = getTechniqueStatsForResults(entry.query, entry.results || {});
            const verdict = pickBestTechnique(stats);
            const countsText = summarizeTechniqueResultCount(entry);

            return `
                <article class="dashboard-history-item">
                    <div class="dashboard-history-header">
                        <div>
                            <h4>${escapeHtml(entry.query)}</h4>
                            <p>${escapeHtml(formatTimestamp(entry.recordedAt))} | ${escapeHtml(countsText)}</p>
                        </div>
                        <span class="dashboard-history-index">#${queryHistory.length - index}</span>
                    </div>
                    <div class="dashboard-history-body">
                        <span class="dashboard-history-verdict ${verdict && verdict.labeled > 0 ? "is-live" : "is-empty"}">
                            ${verdict && verdict.labeled > 0 ? `Paling relevan: ${escapeHtml(techniqueLabel(verdict.technique))}` : "Belum ada label"}
                        </span>
                        <div class="dashboard-history-stats">
                            <span>TF-IDF ${stats.tfidf.relevant}/${stats.tfidf.notRelevant}</span>
                            <span>CBOW ${stats.cbow.relevant}/${stats.cbow.notRelevant}</span>
                            <span>Skip-gram ${stats.skipgram.relevant}/${stats.skipgram.notRelevant}</span>
                        </div>
                    </div>
                </article>
            `;
        })
        .join("");
}

// Tab Handler
document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => {
        document.querySelectorAll(".tab-button").forEach((btn) => btn.classList.remove("active"));
        button.classList.add("active");
        
        const tab = button.dataset.tab;
        
        // Remove all mode classes
        searchLayout.classList.remove("mode-side-by-side", "mode-tfidf", "mode-cbow", "mode-skipgram");
        
        // Add active class
        searchLayout.classList.add(`mode-${tab}`);
    });
});

function syncQueryToUrl(query) {
    const url = new URL(window.location.href);
    const trimmed = (query || "").trim();

    if (trimmed) {
        url.searchParams.set("q", trimmed);
    } else {
        url.searchParams.delete("q");
    }

    window.history.replaceState({}, "", url);
}

function updateSearchUiState(query) {
    clearButton.classList.toggle("hidden", !query);
}

function escapeHtml(value) {
    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
}

// Escapes special regex characters in search terms to prevent crash in highlightText
function escapeRegExp(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function getHighlightTerms(queryAnalysis, fallbackQuery = "") {
    if (queryAnalysis && Array.isArray(queryAnalysis.tokens) && queryAnalysis.tokens.length > 0) {
        return queryAnalysis.tokens.filter(Boolean);
    }

    return fallbackQuery
        .toLowerCase()
        .split(/\s+/)
        .filter(Boolean);
}

function highlightText(text, terms) {
    const safeText = escapeHtml(String(text ?? ""));

    if (!Array.isArray(terms) || terms.length === 0) {
        return safeText;
    }

    const pattern = new RegExp(`(${terms.map(escapeRegExp).join("|")})`, "gi");
    return safeText.replace(pattern, "<mark>$1</mark>");
}

function renderListChips(values, terms = []) {
    if (!Array.isArray(values) || values.length === 0) {
        return '<span class="detail-code-empty">-</span>';
    }

    return `
        <span class="value-chip-group">
            ${values
                .map((value) => {
                    const text = String(value ?? "");
                    const className = terms.includes(text.toLowerCase()) ? "value-chip value-chip-highlight" : "value-chip";
                    return `<span class="${className}">${highlightText(text, terms)}</span>`;
                })
                .join("")}
        </span>
    `;
}

function renderMonoBlock(values) {
    if (!Array.isArray(values) || values.length === 0) {
        return '<span class="detail-code-empty">-</span>';
    }

    return escapeHtml(`[${values.map(formatScalar).join(", ")}]`);
}

function formatScalar(value) {
    if (typeof value === "number") {
        return Number.isInteger(value) ? String(value) : value.toFixed(4);
    }

    return String(value);
}

function setColumnEmptyState(listElement, message) {
    listElement.innerHTML = `<div class="result-empty">${escapeHtml(message)}</div>`;
}

function renderDetailRow(label, value, code = false) {
    return `
        <div class="detail-row">
            <div class="detail-label">${escapeHtml(label)}</div>
            ${code ? `<pre class="detail-code">${value}</pre>` : `<p class="detail-value">${value}</p>`}
        </div>
    `;
}

function renderRelevanceExplanation(explanation) {
    if (!explanation) {
        return "";
    }

    const topTerms = Array.isArray(explanation.top_terms) ? explanation.top_terms : [];
    const topTermsMarkup = topTerms.length > 0
        ? topTerms.map((item) => `
            <span class="relevance-chip">
                ${escapeHtml(item.term)}
                <small>q ${formatScalar(item.query_weight)} | d ${formatScalar(item.document_weight)} | x ${formatScalar(item.contribution)}</small>
            </span>
        `).join("")
        : '<span class="relevance-empty">Tidak ada term yang tumpang tindih.</span>';

    return `
        <div class="result-explanation">
            <div class="result-explanation-head">
                <span class="result-explanation-badge">${escapeHtml(explanation.technique || "Model")}</span>
                <span class="result-explanation-formula">${escapeHtml(explanation.formula || "")}</span>
            </div>
            <p class="result-explanation-summary">${escapeHtml(explanation.summary || "")}</p>
            <div class="relevance-chip-list">
                ${topTermsMarkup}
            </div>
        </div>
    `;
}

function renderLabelControls(document, index, highlightTerms) {
    const labelText = document.label || "belum dilabeli";

    return `
        <div class="label-controls">
            <span class="label-state ${getLabelClass(document.label)}">${escapeHtml(labelText)}</span>
            <div class="label-actions">
                <button type="button" class="label-button label-relevant ${document.label === "relevan" ? "is-active" : ""}" data-label-action="relevan" aria-label="Tandai relevan">Relevan</button>
                <button type="button" class="label-button label-not-relevant ${document.label === "tidak relevan" ? "is-active" : ""}" data-label-action="tidak relevan" aria-label="Tandai tidak relevan">Tidak relevan</button>
                ${document.label ? `<button type="button" class="label-button label-clear" data-label-action="">Hapus label</button>` : ""}
            </div>
            <p class="label-hint">Label ini disimpan lokal di browser untuk membantu perbandingan manual.</p>
        </div>
    `;
}

function renderDocumentCard(document, index, highlightTerms, scoreText = "") {
    const scoreBadge = scoreText || "Detail review";

    return `
        <details class="document-card" ${index === 0 ? "open" : ""}>
            <summary class="document-summary">
                <div>
                    <h3 class="document-title">${escapeHtml(document.title || document.doc_id)}</h3>
                    <p class="document-subtitle">${escapeHtml(document.doc_id)} | rating: ${escapeHtml(document.rating || "-")} | sentimen: ${escapeHtml(document.sentiment || "-")}</p>
                </div>
                <span class="document-badge">${escapeHtml(scoreBadge)}</span>
            </summary>
            <div class="document-body">
                <div class="detail-grid">
                    ${renderDetailRow("URL Produk", document.product_url ? `<a href="${escapeHtml(document.product_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(document.product_url)}</a>` : "-")}
                    ${renderDetailRow("Varian Produk", document.product_variant || "-")}
                    ${renderDetailRow("Nama Reviewer", document.reviewer_name || "-")}
                    ${renderDetailRow("Original Text", highlightText(document.original || "", highlightTerms))}
                    ${renderDetailRow("Cleaned Text", highlightText(document.cleaned || "", highlightTerms))}
                    ${renderDetailRow("Slang Normalized", highlightText(document.normalized || "", highlightTerms))}
                    ${renderDetailRow("Tokenized", renderListChips(document.tokens, highlightTerms))}
                    ${renderDetailRow("Stopwords Removed", renderListChips(document.filtered, highlightTerms))}
                    ${renderDetailRow("Stemmed (PySastrawi)", renderListChips(document.stemmed, highlightTerms))}
                    ${renderDetailRow("Kata di Kosakata Word2Vec", renderListChips(document.w2v_vocab, highlightTerms))}
                    ${renderDetailRow("BoW Vector", renderMonoBlock(document.bow_vector), true)}
                    ${renderDetailRow("TF-IDF Vector", renderMonoBlock(document.tfidf_vector), true)}
                    ${renderDetailRow("Word2Vec CBOW Vector (Mean Embedding)", renderMonoBlock(document.w2v_cbow_vector), true)}
                    ${renderDetailRow("Word2Vec Skip-gram Vector (Mean Embedding)", renderMonoBlock(document.w2v_sg_vector), true)}
                    ${document.snippet ? renderDetailRow("Snippet", highlightText(document.snippet, highlightTerms)) : ""}
                </div>
            </div>
        </details>
    `;
}

function renderQueryDetails(queryAnalysis) {
    if (!queryAnalysis || !queryAnalysis.original.trim()) {
        queryDetailsList.innerHTML = '<div class="result-empty">Ketik query untuk melihat detail preprocessing query.</div>';
        return;
    }

    const highlightTerms = getHighlightTerms(queryAnalysis);

    queryDetailsList.innerHTML = `
        <details class="document-card" open>
            <summary class="document-summary">
                <div>
                    <h3 class="document-title">Query aktif</h3>
                    <p class="document-subtitle">Detail preprocessing query yang sedang digunakan untuk pencarian.</p>
                </div>
                <span class="document-badge">Query Vectors</span>
            </summary>
            <div class="document-body">
                <div class="detail-grid">
                    ${renderDetailRow("Original", highlightText(queryAnalysis.original || "", highlightTerms))}
                    ${renderDetailRow("Cleaned", highlightText(queryAnalysis.cleaned || "", highlightTerms))}
                    ${renderDetailRow("Slang Normalized", highlightText(queryAnalysis.normalized || "", highlightTerms))}
                    ${renderDetailRow("Tokens", renderListChips(queryAnalysis.tokens, highlightTerms))}
                    ${renderDetailRow("Filtered (Stopword)", renderListChips(queryAnalysis.filtered, highlightTerms))}
                    ${renderDetailRow("Stemmed Tokens", renderListChips(queryAnalysis.stemmed, highlightTerms))}
                    ${renderDetailRow("BoW Vector", renderMonoBlock(queryAnalysis.bow_vector), true)}
                    ${renderDetailRow("TF-IDF Vector", renderMonoBlock(queryAnalysis.tfidf_vector), true)}
                    ${renderDetailRow("Word2Vec CBOW Vector", renderMonoBlock(queryAnalysis.w2v_cbow_vector), true)}
                    ${renderDetailRow("Word2Vec Skip-gram Vector", renderMonoBlock(queryAnalysis.w2v_sg_vector), true)}
                </div>
            </div>
        </details>
    `;
}

function renderDocuments(documents, highlightTerms = []) {
    if (!Array.isArray(documents) || documents.length === 0) {
        documentsList.innerHTML = '<div class="result-empty">Jalankan pencarian untuk melihat analisis dokumen teratas.</div>';
        return;
    }

    documentsList.innerHTML = documents
        .map((document, index) => renderDocumentCard(document, index, highlightTerms))
        .join("");
}

function attachLabelHandlers(listElement, technique) {
    listElement.querySelectorAll("[data-label-action]").forEach((button) => {
        button.addEventListener("click", () => {
            const card = button.closest(".result-card");
            if (!card) {
                return;
            }

            const docId = card.dataset.docId;
            const query = card.dataset.query || "";
            const nextLabel = button.dataset.labelAction || "";

            setResultLabel(query, technique, docId, nextLabel);

            const result = listElement.querySelector(`.result-card[data-doc-id="${CSS.escape(docId)}"]`);
            if (result) {
                result.dataset.label = nextLabel;
                const stateEl = result.querySelector(".label-state");
                const relevantBtn = result.querySelector('[data-label-action="relevan"]');
                const notRelevantBtn = result.querySelector('[data-label-action="tidak relevan"]');
                const clearBtn = result.querySelector('[data-label-action=""]');

                if (stateEl) {
                    stateEl.textContent = nextLabel || "belum dilabeli";
                    stateEl.className = `label-state ${getLabelClass(nextLabel)}`;
                }

                if (relevantBtn) {
                    relevantBtn.classList.toggle("is-active", nextLabel === "relevan");
                }

                if (notRelevantBtn) {
                    notRelevantBtn.classList.toggle("is-active", nextLabel === "tidak relevan");
                }

                if (nextLabel) {
                    if (!clearBtn) {
                        const newClearButton = document.createElement("button");
                        newClearButton.type = "button";
                        newClearButton.className = "label-button label-clear";
                        newClearButton.dataset.labelAction = "";
                        newClearButton.textContent = "Hapus";
                        newClearButton.addEventListener("click", () => {
                            setResultLabel(query, technique, docId, "");
                            if (result) {
                                const stateElAfterClear = result.querySelector(".label-state");
                                if (stateElAfterClear) {
                                    stateElAfterClear.textContent = "belum dilabeli";
                                    stateElAfterClear.className = `label-state ${getLabelClass("")}`;
                                }
                                const relevantBtnAfterClear = result.querySelector('[data-label-action="relevan"]');
                                const notRelevantBtnAfterClear = result.querySelector('[data-label-action="tidak relevan"]');
                                if (relevantBtnAfterClear) relevantBtnAfterClear.classList.remove("is-active");
                                if (notRelevantBtnAfterClear) notRelevantBtnAfterClear.classList.remove("is-active");
                                newClearButton.remove();
                            }
                            renderDashboard();
                        });
                        result.querySelector(".label-actions")?.appendChild(newClearButton);
                    }
                } else if (clearBtn) {
                    clearBtn.remove();
                }

                renderDashboard();
            }
        });
    });
}

function renderResultsColumn(listElement, metaElement, columnResults, totalDocuments, columnName, highlightTerms, hasDistance = false) {
    metaElement.textContent = `${columnResults.length} hasil dari ${totalDocuments} review`;

    if (!columnResults.length) {
        listElement.innerHTML = `<div class="result-empty">Tidak ada review yang cocok.</div>`;
        return;
    }

    listElement.innerHTML = columnResults
        .map(
            (result, index) => {
                const techniqueKey = techniqueKeyFromColumn(columnName);
                const label = getResultLabel(currentQueryContext, techniqueKey, result.doc_id);
                const titleHtml = result.product_url
                    ? `<a class="result-link" href="${escapeHtml(result.product_url)}" target="_blank" rel="noopener noreferrer"><h3 class="result-title">${escapeHtml(result.title || result.doc_id)}</h3></a>`
                    : `<h3 class="result-title">${escapeHtml(result.title || result.doc_id)}</h3>`;

                const extraMeta = hasDistance && typeof result.distance === "number"
                    ? `<span>Jarak ${result.distance.toFixed(4)}</span>`
                    : "";

                return `
                    <article class="result-card" style="animation-delay: ${index * 35}ms" data-doc-id="${escapeHtml(result.doc_id)}" data-query="${escapeHtml(currentQueryContext)}" data-label="${escapeHtml(label)}" data-technique="${escapeHtml(techniqueKey)}">
                        <div class="result-header">
                            <div>${titleHtml}</div>
                            <span class="result-score">${result.score.toFixed(4)}</span>
                        </div>
                        <p class="result-snippet">${highlightText(result.snippet, highlightTerms)}</p>
                        <div class="label-controls compact">
                            <span class="label-state ${label ? `is-${label}` : "is-empty"}">${escapeHtml(label || "belum dilabeli")}</span>
                            <div class="label-actions">
                                <button type="button" class="label-button label-relevant ${label === "relevan" ? "is-active" : ""}" data-label-action="relevan">Relevan</button>
                                <button type="button" class="label-button label-not-relevant ${label === "tidak relevan" ? "is-active" : ""}" data-label-action="tidak relevan">Tidak relevan</button>
                                ${label ? `<button type="button" class="label-button label-clear" data-label-action="">Hapus</button>` : ""}
                            </div>
                        </div>
                        ${renderRelevanceExplanation(result.explanation)}
                        <div class="result-meta-line">
                            <span>ID ${escapeHtml(result.doc_id)}</span>
                            <span>Cosine ${result.score.toFixed(4)}</span>
                            ${extraMeta}
                        </div>
                    </article>
                `;
            }
        )
        .join("");

    attachLabelHandlers(listElement, techniqueKeyFromColumn(columnName));
}

function renderResults(payload) {
    lastRenderedPayload = payload;
    const { query, total_documents, result_count, results, query_analysis } = payload;
    const trimmedQuery = query.trim();
    const highlightTerms = getHighlightTerms(query_analysis, trimmedQuery);
    currentQueryContext = trimmedQuery;

    if (!trimmedQuery) {
        tfidfMeta.textContent = "Ketik query...";
        cbowMeta.textContent = "Ketik query...";
        sgMeta.textContent = "Ketik query...";
        
        setColumnEmptyState(tfidfResultsList, "Ketik kata kunci di kolom pencarian untuk melihat hasil.");
        setColumnEmptyState(cbowResultsList, "Ketik kata kunci di kolom pencarian untuk melihat hasil.");
        setColumnEmptyState(sgResultsList, "Ketik kata kunci di kolom pencarian untuk melihat hasil.");
        
        heroSection.classList.remove("is-searching");
        syncQueryToUrl("");
        return;
    }

    heroSection.classList.add("is-searching");
    syncQueryToUrl(trimmedQuery);

    // Render columns
    renderResultsColumn(tfidfResultsList, tfidfMeta, results.tfidf || [], total_documents, "TF-IDF", highlightTerms, true);
    renderResultsColumn(cbowResultsList, cbowMeta, results.w2v_cbow || [], total_documents, "CBOW", highlightTerms, false);
    renderResultsColumn(sgResultsList, sgMeta, results.w2v_skipgram || [], total_documents, "Skip-gram", highlightTerms, false);

    // De-duplicate documents to show in documentsList
    const allDetails = [];
    const seenDocIds = new Set();
    const addDetails = (list) => {
        if (Array.isArray(list)) {
            list.forEach(item => {
                if (item.details && !seenDocIds.has(item.doc_id)) {
                    seenDocIds.add(item.doc_id);
                    allDetails.push(item.details);
                }
            });
        }
    };
    addDetails(results.tfidf);
    addDetails(results.w2v_cbow);
    addDetails(results.w2v_skipgram);
    renderDocuments(allDetails, highlightTerms);
    recordQueryHistory(payload);
    renderDashboard();
}

async function performSearch(query) {
    const trimmedQuery = (query || "").trim();

    if (trimmedQuery.length > 0 && trimmedQuery.length < MIN_QUERY_LENGTH) {
        const charMsg = `Ketik minimal ${MIN_QUERY_LENGTH} karakter untuk mulai mencari.`;
        tfidfMeta.textContent = charMsg;
        cbowMeta.textContent = charMsg;
        sgMeta.textContent = charMsg;
        
        setColumnEmptyState(tfidfResultsList, "Tambahkan sedikit lagi kata kunci.");
        setColumnEmptyState(cbowResultsList, "Tambahkan sedikit lagi kata kunci.");
        setColumnEmptyState(sgResultsList, "Tambahkan sedikit lagi kata kunci.");
        
        renderQueryDetails(null);
        renderDocuments([], currentHighlightTerms);
        syncQueryToUrl(trimmedQuery);
        return;
    }

    if (lastCompletedQuery === trimmedQuery) {
        return;
    }

    if (activeRequest) {
        activeRequest.abort();
    }

    activeRequest = new AbortController();
    lastIssuedQuery = trimmedQuery;

    try {
        const response = await fetch(`/api/search?q=${encodeURIComponent(trimmedQuery)}`, {
            signal: activeRequest.signal,
        });
        const payload = await response.json();
        currentHighlightTerms = getHighlightTerms(payload.query_analysis, trimmedQuery);
        renderQueryDetails(payload.query_analysis);
        renderResults(payload);
        lastCompletedQuery = trimmedQuery;
    } catch (error) {
        if (error.name !== "AbortError") {
            const failMsg = "Gagal memuat hasil.";
            tfidfMeta.textContent = failMsg;
            cbowMeta.textContent = failMsg;
            sgMeta.textContent = failMsg;
            
            setColumnEmptyState(tfidfResultsList, "Server tidak merespons.");
            setColumnEmptyState(cbowResultsList, "Server tidak merespons.");
            setColumnEmptyState(sgResultsList, "Server tidak merespons.");
            
            queryDetailsList.innerHTML = '<div class="result-empty">Gagal memuat detail query.</div>';
            currentHighlightTerms = [];
            renderDocuments([], currentHighlightTerms);
            renderDashboard();
        }
    }
}

function queueSearch(query) {
    const trimmedQuery = (query || "").trim();

    if (lastIssuedQuery === trimmedQuery && activeRequest) {
        return;
    }

    window.clearTimeout(searchTimer);
    updateSearchUiState(query);
    searchTimer = window.setTimeout(() => performSearch(trimmedQuery), SEARCH_DEBOUNCE_MS);
}

// Word Similarity Explorer Handler
explorerForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const word = explorerInput.value.trim();
    if (!word) return;

    try {
        const response = await fetch(`/api/word_similarity?word=${encodeURIComponent(word)}`);
        const payload = await response.json();
        
        explorerResults.classList.remove("hidden");
        
        // CBOW Status
        if (payload.cbow_in_vocab) {
            cbowVocabStatus.textContent = "Di dalam kosakata";
            cbowVocabStatus.className = "vocab-status in-vocab";
        } else {
            cbowVocabStatus.textContent = `Tdk ditemukan ("${payload.stemmed_word}")`;
            cbowVocabStatus.className = "vocab-status not-in-vocab";
        }
        
        // Skipgram Status
        if (payload.sg_in_vocab) {
            sgVocabStatus.textContent = "Di dalam kosakata";
            sgVocabStatus.className = "vocab-status in-vocab";
        } else {
            sgVocabStatus.textContent = `Tdk ditemukan ("${payload.stemmed_word}")`;
            sgVocabStatus.className = "vocab-status not-in-vocab";
        }
        
        // Render CBOW similar words
        if (payload.cbow_similar && payload.cbow_similar.length > 0) {
            cbowSimilarityList.innerHTML = payload.cbow_similar.map(item => `
                <div class="similarity-item">
                    <span class="sim-word">${escapeHtml(item.word)}</span>
                    <span class="sim-score">${item.score.toFixed(4)}</span>
                </div>
            `).join("");
        } else {
            cbowSimilarityList.innerHTML = '<div class="similarity-empty">Tidak ada kata serupa ditemukan.</div>';
        }
        
        // Render Skip-gram similar words
        if (payload.sg_similar && payload.sg_similar.length > 0) {
            sgSimilarityList.innerHTML = payload.sg_similar.map(item => `
                <div class="similarity-item">
                    <span class="sim-word">${escapeHtml(item.word)}</span>
                    <span class="sim-score">${item.score.toFixed(4)}</span>
                </div>
            `).join("");
        } else {
            sgSimilarityList.innerHTML = '<div class="similarity-empty">Tidak ada kata serupa ditemukan.</div>';
        }

    } catch (error) {
        console.error("Error fetching word similarity:", error);
    }
});

// Event Listeners
searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const query = searchInput.value;
    window.clearTimeout(searchTimer);
    if (activeRequest) {
        activeRequest.abort();
    }
    updateSearchUiState(query);
    performSearch(query);
});

searchInput.addEventListener("input", (event) => {
    updateSearchUiState(event.target.value);
});

searchInput.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
        searchInput.value = "";
        updateSearchUiState("");
    }
});

clearButton.addEventListener("click", () => {
    searchInput.value = "";
    searchInput.focus();
    updateSearchUiState("");
});

document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        searchInput.value = chip.dataset.query || "";
        searchInput.focus();
        updateSearchUiState(searchInput.value);
    });
});

// Init
if (defaultQuery) {
    searchInput.value = defaultQuery;
    updateSearchUiState(defaultQuery);
} else {
    updateSearchUiState("");
}
tfidfMeta.textContent = "Klik tombol Cari Sekarang untuk mencari.";
cbowMeta.textContent = "Klik tombol Cari Sekarang untuk mencari.";
sgMeta.textContent = "Klik tombol Cari Sekarang untuk mencari.";

setColumnEmptyState(tfidfResultsList, "Ketik kata kunci lalu klik tombol Cari Sekarang.");
setColumnEmptyState(cbowResultsList, "Ketik kata kunci lalu klik tombol Cari Sekarang.");
setColumnEmptyState(sgResultsList, "Ketik kata kunci lalu klik tombol Cari Sekarang.");

renderQueryDetails(null);
renderDocuments([], currentHighlightTerms);
renderDashboard();

// Clear all data button
document.getElementById("clearAllDataBtn")?.addEventListener("click", () => {
    if (!confirm("Hapus semua riwayat query dan label? Tindakan ini tidak dapat dibatalkan.")) return;
    try {
        localStorage.removeItem("stki_result_labels_v1");
        localStorage.removeItem("stki_query_history_v1");
    } catch (e) { /* ignore */ }
    resultLabels = {};
    queryHistory = [];
    lastRenderedPayload = null;
    lastCompletedQuery = null;
    currentQueryContext = "";
    window.location.reload();
});
