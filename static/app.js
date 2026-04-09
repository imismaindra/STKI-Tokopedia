const searchForm = document.getElementById("searchForm");
const searchInput = document.getElementById("searchInput");
const clearButton = document.getElementById("clearButton");
const resultsMeta = document.getElementById("resultsMeta");
const resultsList = document.getElementById("resultsList");
const queryDetailsList = document.getElementById("queryDetailsList");
const documentsList = document.getElementById("documentsList");
const heroSection = document.getElementById("heroSection");
const defaultQuery = (window.APP_CONFIG && window.APP_CONFIG.defaultQuery) || "";

let searchTimer = null;
let activeRequest = null;
let currentHighlightTerms = [];
let lastIssuedQuery = null;
let lastCompletedQuery = null;

const SEARCH_DEBOUNCE_MS = 320;
const MIN_QUERY_LENGTH = 2;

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

function setEmptyState(message) {
    resultsList.innerHTML = `<div class="result-empty">${escapeHtml(message)}</div>`;
}

function renderDetailRow(label, value, code = false) {
    return `
        <div class="detail-row">
            <div class="detail-label">${escapeHtml(label)}</div>
            ${code ? `<pre class="detail-code">${value}</pre>` : `<p class="detail-value">${value}</p>`}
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
                    ${renderDetailRow("Original", highlightText(document.original || "", highlightTerms))}
                    ${renderDetailRow("Cleaned", highlightText(document.cleaned || "", highlightTerms))}
                    ${renderDetailRow("Tokens", renderListChips(document.tokens, highlightTerms))}
                    ${renderDetailRow("Filtered", renderListChips(document.filtered, highlightTerms))}
                    ${renderDetailRow("Stemmed", renderListChips(document.stemmed, highlightTerms))}
                    ${renderDetailRow("BoW", renderMonoBlock(document.bow_vector), true)}
                    ${renderDetailRow("TF-IDF", renderMonoBlock(document.tfidf_vector), true)}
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
                    <p class="document-subtitle">Detail preprocessing query yang sedang digunakan untuk ranking.</p>
                </div>
                <span class="document-badge">TF-IDF Query</span>
            </summary>
            <div class="document-body">
                <div class="detail-grid">
                    ${renderDetailRow("Original", highlightText(queryAnalysis.original || "", highlightTerms))}
                    ${renderDetailRow("Cleaned", highlightText(queryAnalysis.cleaned || "", highlightTerms))}
                    ${renderDetailRow("Tokens", renderListChips(queryAnalysis.tokens, highlightTerms))}
                    ${renderDetailRow("Filtered", renderListChips(queryAnalysis.filtered, highlightTerms))}
                    ${renderDetailRow("Stemmed", renderListChips(queryAnalysis.stemmed, highlightTerms))}
                    ${renderDetailRow("BoW", renderMonoBlock(queryAnalysis.bow_vector), true)}
                    ${renderDetailRow("TF-IDF", renderMonoBlock(queryAnalysis.tfidf_vector), true)}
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

function renderResults(payload) {
    const { query, total_documents, result_count, results, query_analysis } = payload;
    const trimmedQuery = query.trim();
    const highlightTerms = getHighlightTerms(query_analysis, trimmedQuery);

    if (!trimmedQuery) {
        resultsMeta.textContent = "Ketik query untuk mulai mencari.";
        setEmptyState("Ketik kata kunci di kolom pencarian untuk melihat hasil.");
        heroSection.classList.remove("is-searching");
        syncQueryToUrl("");
        return;
    }

    heroSection.classList.add("is-searching");
    syncQueryToUrl(trimmedQuery);
    resultsMeta.textContent = `${result_count} hasil ditemukan dari ${total_documents} review untuk "${trimmedQuery}"`;

    if (!results.length) {
        setEmptyState("Tidak ada review yang cocok.");
        return;
    }

    resultsList.innerHTML = results
        .map(
            (result, index) => {
                const titleHtml = result.product_url
                    ? `<a class="result-link" href="${escapeHtml(result.product_url)}" target="_blank" rel="noopener noreferrer"><h3 class="result-title">${escapeHtml(result.title || result.doc_id)}</h3></a>`
                    : `<h3 class="result-title">${escapeHtml(result.title || result.doc_id)}</h3>`;

                return `
                    <article class="result-card" style="animation-delay: ${index * 45}ms">
                        <div class="result-header">
                            <div>${titleHtml}</div>
                            <span class="result-score">${result.score.toFixed(4)}</span>
                        </div>
                        <p class="result-snippet">${highlightText(result.snippet, highlightTerms)}</p>
                        <div class="result-meta-line">
                            <span>ID ${escapeHtml(result.doc_id)}</span>
                            <span>Cosine ${result.score.toFixed(4)}</span>
                            <span>Jarak ${result.distance.toFixed(4)}</span>
                        </div>
                    </article>
                `;
            }
        )
        .join("");

    const resultDocuments = results
        .map((result) => result.details)
        .filter(Boolean);
    renderDocuments(resultDocuments, highlightTerms);
}

async function performSearch(query) {
    const trimmedQuery = (query || "").trim();

    if (trimmedQuery.length > 0 && trimmedQuery.length < MIN_QUERY_LENGTH) {
        resultsMeta.textContent = `Ketik minimal ${MIN_QUERY_LENGTH} karakter untuk mulai mencari.`;
        setEmptyState("Tambahkan sedikit lagi kata kunci supaya hasil lebih relevan.");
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
            resultsMeta.textContent = "Gagal memuat hasil pencarian.";
            setEmptyState("Server tidak merespons. Coba muat ulang halaman.");
            queryDetailsList.innerHTML = '<div class="result-empty">Gagal memuat detail query.</div>';
            currentHighlightTerms = [];
            renderDocuments([], currentHighlightTerms);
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

searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    queueSearch(searchInput.value);
});

searchInput.addEventListener("input", (event) => {
    queueSearch(event.target.value);
});

searchInput.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
        searchInput.value = "";
        queueSearch("");
    }
});

clearButton.addEventListener("click", () => {
    searchInput.value = "";
    searchInput.focus();
    queueSearch("");
});

document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        searchInput.value = chip.dataset.query || "";
        searchInput.focus();
        queueSearch(searchInput.value);
    });
});

if (defaultQuery) {
    searchInput.value = defaultQuery;
    updateSearchUiState(defaultQuery);
    performSearch(defaultQuery);
} else {
    updateSearchUiState("");
    setEmptyState("Ketik kata kunci di kolom pencarian untuk melihat hasil.");
    renderQueryDetails(null);
    renderDocuments([], currentHighlightTerms);
}
