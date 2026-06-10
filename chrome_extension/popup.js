// ── Configuration ────────────────────────────────────────
const API_BASE = "http://127.0.0.1:5000";

// ── DOM Elements ─────────────────────────────────────────
const currentUrlEl = document.getElementById("currentUrl");
const scanCurrentBtn = document.getElementById("scanCurrentBtn");
const scanCurrentText = document.getElementById("scanCurrentText");
const spinner1 = document.getElementById("spinner1");
const customUrlInput = document.getElementById("customUrl");
const resultBox = document.getElementById("resultBox");
const resultEmoji = document.getElementById("resultEmoji");
const resultLabel = document.getElementById("resultLabel");
const resultDesc = document.getElementById("resultDesc");
const errorBox = document.getElementById("errorBox");

// ── Get current tab URL ──────────────────────────────────
chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  if (tabs[0] && tabs[0].url) {
    currentUrlEl.textContent = tabs[0].url;
  } else {
    currentUrlEl.textContent = "Unable to get URL";
  }
});

// ── Enter key on custom input ────────────────────────────
customUrlInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") scanCustom();
});

// ── Scan current page ────────────────────────────────────
function scanCurrent() {
  const url = currentUrlEl.textContent;
  if (!url || url === "Loading…" || url === "Unable to get URL") return;
  performScan(url, scanCurrentBtn, scanCurrentText, spinner1);
}

// ── Scan custom URL ──────────────────────────────────────
function scanCustom() {
  const url = customUrlInput.value.trim();
  if (!url) return;
  performScan(url, null, null, null);
}

// ── Core scan logic ──────────────────────────────────────
async function performScan(url, btn, textEl, spinnerEl) {
  // Reset UI
  hideResult();
  hideError();

  // Loading state
  if (btn) {
    btn.disabled = true;
    if (textEl) textEl.style.display = "none";
    if (spinnerEl) spinnerEl.style.display = "block";
  }

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });

    const data = await res.json();

    if (data.error) {
      showError(data.error);
      return;
    }

    showResult(data);
  } catch (err) {
    showError(
      "Cannot reach the server. Make sure the Flask app is running at " +
        API_BASE
    );
  } finally {
    if (btn) {
      btn.disabled = false;
      if (textEl) textEl.style.display = "inline";
      if (spinnerEl) spinnerEl.style.display = "none";
    }
  }
}

// ── Show result ──────────────────────────────────────────
function showResult(data) {
  const cls = data.is_safe
    ? "safe"
    : data.prediction === "phishing" || data.prediction === "malware"
    ? "danger"
    : "warning";

  resultBox.className = "result-box visible " + cls;
  resultEmoji.textContent = data.emoji;
  resultLabel.textContent = data.label;
  resultDesc.textContent = data.description;
}

function hideResult() {
  resultBox.className = "result-box";
}

// ── Error handling ───────────────────────────────────────
function showError(msg) {
  errorBox.textContent = "⚠️ " + msg;
  errorBox.classList.add("visible");
}

function hideError() {
  errorBox.classList.remove("visible");
}
