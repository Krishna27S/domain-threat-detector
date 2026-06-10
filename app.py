"""
Flask API for Domain Threat Detection using the trained XGBoost model.
Serves both the web frontend and the REST API for the Chrome extension.
"""
import re
import numpy as np
import tldextract
import joblib
from scipy.sparse import hstack, csr_matrix
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # allow Chrome extension requests

# ── Load saved artefacts ──────────────────────────────────
print("Loading model artefacts …")
model = joblib.load("xgb_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")
print("✓ Model loaded successfully")

THREAT_INFO = {
    "benign": {
        "label": "Benign",
        "emoji": "✅",
        "color": "#22c55e",
        "description": "This URL appears to be safe and legitimate.",
    },
    "phishing": {
        "label": "Phishing",
        "emoji": "🎣",
        "color": "#ef4444",
        "description": "This URL is likely a phishing attempt trying to steal your credentials.",
    },
    "malware": {
        "label": "Malware",
        "emoji": "🦠",
        "color": "#dc2626",
        "description": "This URL may distribute malicious software. Do NOT visit it.",
    },
    "defacement": {
        "label": "Defacement",
        "emoji": "⚠️",
        "color": "#f59e0b",
        "description": "This URL is associated with website defacement attacks.",
    },
}


def extract_features(url: str) -> list:
    """Extract the same 13 hand-crafted features used during training."""
    ext = tldextract.extract(url)
    return [
        len(url),
        sum(c.isdigit() for c in url),
        len(re.findall(r"[?=.&@-]", url)),
        url.count("."),
        url.count("/"),
        url.count("-"),
        1 if "https" in url else 0,
        1 if re.search(r"\d+\.\d+\.\d+\.\d+", url) else 0,
        len(ext.subdomain.split(".")) if ext.subdomain else 0,
        len(ext.domain),
        1 if "@" in url else 0,
        1 if any(x in url for x in ["bit.ly", "tinyurl", "goo.gl"]) else 0,
        1 if any(
            word in url.lower()
            for word in ["login", "secure", "bank", "verify", "update", "account"]
        ) else 0,
    ]


# ── Trusted domain whitelist (hybrid ML + reputation approach) ──
# Real-world URL scanners combine ML with known-safe domain lists.
# This mirrors how Google Safe Browsing works in production.
TRUSTED_DOMAINS = {
    # ── Indian Banks & Financial Services ──
    "onlinesbi.sbi", "sbi.co.in", "sbiyono.sbi",
    "hdfcbank.com", "hdfcsec.com",
    "icicibank.com", "icicidirect.com",
    "axisbank.com", "axisdirect.in",
    "kotak.com", "kotaksecurities.com",
    "yesbank.in", "bankofbaroda.in", "bfrankbank.com",
    "pnbindia.in", "canarabank.com", "unionbankofindia.co.in",
    "idbibank.in", "indianbank.in", "bankofindia.co.in",
    "centralbankofindia.co.in", "mahabank.co.in",
    "iob.in", "ucobank.com", "bankofmaharashtra.in",
    "federalbank.co.in", "southindianbank.com", "ktkbank.com",
    "rblbank.com", "indusind.com", "dbs.com",
    "sc.com", "hsbc.co.in", "citibank.co.in",
    "rbi.org.in", "npci.org.in", "sebi.gov.in",
    "nsdl.co.in", "cdslindia.com",
    # ── Indian Payment & Fintech ──
    "paytm.com", "phonepe.com", "gpay.app",
    "razorpay.com", "instamojo.com", "cashfree.com",
    "bharatpe.com", "mobikwik.com", "freecharge.in",
    "policybazaar.com", "zerodha.com", "groww.in",
    "upstox.com", "angelone.in", "moneycontrol.com",
    # ── Indian Government ──
    "gov.in", "nic.in", "india.gov.in",
    "incometax.gov.in", "incometaxindiaefiling.gov.in",
    "irctc.co.in", "indianrailways.gov.in",
    "uidai.gov.in", "digilocker.gov.in",
    "mygov.in", "nrega.nic.in", "passportindia.gov.in",
    "epfindia.gov.in", "esic.in",
    # ── Indian Services & E-commerce ──
    "flipkart.com", "myntra.com", "ajio.com",
    "nykaa.com", "bigbasket.com", "swiggy.com",
    "zomato.com", "ola.com", "makemytrip.com",
    "goibibo.com", "bookmyshow.com", "jiomart.com",
    "reliancedigital.in", "tatacliq.com",
    # ── Indian Education & Media ──
    "ndtv.com", "timesofindia.indiatimes.com",
    "hindustantimes.com", "indianexpress.com",
    "thehindu.com", "aajtak.in", "zeenews.com",
    # ── Global Tech Giants ──
    "google.com", "google.co.in", "google.co.uk", "google.ca",
    "google.com.au", "google.de", "google.fr",
    "gmail.com", "youtube.com", "android.com",
    "chromium.org", "blogger.com", "googleapis.com",
    "microsoft.com", "office.com", "live.com",
    "outlook.com", "hotmail.com", "bing.com",
    "azure.com", "windows.com", "xbox.com",
    "apple.com", "icloud.com", "itunes.com",
    "facebook.com", "fb.com", "messenger.com",
    "instagram.com", "whatsapp.com", "meta.com",
    "twitter.com", "x.com",
    "amazon.com", "amazon.in", "amazon.co.uk",
    "amazon.de", "aws.amazon.com", "twitch.tv",
    # ── Global Services ──
    "github.com", "gitlab.com", "bitbucket.org",
    "stackoverflow.com", "stackexchange.com",
    "wikipedia.org", "wikimedia.org",
    "linkedin.com", "netflix.com", "spotify.com",
    "zoom.us", "slack.com", "discord.com", "discord.gg",
    "dropbox.com", "reddit.com", "pinterest.com",
    "tumblr.com", "quora.com", "medium.com",
    "wordpress.com", "wordpress.org",
    "yahoo.com", "yahoo.co.in",
    "adobe.com", "canva.com", "figma.com",
    "paypal.com", "stripe.com", "visa.com",
    "mastercard.com", "americanexpress.com",
    "ebay.com", "alibaba.com", "aliexpress.com",
    "shopify.com", "etsy.com", "walmart.com",
    "bbc.com", "bbc.co.uk", "cnn.com",
    "nytimes.com", "reuters.com", "forbes.com",
    "cloudflare.com", "akamai.com", "fastly.com",
    "heroku.com", "vercel.com", "netlify.com",
    "digitalocean.com", "linode.com",
    "oracle.com", "ibm.com", "salesforce.com",
    "samsung.com", "dell.com", "hp.com", "lenovo.com",
    "intel.com", "amd.com", "nvidia.com",
    "tesla.com", "uber.com", "airbnb.com",
    "booking.com", "tripadvisor.com", "expedia.com",
}

# TLD patterns that are almost always legitimate
# These are either government-controlled or restricted/verified TLDs
TRUSTED_TLD_PATTERNS = {
    # Government
    ".gov", ".gov.in", ".gov.uk", ".gov.au", ".gov.ca",
    # Education
    ".edu", ".edu.in", ".edu.au", ".edu.uk",
    ".ac.in", ".ac.uk", ".ac.jp",
    # Military
    ".mil", ".mil.in",
    # Indian organizational
    ".org.in", ".res.in",
    # Regulated banking & financial TLDs (require verified institution)
    ".bank", ".bank.in",
    ".insurance",
    ".sbi",
}


def is_trusted_domain(url: str) -> bool:
    """Check if the URL belongs to a known trusted domain or trusted TLD."""
    ext = tldextract.extract(url)
    registered = f"{ext.domain}.{ext.suffix}".lower()
    suffix = f".{ext.suffix}".lower()

    # Check trusted TLD patterns (e.g., .gov.in, .edu, .ac.in)
    for pattern in TRUSTED_TLD_PATTERNS:
        if suffix == pattern or suffix.endswith(pattern):
            return True

    # Check exact domain match or subdomain of trusted domain
    for trusted in TRUSTED_DOMAINS:
        if registered == trusted or registered.endswith("." + trusted):
            return True

    return False


def predict_url(url: str) -> dict:
    """Run the full prediction pipeline on a single URL."""

    # Step 1: Check trusted domain whitelist first
    if is_trusted_domain(url):
        info = THREAT_INFO["benign"]
        return {
            "url": url,
            "prediction": "benign",
            "label": info["label"],
            "emoji": info["emoji"],
            "color": info["color"],
            "description": "This URL belongs to a verified trusted domain.",
            "is_safe": True,
        }

    # Step 2: ML-based prediction for unknown URLs
    feats = np.array([extract_features(url)])
    feats_sparse = csr_matrix(feats)

    tfidf_feats = tfidf.transform([url])

    X = hstack([tfidf_feats, feats_sparse])

    pred_idx = model.predict(X)[0]
    label = le.inverse_transform([pred_idx])[0]

    info = THREAT_INFO.get(label, THREAT_INFO["benign"])
    return {
        "url": url,
        "prediction": label,
        "label": info["label"],
        "emoji": info["emoji"],
        "color": info["color"],
        "description": info["description"],
        "is_safe": label == "benign",
    }


# ── Routes ────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "URL is required"}), 400
    try:
        result = predict_url(url)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "XGBoost", "accuracy": "97.79%"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
