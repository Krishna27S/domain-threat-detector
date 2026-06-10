# 🛡️ Domain Threat Detection — Minor Project

> AI-powered malicious URL detection system using Machine Learning.  
> Trained on 651,191+ real-world URLs with **97.79% accuracy** using XGBoost.

---

## 📌 Project Overview

This project builds a machine learning system that classifies URLs into **4 categories**:

| Category | Description |
|----------|-------------|
| ✅ **Benign** | Safe, legitimate URLs |
| 🎣 **Phishing** | URLs attempting to steal credentials |
| 🦠 **Malware** | URLs distributing malicious software |
| ⚠️ **Defacement** | URLs associated with website defacement |

The system includes:
- **5 ML models** trained and compared (XGBoost, SVM, Random Forest, KNN, Decision Tree)
- **Web application** for real-time URL scanning
- **Chrome extension** for scanning URLs directly from your browser

---

## 🗂️ Project Structure

```
minor_project/
├── malicious_phish.csv          # Dataset (651K URLs)
├── train_model.py               # Train & compare 5 ML models
├── save_model.py                # Save the best model (XGBoost)
├── app.py                       # Flask web server + API
├── templates/
│   └── index.html               # Web frontend
├── chrome_extension/
│   ├── manifest.json            # Chrome extension config
│   ├── popup.html               # Extension popup UI
│   ├── popup.js                 # Extension logic
│   └── icons/                   # Extension icons
├── xgb_model.pkl                # Saved XGBoost model
├── tfidf_vectorizer.pkl         # Saved TF-IDF vectorizer
├── label_encoder.pkl            # Saved label encoder
├── model_comparison.png         # Comparison dashboard chart
├── confusion_matrices.png       # Confusion matrices for all 5 models
├── grouped_comparison.png       # Grouped metric comparison
└── model_comparison_results.csv # Results CSV
```

---

## 🚀 How to Run the Project (Step by Step)

### Prerequisites
- Python 3.9+
- Google Chrome (for extension)

### Step 1: Set Up Virtual Environment

```bash
cd minor_project
python3 -m venv venv
source venv/bin/activate        # On Mac/Linux
# venv\Scripts\activate         # On Windows
```

### Step 2: Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn tldextract flask flask-cors
```

### Step 3: Train & Compare All 5 Models

```bash
python train_model.py
```

This will:
- Load the dataset (651,191 URLs)
- Extract features (hand-crafted + TF-IDF)
- Train 5 models: XGBoost, SVM, Random Forest, KNN, Decision Tree
- Print accuracy, precision, recall, F1-score for each
- Generate comparison charts and confusion matrices
- Save results to `model_comparison_results.csv`

**⏱️ Takes ~10–15 minutes** (XGBoost and SVM are the slowest)

### Step 4: Save the Best Model (XGBoost)

```bash
python save_model.py
```

This saves 3 files:
- `xgb_model.pkl` — trained XGBoost model
- `tfidf_vectorizer.pkl` — text feature extractor
- `label_encoder.pkl` — class label encoder

### Step 5: Start the Web Application

```bash
python app.py
```

Open your browser and go to: **http://127.0.0.1:5000**

You can now type **ANY URL** and get an instant prediction!

### Step 6 (Optional): Install Chrome Extension

1. Open Chrome → go to `chrome://extensions/`
2. Enable **Developer mode** (top right toggle)
3. Click **"Load unpacked"**
4. Select the `chrome_extension` folder
5. The extension icon appears in your toolbar
6. Click it to scan the current page or enter any URL

> **Note:** The Flask server (Step 5) must be running for the extension to work.

---

## 📊 Model Comparison Results

| Model | Accuracy | Precision | Recall | F1-Score | Training Time |
|-------|----------|-----------|--------|----------|---------------|
| **XGBoost** | **97.79%** | **97.77%** | **97.79%** | **97.76%** | 219.52s |
| Decision Tree | 96.52% | 96.48% | 96.52% | 96.44% | 54.51s |
| SVM | 95.80% | 95.72% | 95.80% | 95.72% | 167.52s |
| KNN | 91.69% | 91.59% | 91.69% | 91.56% | 0.05s |
| Random Forest | 90.26% | 90.73% | 90.26% | 88.95% | 34.82s |

**🏆 Best Model: XGBoost** — selected for the web application.

---

## 🎯 Features Extracted from Each URL

The model extracts **13 hand-crafted features** + **5000 TF-IDF character n-gram features**:

| # | Feature | Description |
|---|---------|-------------|
| 1 | URL Length | Total character count |
| 2 | Digit Count | Number of digits in URL |
| 3 | Special Characters | Count of `? = . & @ -` |
| 4 | Dot Count | Number of dots |
| 5 | Slash Count | Number of slashes |
| 6 | Hyphen Count | Number of hyphens |
| 7 | HTTPS | Whether URL uses HTTPS |
| 8 | IP Address | Whether URL contains an IP |
| 9 | Subdomain Depth | Number of subdomain levels |
| 10 | Domain Length | Length of the domain name |
| 11 | @ Symbol | Whether URL contains @ |
| 12 | URL Shortener | Uses bit.ly, tinyurl, etc. |
| 13 | Suspicious Keywords | Contains login, bank, verify, etc. |
| 14 | TF-IDF (5000 features) | Character 3-5 gram patterns |

---

## 🎤 Presentation Flow for Panel Members

### 1. Introduction (2 min)
- "Our project detects malicious URLs using Machine Learning"
- Problem: Phishing attacks, malware distribution via URLs
- Solution: Automated URL classification system

### 2. Dataset (2 min)
- 651,191 real-world URLs from Kaggle
- 4 classes: Benign, Phishing, Malware, Defacement
- Class distribution (show the numbers)

### 3. Feature Engineering (3 min)
- Explain the 13 hand-crafted features
- Explain TF-IDF character n-grams (captures URL patterns)
- Total: 5,013 features per URL

### 4. Model Training & Comparison (5 min)
- Show `train_model.py` running (or pre-run results)
- Show the comparison table
- Show the charts: bar charts, radar chart, confusion matrices
- Explain why XGBoost won (ensemble learning, gradient boosting)

### 5. Live Demo (5 min)
- Start the Flask server: `python app.py`
- Open `http://127.0.0.1:5000`
- **Test with different URLs live:**
  - `mp3raid.com/music/krizz_kaliko.html` → Benign ✅
  - `br-icloud.com.br` → Phishing 🎣
  - `http://192.168.1.1/malware/download.exe` → Malware 🦠
  - Any URL the panel suggests!
- Show the Chrome extension

### 6. Conclusion (2 min)
- XGBoost achieved 97.79% accuracy
- Real-time web app and Chrome extension built
- Future scope: deep learning, real-time browser protection

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| ML Models | XGBoost, SVM, Random Forest, KNN, Decision Tree |
| Feature Extraction | scikit-learn TF-IDF, tldextract |
| Backend | Flask (Python) |
| Frontend | HTML, CSS, JavaScript |
| Chrome Extension | Manifest V3 |
| Visualization | Matplotlib, Seaborn |

---

## 📞 Quick Commands Reference

```bash
# Activate virtual environment
source venv/bin/activate

# Train all 5 models
python train_model.py

# Save XGBoost model
python save_model.py

# Start web app
python app.py
# → Open http://127.0.0.1:5000
```
