# 🔎 Smart Lost & Found Portal

A campus web app where students and staff report **lost** and **found** items.
Instead of a plain notice board, it uses **data science** to:

* automatically **match** lost items with found items (top-3 suggestions with a confidence %),
* automatically **predict the category** of an item from its description,
* show **hotspot analytics** – where and when items go missing,
* **evaluate** the models (top-1 / top-3 accuracy, accuracy, precision, recall, confusion matrix).

Built with **Python, Streamlit, SQLite, pandas, numpy, scikit-learn and plotly**. Everything is free and runs on a normal laptop.

---

## 1. How to run

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

The browser opens at `http://localhost:8501`. On the **first run** the app automatically generates the
synthetic dataset and trains the classifier (takes a few seconds).

Admin dashboard password (demo): **`admin123`**

You can also run each step by hand:

```bash
python generate_data.py   # creates 420 synthetic records -> data/lost_found.db + data/synthetic_records.csv
```

```bash
python classifier.py      # trains Naive Bayes + Logistic Regression, saves the best one
```

```bash
python evaluate.py        # prints all evaluation results -> reports/evaluation_report.txt
```

---

## 2. Project structure

| File | What it does |
|---|---|
| `app.py` | The Streamlit web app (all pages and logic) |
| `ui.py` | **Design**: colour palette, CSS styling, cards, status pills, match cards |
| `config.py` | **All settings in one place**: categories, campus locations, colours, **match weights**, expiry days, admin password |
| `database.py` | SQLite functions (create tables, insert, read, update) |
| `generate_data.py` | Generates the realistic synthetic dataset (with true lost–found pairs) |
| `matching.py` | **Smart matching**: TF-IDF + cosine similarity + multi-factor score |
| `classifier.py` | **Auto-categorisation**: Naive Bayes vs Logistic Regression |
| `analytics.py` | **Hotspot analysis & insights** (pandas + plotly charts) |
| `evaluate.py` | **Evaluation**: top-1/top-3 matching accuracy, ablation study, classifier metrics |
| `utils.py` | Input validation, typo-tolerant search, answer checking, expiry flag |
| `data/synthetic_records.csv` | The generated dataset (open it in Excel to look at it) |
| `reports/evaluation_report.txt` | Saved evaluation results |

---

## 3. Features

| # | Feature | Where |
|---|---|---|
| 1 | Report lost item (name, category, description, colour, location dropdown, date & time, optional photo) | 📝 Report Lost Item |
| 2 | Report found item (same + where it is kept + a secret verification question) | 📦 Report Found Item |
| 3 | Browse & search with filters (category, location, date, status) and **typo-tolerant** keyword search | 🔍 Browse & Search |
| 4 | **Top-3 smart match suggestions** with confidence % and a "why this match?" breakdown | after reporting, and in Browse |
| 5 | **Claim & verify** – owner answers the finder's question; contact is revealed only if correct (max 3 tries) | 🙋 Claim an Item |
| 6 | Status tracking: 🟡 Reported → 🔵 Matched → 🟣 Claimed → 🟢 Returned | everywhere |
| 7 | **Auto-expiry**: items unclaimed for 30+ days are flagged | Admin → Expired |
| 8 | **Admin dashboard**: manage items, approve claims, analytics, model evaluation, weight tuning | 🔐 Admin Dashboard |

---

## 4. Data science components (explained)

### 4.1 Text similarity – TF-IDF + cosine similarity (`matching.py`)

1. Each report's text = **item name + description**.
2. **TF-IDF** converts the text into a vector of numbers:
   * **TF** (term frequency) – how often a word appears in this description;
   * **IDF** (inverse document frequency) – rare words like *"cracked"*, *"sticker"* get a **higher** weight than
     common words like *"found"* or *"lost"*.
   * We also use **word pairs** (`ngram_range=(1, 2)`), e.g. *"cracked screen"*, and remove English stop words.
3. **Cosine similarity** measures the angle between two vectors: `1` = same words, `0` = nothing in common.

### 4.2 Multi-factor match score (`matching.py`, weights in `config.py`)

```
score = 0.45 × text_similarity      TF-IDF cosine similarity              (0 … 1)
      + 0.10 × category_match       same category = 1, else 0
      + 0.15 × location_closeness   1 − distance / max distance on campus map
      + 0.15 × color_match          same = 1, same colour family = 0.5, else 0
      + 0.15 × time_gap_score       1 − gap_days / 30   (0 if found BEFORE lost)
```

* Every factor is between 0 and 1 and the weights add up to 1, so the score is between 0 and 1 → shown as a **%**.
* **Location closeness**: every campus place has (x, y) coordinates on a simple map (`config.LOCATIONS`),
  so *Library* and *Computer Lab* are "close", *Library* and *Boys Hostel* are "far".
* **Colour families**: *Navy Blue* and *Blue* are similar (0.5) because a finder may describe colours differently.
* **Time gap**: an item cannot be found before it was lost; the score falls linearly to 0 at 30 days.
* If the best match is **≥ 70 %**, both reports automatically become 🔵 *Matched*.

**How the weights were chosen:** we tried several weight sets on the synthetic data and kept the best one.
Text gets the highest weight because the description carries the most information; category gets a low weight
because category words are already inside the text (it would be counted twice).
You can tune the weights live in **Admin → ⚖️ Tune Weights**.

### 4.3 Auto-categorisation (`classifier.py`)

* Pipeline: `text → TF-IDF → classifier → category`.
* Two models are trained and compared: **Multinomial Naive Bayes** and **Logistic Regression**.
* 80 % train / 20 % test split (stratified). The better model is saved and used in the report forms:
  while you type the description, the app shows *"🤖 Suggested category: Electronics (83 % sure)"*.

### 4.4 Hotspot analysis & insights (`analytics.py`)

* **Campus hotspot map** – every building drawn on a campus map, darker blue = more losses,
* **Top hotspots ranking** – each place with its share of losses, busiest time slot and most lost category,
* **Heatmap** location × time slot ("when & where"),
* Peak loss hours and losses by day of week (the peak bar is highlighted in orange),
* Most commonly lost categories, **categories per month**,
* **Return rate** (overall and per category) and **average time to return**,
* Auto-generated text insights, e.g. *"Canteen is the biggest hotspot with 17 % of all losses"*.

### 4.5 Evaluation (`evaluate.py`, Admin → 🧪 Model Evaluation)

**Matching** – the synthetic data contains **150 true pairs** (the same object reported as lost by the owner and
as found by a different person, in different words). For every lost item we rank **all** found items:

* **Top-1 accuracy** = % of lost items whose true partner is ranked #1
* **Top-3 accuracy** = % of lost items whose true partner is in the top 3
* **Ablation study** = remove one factor at a time to show how much each factor helps.

Results on the generated data (`reports/evaluation_report.txt`):

| Setting | Top-1 | Top-3 |
|---|---|---|
| **All factors (our model)** | **90.7 %** | **100 %** |
| Text only (baseline) | 55.3 % | 82.0 % |
| Without text | 86.0 % | 94.7 % |
| Without category | 89.3 % | 97.3 % |
| Without location | 88.7 % | 99.3 % |
| Without colour | 90.7 % | 98.0 % |
| Without time | 71.3 % | 90.0 % |

➡ The multi-factor score is **+35 points better** than text similarity alone. Time and text are the strongest factors.

**Classifier** – accuracy, precision, recall, F1 per category and a confusion matrix (both models ≈ 97.6 % on the
test set).

> ⚠️ Honest note for the report: the data is synthetic and generated from templates, so the classifier accuracy is
> higher than it would be on real, messy student descriptions. With real data we would expect lower numbers.

---

## 5. Synthetic dataset (`generate_data.py`)

420 records = **150 true pairs** (300 records) + 70 lost-only + 50 found-only. Realistic rules:

* busy places (Canteen, Library, Classrooms) have more losses; Sundays are quieter;
* peak hours at 9–10, lunch (12–14) and evening (16–18);
* category-specific hotspots (sports items → Sports Ground, books → Library, ID cards → Bus Stop …);
* the **owner** writes the hidden detail (brand, subject …) but the **finder** does not – the finder uses it
  as the **verification question**;
* the finder sometimes reports a nearby location, a similar colour, a different word for the item
  (*"phone"* vs *"smartphone"*) or finds it 1–3 weeks later – this makes matching realistic, not trivial;
* `random.seed(42)` → the same data every time (reproducible results).

---

## 6. Privacy & safety

* Contact details are **never** shown on public pages (Home, Browse, matches).
* The finder's contact and the place where the item is kept are revealed **only after the correct verification
  answer**. Small typos are accepted (85 % similarity), but only **3 wrong attempts** are allowed per item.
* The form refuses a found report if the secret answer is written inside the public description.
* Input validation: required fields, 10-digit mobile number or valid email, no future dates, length limits,
  only JPG/PNG photos.
* Admin pages are protected by a password (demo only – a real system would use proper user accounts).

---

## 7. Design

* Custom theme (`.streamlit/config.toml` + `ui.py`): navy sidebar, white cards on a light background,
  Inter font, rounded corners.
* All text colours meet **WCAG AA contrast**; status pills use dark text on a light tint
  (🟡 Reported, 🔵 Matched, 🟣 Claimed, 🟢 Returned).
* Charts use one blue colour scale for "how many" and orange only to highlight the peak; the category
  palette was checked to be colour-blind safe.
* Match suggestions are shown as cards with a confidence ring and a bar for every factor, so it is easy to
  explain **why** an item matched.

## 8. Database tables (SQLite)

**items** – `id, report_type (lost/found), item_name, category, description, color, location, date_time,
photo_path, kept_at, reporter_name, contact, verification_question, verification_answer, status, created_at,
returned_at, pair_id`

**claims** – `id, found_item_id, lost_item_id, claimant_name, claimant_contact, answer_given, is_correct,
claimed_at, admin_status (Pending / Returned / Rejected)`

---

## 9. Possible future improvements

* Image similarity using a pre-trained CNN to compare photos.
* Sentence embeddings (e.g. BERT) instead of TF-IDF to understand synonyms better.
* Email / SMS notification when a strong match is found.
* Login with college accounts instead of a demo password.
