# 🎬 CineMatch

### Discover your next favorite movie with AI-powered recommendations.

CineMatch is an intelligent movie recommendation platform that helps users discover movies based on their preferences, favorite films, genres, release years, and natural-language requests.

Powered by Machine Learning and a locally running Large Language Model (LLM), CineMatch combines recommendation algorithms with AI to deliver personalized movie suggestions.

---

## ✨ Features

- **AI-Powered Recommendations:** Describe what you want to watch using natural language.
- **Content-Based Filtering:** Discover movies with similar genres and characteristics.
- **Collaborative Filtering:** Generate recommendations based on user rating patterns.
- **Hybrid Recommendation System:** Combine multiple recommendation techniques.
- **Movie Search:** Search for movies by title and discover similar films.
- **Personal Watchlist:** Save and remove favorite movies with persistent storage.
- **Movie Posters:** Retrieve movie posters and artwork using The Movie Database (TMDB) API.
- **Bilingual AI Understanding:** Translate natural-language requests into structured movie preferences.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, Pandas, NumPy |
| Recommendation Algorithms | Cosine Similarity, Content-Based Filtering, Collaborative Filtering |
| AI / LLM | Ollama, Qwen 2.5 |
| Backend | FastAPI |
| Frontend | Streamlit |
| External API | TMDB API |
| Data Storage | JSON |
| Dataset | MovieLens |

---

## 🏗️ Project Architecture

CineMatch consists of three main components:

**1. Recommendation Engine**
- Processes movie and rating datasets.
- Calculates movie similarities.
- Generates content-based, collaborative, and hybrid recommendations.

**2. AI Translator**
- Uses a locally hosted LLM through Ollama.
- Converts natural-language requests into structured preferences.
- Passes the extracted preferences to the recommendation engine.

**3. Application Interface**
- Streamlit provides the user interface.
- FastAPI handles backend requests.
- TMDB provides movie posters.
- JSON storage maintains the user's watchlist.

---

## 📂 Project Structure

```text
CineMatch/
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── recommender.py
│   └── ai_translator.py
│
├── data/
│   └── watchlist.json
│
├── notebooks/
│   └── evaluation.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12
- Git
- Ollama
- Qwen 2.5 (3B)
- A TMDB API Read Access Token

### 1. Clone the repository

```bash
git clone https://github.com/omarahmed3954-svg/CineMatch
cd CineMatch
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure TMDB credentials

Create a Streamlit secrets file in:

```text
frontend/.streamlit/secrets.toml
```

Add your TMDB access token:

```toml
TMDB_ACCESS_TOKEN = "YOUR_TMDB_ACCESS_TOKEN"
```

Never commit your secrets or API credentials to GitHub.

### 5. Set up Ollama

Install Ollama and download the required model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before using the AI recommendation feature.

### 6. Run the backend

From the project root:

```bash
uvicorn backend.main:app --reload
```

The API documentation will be available at:

http://127.0.0.1:8000/docs

### 7. Run the frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/app.py
```

CineMatch will open in your browser.

---

## 🧠 Recommendation System

CineMatch combines three recommendation approaches:

- **Content-Based Filtering:** Uses movie genres and release years to calculate similarities.
- **Collaborative Filtering:** Uses user-item rating patterns and cosine similarity.
- **Hybrid Filtering:** Combines content, collaborative, and popularity-based recommendations.

The AI translator allows users to express their preferences naturally instead of manually selecting every filter.

---

## 🔮 Future Improvements

- Expand the movie dataset to include more recent releases.
- Integrate live movie discovery and trending content.
- Improve recommendation accuracy through further evaluation.
- Deploy CineMatch as a publicly accessible web application.
- Expand personalization and user features.

---

## 👩‍💻 About the Project

CineMatch is a personal AI and Machine Learning project developed to explore recommendation systems, natural-language processing, API development, and interactive application design.

The goal is to combine traditional recommendation algorithms with modern AI capabilities to create a more intuitive movie discovery experience.

**Made with Python, Machine Learning, and a love for movies. 🎬**
