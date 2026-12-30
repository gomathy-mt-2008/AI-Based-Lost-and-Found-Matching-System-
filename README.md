# AI-Based Lost and Found Matching System

## Overview
The **AI-Based Lost and Found Matching System** is a lightweight, fully local Python web application that automatically matches lost item reports with found item reports. Instead of relying on paid external APIs, it uses a transparent, hybrid scoring engine built with open-source NLP and machine learning libraries (`scikit-learn`, `pandas`, `numpy`, and `Streamlit`).

## Features
- **Hybrid AI Matching Engine**: Combines TF-IDF text vectorization (word & bigram cosine similarity) with category exact matching, color alignment, location similarity, and exponential date-proximity decay.
- **Interactive Streamlit UI**:
  - **Find Matches**: Search using an existing report or enter a custom item description.
  - **Report Item**: Log new lost or found items directly into the CSV database with instant match suggestions.
  - **Auto-Match Scanner**: Batch-scan the entire database to surface top lost-to-found pairs.
  - **Browse Database**: Filter records by category and export results to CSV.
  - **Analytics**: View live item counts, category distributions, and match statistics.
- **Tunable Weights**: Adjust the importance of text, category, color, location, and date directly from the sidebar.
- **Ready-to-Run Sample Data**: Ships with pre-generated `lost_items.csv` and `found_items.csv` datasets (plus a standalone generator script).

## Tech Stack
- **Language**: Python 3.9+
- **Frontend / UI**: Streamlit
- **Data Processing**: pandas, NumPy
- **NLP / ML**: scikit-learn (`TfidfVectorizer`, `cosine_similarity`)

## Project Structure
```text
ai_lost_and_found_system/
├── app.py                  # Main Streamlit web application
├── matcher.py              # Hybrid AI similarity & ranking engine
├── data_generator.py       # Synthetic CSV dataset generator
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── data/
    ├── lost_items.csv      # Sample lost item reports
    └── found_items.csv     # Sample found item reports
```

## Setup & Run Commands
1. **Extract the ZIP archive** and navigate into the project folder:
   ```bash
   cd ai_lost_and_found_system
   ```
2. **(Optional) Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the application**:
   ```bash
   streamlit run app.py
   ```
5. *(Optional)* **Regenerate sample data** at any time:
   ```bash
   python data_generator.py
   ```
