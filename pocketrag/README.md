# PocketRAG - PocketFM Promo Generator

## Setup

### 1. Go to project folder
```bash
cd pocketrag
```

### 2. Create and activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add successful promo files
Put all successful promos as `.txt` files inside:

`success_promos/`

Example:
- `success_promos/promo1.txt`
- `success_promos/promo2.txt`
- `success_promos/promo3.txt`
- `success_promos/promo4.txt`
- `success_promos/promo5.txt`
- `success_promos/promo6.txt`

### 5. Set OpenAI API key
```bash
export OPENAI_API_KEY="your_api_key_here"
```

Optional model overrides:
```bash
export OPENAI_EMBEDDING_MODEL="text-embedding-3-large"
export OPENAI_CHAT_MODEL="gpt-4o-mini"
```

## Build Index
```bash
python build_index.py
```

This reads all `.txt` files from `success_promos/`, creates embeddings, and stores vectors in `promo_index/`.

## Run Web App
```bash
streamlit run app.py
```

Your browser will open automatically with the **PocketFM Promo Generator** UI.

## App Flow
- Paste full episode script in **Paste episode script**
- Click **Generate Promo**
- View result in **Generated Promo**
- Use **Copy to clipboard** button to copy the generated promo
