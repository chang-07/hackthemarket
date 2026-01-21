# PROJECT BLUEPRINT: Sentiment-Filtered Momentum Bot

## 1. Project Context
- **Goal:** Build an intraday trading bot that identifies price "breakouts" and validates them using AI sentiment analysis.
- **Trigger:** Intraday price momentum > 2% from the daily opening price.
- **Validation:** Use Gemini 2.0 Flash to analyze the last 5 headlines for the ticker to ensure the move is "Sustainable" (e.g., earnings beat, new contract) rather than "Noise" (e.g., social media hype, macro drift).

---

## 2. File Structure
- `.env`: API Key storage.
- `config.py`: Global constants and hyperparameters.
- `scanner.py`: Technical analysis and data fetching via `yfinance`.
- `analysis.py`: LLM reasoning via `google-generativeai`.
- `main.py`: The execution orchestrator.

---

## 3. Implementation Details

### File: .env
GEMINI_API_KEY=YOUR_KEY_HERE

### File: config.py
import os
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = 'gemini-2.0-flash'
MOMENTUM_THRESHOLD = 0.02
SENTIMENT_THRESHOLD = 0.4
TICKERS = ["AAPL", "NVDA", "TSLA", "AMD", "MSFT", "GOOGL", "AMZN", "META"]

### File: scanner.py
import yfinance as yf
import pandas as pd

def get_momentum_leads(tickers, threshold):
    data = yf.download(tickers, period="1d", interval="15m", group_by='ticker', progress=False)
    leads = []
    for ticker in tickers:
        try:
            df = data[ticker] if len(tickers) > 1 else data
            if df.empty: continue
            change = (df['Close'].iloc[-1] - df['Open'].iloc[0]) / df['Open'].iloc[0]
            if change >= threshold:
                leads.append({"symbol": ticker, "change": change, "price": df['Close'].iloc[-1]})
        except: continue
    return pd.DataFrame(leads)

### File: analysis.py
import google.generativeai as genai
import yfinance as yf
import json
import config

def validate_signal(symbol, model):
    news = yf.Ticker(symbol).news[:5]
    if not news: return {"score": 0, "sustainable": False}
    
    headlines = [n['title'] for n in news]
    prompt = f"Analyze headlines for {symbol}: {headlines}. Return ONLY JSON: {{'score': float (-1 to 1), 'sustainable': bool, 'reasoning': 'string'}}"
    
    try:
        response = model.generate_content(prompt)
        return json.loads(response.text.strip().replace("```json", "").replace("```", ""))
    except:
        return {"score": 0, "sustainable": False}

### File: main.py
import google.generativeai as genai
import config
from scanner import get_momentum_leads
from analysis import validate_signal

def main():
    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel(config.MODEL_NAME)
    
    df = get_momentum_leads(config.TICKERS, config.MOMENTUM_THRESHOLD)
    for _, row in df.iterrows():
        res = validate_signal(row['symbol'], model)
        if res.get('score', 0) >= config.SENTIMENT_THRESHOLD and res.get('sustainable'):
            print(f"🚀 BUY: {row['symbol']} (+{row['change']:.2%}) | {res.get('reasoning')}")

if __name__ == "__main__":
    main()
