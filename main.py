import os
from pathlib import Path

import json
import requests
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from datasets import load_dataset
import yfinance as yf


# Load keys from .env file
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "financial_advisory_clients.csv"


if not CSV_FILE.exists():
    DATA_DIR.mkdir(exist_ok=True)

    # Load data from Hugging Face dataset
    ds = load_dataset("Finance-Agentic-AI/Financial-Advisory-Clients")
    ds["train"].to_csv(CSV_FILE, index=False)

    print(f"Dataset saved to {CSV_FILE}")
else:
    pass
    # print(f"CSV file already exists at {CSV_FILE}. Skipping download.")



# Utility functions

def enter_customer_details(age, income, risk_appetite, financial_goals):
    """Collects and prints customer financial details."""
    print(f"Customer Details:")
    print(f"  Age: {age}")
    print(f"  Income: ${income:,.2f}")
    print(f"  Risk Appetite: {risk_appetite}")
    print(f"  Financial Goals: {financial_goals}")

# Example
# enter_customer_details(age=35, income=75000, risk_appetite="Medium", financial_goals="Retirement savings")



# To interact with financial data APIs, we need an API key.
# we can store these keys securely in Colab Secrets, similar to how OPENAI_API_KEY

## Alpha Vantage API

def get_alpha_vantage_api_key():
    # Assuming you've saved your Alpha Vantage API key in Colab Secrets as 'ALPHA_VANTAGE_API_KEY'
    try:
        return os.environ['ALPHA_VANTAGE_API_KEY']
    except Exception:
        print("Alpha Vantage API key not found in Colab secrets. Please add it.")
        return None

def get_stock_data_alpha_vantage(symbol, api_key):
    if not api_key:
        return None

    # Example: Get daily time series data
    url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED&symbol={symbol}&apikey={api_key}'
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        return data
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data from Alpha Vantage: {e}")
        return None


## Yahoo Finance API

def get_yahoo_finance_data(symbol, period="1mo"):
    """Fetches historical data for a given stock symbol from Yahoo Finance.

    Args:
        symbol (str): The stock ticker symbol (e.g., 'AAPL', 'MSFT').
        period (str, optional): The period over which to retrieve data.
                                  Valid options include '1d', '5d', '1mo', '3mo', '6mo',
                                  '1y', '2y', '5y', '10y', 'ytd', 'max'. Defaults to '1mo'.

    Returns:
        pandas.DataFrame: A DataFrame containing the historical stock data,
                          or None if an error occurs.
    """
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period)
        if hist.empty:
            print(f"No data found for {symbol} for the period {period}.")
            return None
        return hist
    except Exception as e:
        print(f"Error fetching data for {symbol} from Yahoo Finance: {e}")
        return None

# Example usage:
# Fetch historical data for Apple (AAPL) for the last 3 months
# apple_data = get_yahoo_finance_data('AAPL', period='3mo')
# if apple_data is not None:
#     print("Apple (AAPL) data for the last 3 months (first 5 rows):")
#     print(apple_data.head())

# Fetch historical data for a different stock, e.g., Tesla (TSLA) for 1 year
# tesla_data = get_yahoo_finance_data('TSLA', period='1y')
# if tesla_data is not None:
#     print("\nTesla (TSLA) data for the last 1 year (last 5 rows):")
#     print(tesla_data.tail())



# Example usage:
# Fetch historical data for Apple (AAPL) for the last 3 months
# apple_data = get_yahoo_finance_data('AAPL', period='3mo')
# if apple_data is not None:
#     print("Apple (AAPL) data for the last 3 months (first 5 rows):")
#     print(apple_data.head())





# 1. CLIENT PROFILE ANALYSIS & CLUSTERING
def load_client_profiles(csv_path=CSV_FILE):
    """Loads and inspects the client base dataset."""
    try:
        df = pd.read_csv(csv_path)
        print(f"Successfully loaded profiles for {len(df)} clients.")
        return df
    except Exception as e:
        print(f"Error loading client data: {e}")
        return None

def extract_client_context(df, client_id):
    """
    Extracts explicit financial parameters from the dataset for a single user
    to ground the LLM's risk logic.
    """
    print(f"Attempting to extract client context for client_id: {client_id}")

    if 'client_id' not in df.columns:
        print("Error: 'client_id' column not found in the DataFrame.")
        # Fallback to index if 'client_id' column is missing
        if not df.empty:
            fallback_client_id_index = df.index[0] # Using the actual index of the first row
            print(f"Warning: 'client_id' column missing. Using first row by index {fallback_client_id_index}.")
            client_row = df.iloc[[0]] # Use iloc with 0 to get the first row by integer position
            if client_row.empty:
                raise ValueError(f"Client profile context not found and no fallback possible (df empty).")
        else:
            raise ValueError(f"Client profile context not found and no fallback possible (df empty).")
    else:
        print(f"'client_id' column exists. Dtype: {df['client_id'].dtype}")
        if not df['client_id'].empty:
            print(f"First 5 client_id values: {df['client_id'].head().tolist()}")
        else:
            print("'client_id' column is empty.")

        # First attempt to find the client with the provided client_id
        client_row = df[df['client_id'] == client_id]

        if client_row.empty:
            # Fallback: if the provided client_id is not found, use the first available client_id from the column
            if not df['client_id'].empty:
                fallback_client_id = df['client_id'].iloc[0]
                print(f"Warning: Client ID {client_id} not found. Using first available client ID from column: {fallback_client_id}")
                client_row = df[df['client_id'] == fallback_client_id]
            else:
                # If 'client_id' column is empty, try to use the first row by index if DataFrame is not empty
                if not df.empty:
                    fallback_client_id_index = df.index[0]
                    print(f"Warning: Client ID {client_id} not found and 'client_id' column is empty. Using first row by index {fallback_client_id_index}.")
                    client_row = df.iloc[[0]]
                else:
                    raise ValueError(f"Client profile context not found and no fallback possible (df empty).")

    if client_row.empty: # Final check after all fallback attempts
        raise ValueError(f"Client profile context not found even after fallback attempts.")

    client_data = client_row.to_dict(orient='records')[0]

    # Construct a standardized profile summary for the RAG context
    profile_summary = (
        f"Age: {client_data.get('age', 'N/A')}, "
        f"Annual Income: ${client_data.get('annual_income', 'N/A')}, "
        f"Risk Tolerance: {client_data.get('risk_tolerance', 'Moderate')}, "
        f"Investment Goals: {client_data.get('investment_goal', 'Retirement Planning')}, "
        f"Current Net Worth: ${client_data.get('net_worth', 'N/A')}"
    )
    return profile_summary, client_data.get('risk_tolerance', 'Moderate')



# (RAG) PIPELINE
def construct_market_context(symbol, period="3mo"):
    """
    Fetches real-time financial data using your existing yfinance function
    and condenses it into text context for the prompt.
    """
    # Utilizing your pre-defined get_yahoo_finance_data function
    hist = get_yahoo_finance_data(symbol, period=period)
    if hist is None or hist.empty:
        return f"Unable to fetch recent market data for symbol: {symbol}."

    latest_close = hist['Close'].iloc[-1]
    high_period = hist['High'].max()
    low_period = hist['Low'].min()

    context = (
        f"Recent market data for {symbol} over the last {period}:\n"
        f"- Current Last Closing Price: ${latest_close:.2f}\n"
        f"- Period High Boundary: ${high_period:.2f}\n"
        f"- Period Low Boundary: ${low_period:.2f}\n"
    )
    return context



# COMPLIANCE GUARDRAILS FILTER (Factual Verification)
def enforce_compliance_guardrails(advice_text):
    """
    Appends mandatory financial disclosures and audits output to ensure it matches
    regulatory compliance guidelines outlined in the technical proposal.
    """
    mandatory_disclaimer = (
        "\n\n[REGULATORY DISCLAIMER]: This response is powered by automated AI intelligence "
        "and is intended purely for domain reasoning and educational context. This does not constitute "
        "legal financial advisory or explicit investment solicitation. Past market performance is "
        "non-indicative of future guarantees. Please consult a registered fiduciary before executing trades."
    )

    # Anti-hallucination phrase screening
    hallucination_triggers = ["guaranteed returns", "zero risk", "risk-free wealth", "get rich quick"]
    for trigger in hallucination_triggers:
        if trigger in advice_text.lower():
            advice_text = advice_text.lower().replace(
                trigger, "[REDACTED: Statement violated compliance guardrails regarding absolute market certainty]"
            )

    return advice_text + mandatory_disclaimer




# CORE ADVISORY SYNTHESIS ENGINE
def generate_personalized_advice(client_id, ticker_symbol, user_query):
    """
    Executes Query Analysis -> Data Retrieval -> Profile Alignment -> Guardrails Synthesis
    """
    client_df = load_client_profiles()
    if client_df is None:
        return "Failed to initialize personalized profile context."

    # 1. Fetch Client Profile
    profile_str, risk_level = extract_client_context(client_df, client_id)

    # 2. Fetch Real-time Vector/Market context
    market_str = construct_market_context(ticker_symbol)

    # Initialize the OpenAI client
    client = OpenAI()

    # 3. LLM Prompt
    system_prompt = (
        "You are an elite, domain-specific AI Financial Advisor specializing in goal-based portfolio planning. "
        "Your task is to provide objective wealth management advice grounded strictly on the client's profiling data "
        "and real-time market data inputs. Explain your reasoning using visible structural decision-tree logic."
    )

    user_prompt = f"""
    [CLIENT FINANCIAL PROFILE]
    {profile_str}

    [VERIFIED MARKET DATA]
    {market_str}

    [USER QUERY]
    {user_query}

    Generate an advisory analysis mapping out asset alignment, risk adjustments relative to their profile boundaries, and detailed reasoning.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # Utilizing GPT-4 architecture as per technical specs
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3 # Low temperature to mitigate model hallucinations
        )

        raw_advice = response.choices[0].message.content

        # 4. Filter output through Compliance and Audit Layers
        final_compliant_advice = enforce_compliance_guardrails(raw_advice)
        return final_compliant_advice

    except Exception as e:
        return f"An error occurred during advice generation: {e}"



# TEST RUN / VERIFICATION
# Example query aligning with your presentation outline: "Should I invest in ETFs this year?"
if __name__ == "__main__":
    # Test using mock Index 0 from your client database and Apple (AAPL) data
    test_client_id = 1 # Changed from 0 to 1
    target_ticker = "AAPL"
    query = "Should I rebalance a significant chunk of my capital into this asset considering my long-term goals?"

    print("--- Executing AI Financial Advisor Pipeline ---")
    advisory_output = generate_personalized_advice(test_client_id, target_ticker, query)
    print(advisory_output)