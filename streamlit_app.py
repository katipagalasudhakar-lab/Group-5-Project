import streamlit as st

from main import generate_personalized_advice


st.set_page_config(page_title="AI Financial Advisor", page_icon="💼", layout="wide")

st.title("AI Financial Advisor")
st.write("Enter the client profile details and the market query to generate personalized financial guidance.")

with st.form("advice_form"):
    client_id = st.number_input("Client ID", min_value=1, step=1, value=1)
    target_ticker = st.text_input("Target Ticker", value="AAPL", placeholder="e.g. AAPL")
    query = st.text_area(
        "Query",
        value="Should I rebalance a significant chunk of my capital into this asset considering my long-term goals?",
        height=150,
    )

    submitted = st.form_submit_button("Generate Advice")

if submitted:
    if not target_ticker.strip():
        st.error("Please enter a stock ticker symbol.")
    elif not query.strip():
        st.error("Please enter a query to analyze.")
    else:
        with st.spinner("Analyzing the client profile and market context..."):
            advice = generate_personalized_advice(
                client_id=int(client_id),
                ticker_symbol=target_ticker.strip().upper(),
                user_query=query.strip(),
            )

        st.success("Advice generated successfully.")
        st.markdown("### Personalized Advice")
        st.write(advice)
        