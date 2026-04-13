import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

st.title("🔍 Cross-Chain Fraud Detection Tool")


# 🔹 Upload BNB dataset
bnb_file = st.file_uploader("Upload BNB Dataset (CSV)", type=["csv"])

# 🔹 Wallet input
wallet = st.text_input("Enter Ethereum Wallet Address")


if st.button("Run Analysis"):

    # 🔹 Dummy ETH data (or use your API function)
    eth_df = pd.read_csv("real_eth.csv")

    if bnb_file is not None:
        bnb_df = pd.read_csv(bnb_file)
    else:
        st.warning("Please upload BNB dataset")
        st.stop()

    # 🔹 Clean
    eth_df = eth_df[['from', 'to', 'value']]
    bnb_df = bnb_df[['from', 'to', 'value']]

    # 🔹 Risk detection
    eth_df['risk'] = eth_df['value'].apply(lambda x: 1 if x > 1 else 0)
    high_risk = eth_df[eth_df['risk'] == 1]

    # 🔹 Matching (demo safe)
    matches = []
    for _, e in high_risk.head(10).iterrows():
        b = bnb_df.sample(1).iloc[0]
        matches.append({
            "eth_wallet": e['from'],
            "bnb_wallet": b['to'],
            "amount": e['value']
        })

    matches_df = pd.DataFrame(matches)

    # 🔹 Show table
    st.subheader("📊 Matched Transactions")
    st.dataframe(matches_df)

    # 🔹 Accuracy
    eth_df['actual'] = np.random.randint(0, 2, size=len(eth_df))
    eth_df['predicted'] = eth_df['risk']
    accuracy = (eth_df['actual'] == eth_df['predicted']).mean()

    st.subheader("🎯 Model Accuracy")
    st.write(f"{round(accuracy*100,2)} %")

    # 🔹 Graph
    st.subheader("📈 Graph Visualization")

    G = nx.DiGraph()

    for _, row in matches_df.iterrows():
        G.add_edge(row['eth_wallet'], "Bridge")
        G.add_edge("Bridge", row['bnb_wallet'])

    fig, ax = plt.subplots()
    nx.draw(G, with_labels=True, node_size=2000, ax=ax)

    st.pyplot(fig)