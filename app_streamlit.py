# # add temporarily at top of app_streamlit.py for debugging
# import os
# from pathlib import Path
# print("CWD:", os.getcwd())
# print("Files in CWD:", os.listdir(os.getcwd()))
# print("Files next to app file:", list(Path(__file__).resolve().parent.iterdir()))

# # app_streamlit.py
# import streamlit as st
# import pandas as pd
# from inference import predict_texts

# st.set_page_config(page_title="SMS Fraud Detect Model", page_icon="🤖")
# st.title("SMS Fraud Detection Classifier")
# st.write("Paste a message and get prediction.")

# # with st.expander("How to use"):
# #     st.markdown(
# #         "- Place **model.pkl** and **vectorizer.pkl** in the same folder as this file.\n"
# #         "- These should be exported from your Colab notebook using joblib.dump().\n"
# #         "- Then run: `pip install -r requirements.txt` and `streamlit run app_streamlit.py`."
# #     )

# user_text = st.text_area("Enter text", height=140, placeholder="Type a message...")

# if st.button("Predict"):
#     if not user_text.strip():
#         st.warning("Please enter some text.")
#     else:
#         try:
#             preds, probs = predict_texts([user_text])
#             pred = preds[0]
#             st.success(f"Prediction: **{pred}**")
#             if probs is not None:
#                 df = pd.DataFrame([probs[0]])
#                 df.index = ["probabilities"]
#                 st.dataframe(df, use_container_width=True)
#         except FileNotFoundError as e:
#             st.error("Missing model files. Please add **model.pkl** and **vectorizer.pkl** next to this script.")
#         except Exception as e:
#             st.exception(e)
import streamlit as st
from inference import predict_texts

st.title("📩 Spam Classifier")

user_text = st.text_input("Enter a message:")

if user_text:
    preds, probs = predict_texts([user_text])
    
    label_map = {0: "Not Spam", 1: "Spam"}
    final_pred = label_map[preds[0]]
    
    st.success(f"Prediction: **{final_pred}**")
    st.write(f"Confidence: {probs[0][preds[0]]:.2f}")
