# import streamlit as st
# from rag.llm import generate_answer
# st.set_page_config(
#     page_title="Sales Analitics AI")
# st.title("Sales Analitics AI")
# query=st.text_input("Ask your Question")
# if st.button("Generate Button"):
#     if query:
#         answer=generate_answer(query)
#         st.write(answer)

import streamlit as st

st.title("Hello Streamlit")

st.write("If you can see this, Streamlit is working correctly.")