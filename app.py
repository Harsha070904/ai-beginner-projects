import streamlit as st

from chatbot import find_matching_answer, load_faq_data


WELCOME_MESSAGE = (
    "Hello! I'm your FAQ chatbot. Ask me about orders, shipping, payments, "
    "returns, or other store questions."
)


st.set_page_config(page_title="Simple FAQ Chatbot", page_icon="💬")
st.title("Simple FAQ Chatbot")
st.write("Ask a question and I’ll look for a matching answer in the FAQ list.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

try:
    faq_data = load_faq_data()
except (OSError, ValueError) as error:
    st.error(f"I couldn't load the FAQ data. Please check faq_data.json. Details: {error}")
    st.stop()

user_question = st.chat_input("Type your question here")

if user_question:
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )
    answer = find_matching_answer(user_question, faq_data)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])