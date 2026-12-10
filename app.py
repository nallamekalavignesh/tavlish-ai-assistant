
import streamlit as st

from chatbot import get_response



# STEP 1: Page configuration
st.set_page_config(
    page_title="Tavlish AI Assistant",
    page_icon="🤖"
)


# STEP 2: Application title
st.title("🤖 Tavlish AI Assistant")

st.write(
    "Ask me anything! I can answer general questions "
    "and questions about your PDF documents."
)


# STEP 3: Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# STEP 4: Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# STEP 5: Chat input
user_question = st.chat_input("Ask anything...")


if user_question:

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_question)

    # Save current question
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    # STEP 6: Generate AI response
    with st.spinner("Tavlish AI is thinking..."):

        try:

            # Previous conversation history
            history = st.session_state.messages[:-1]

            ai_reply, retrieved_info = get_response(
                user_question,
                history
            )

        except Exception as e:

            ai_reply = f"Sorry! Something went wrong: {e}"
            retrieved_info = ""

    # STEP 7: Display AI response
    with st.chat_message("assistant"):
        st.markdown(ai_reply)

    # Save AI response
    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_reply
    })

    # STEP 8: Display retrieved information
    with st.expander("View Retrieved Document Information"):
        st.write(retrieved_info)
