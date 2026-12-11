
import streamlit as st
from pathlib import Path

from semantic_rag import refresh_documents
from pdf_reader import read_pdf
from chatbot import get_response


# STEP 1: Page Configuration

st.set_page_config(
    page_title="Tavlish AI Assistant",
    page_icon="🤖",
    layout="wide"
)


# STEP 2: Application Title

st.title("🤖 Tavlish AI Assistant")

st.write(
    "Ask me anything! I can answer general questions "
    "and questions about your PDF documents."
)


# STEP 3: Initialize Chat History

if "messages" not in st.session_state:

    st.session_state.messages = []


# STEP 4: Documents Folder

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"

DOCUMENTS_DIR.mkdir(exist_ok=True)


# STEP 5: Chat Settings

st.sidebar.header("⚙️ Chat Settings")

if st.sidebar.button(
    "🗑️ Clear Chat History",
    use_container_width=True
):

    st.session_state.messages = []

    st.rerun()


# STEP 6: PDF Upload Section

st.sidebar.header("📤 Upload Your PDF")

uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


# STEP 7: Save and Validate Uploaded PDF

if uploaded_file is not None:

    pdf_path = DOCUMENTS_DIR / uploaded_file.name

    try:

        # Check empty upload

        if uploaded_file.size == 0:

            st.sidebar.error(
                "Uploaded PDF is empty."
            )

        elif pdf_path.exists():

            st.sidebar.info(
                "PDF already exists."
            )

        else:

            # Save uploaded PDF

            with open(pdf_path, "wb") as f:

                f.write(uploaded_file.getbuffer())


            # Validate PDF and extract text

            pdf_text = read_pdf(pdf_path)


            # Check readable content

            if not pdf_text.strip():

                raise ValueError(
                    "No readable text found in this PDF."
                )


            # Refresh documents and embeddings

            refresh_success = refresh_documents()

            if not refresh_success:

                raise ValueError(
                    "Document embeddings could not be updated."
                )


            # Upload success messages

            st.sidebar.success(
                "PDF uploaded successfully!"
            )

            st.sidebar.success(
                "Embeddings updated successfully!"
            )


            # Display extracted PDF content

            st.success(
                f"PDF processed successfully: {uploaded_file.name}"
            )

            with st.expander(
                "📄 View Extracted PDF Content"
            ):

                st.text_area(
                    "PDF Content",
                    pdf_text,
                    height=300,
                    key=f"pdf_content_{uploaded_file.name}"
                )


    except FileNotFoundError as e:

        st.sidebar.error(
            f"File Error: {e}"
        )

    except ValueError as e:

        # Remove invalid uploaded file

        if pdf_path.exists():

            pdf_path.unlink()

            refresh_documents()

        st.sidebar.error(
            f"Invalid PDF: {e}"
        )

    except Exception as e:

        # Remove failed upload

        if pdf_path.exists():

            pdf_path.unlink()

            refresh_documents()

        st.sidebar.error(
            f"PDF processing error: {e}"
        )


# STEP 8: Uploaded PDFs Management

st.sidebar.header("📚 Uploaded Documents")

pdf_files = sorted(
    DOCUMENTS_DIR.glob("*.pdf")
)

if pdf_files:

    st.sidebar.write(
        f"Total PDFs: {len(pdf_files)}"
    )

    for pdf_file in pdf_files:

        col1, col2 = st.sidebar.columns([3, 1])

        with col1:

            st.write(f"📄 {pdf_file.name}")

        with col2:

            if st.button(
                "🗑️",
                key=f"delete_{pdf_file.name}",
                help=f"Delete {pdf_file.name}"
            ):

                try:

                    pdf_file.unlink()

                    refresh_documents()

                    st.sidebar.success(
                        f"{pdf_file.name} deleted successfully!"
                    )

                    st.rerun()

                except Exception as e:

                    st.sidebar.error(
                        f"Delete failed: {e}"
                    )

else:

    st.sidebar.info(
        "No PDF documents uploaded yet."
    )


# STEP 9: Display Previous Chat Messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# STEP 10: Chat Input

user_question = st.chat_input(
    "Ask anything..."
)


if user_question:

    # Display user question

    with st.chat_message("user"):

        st.markdown(user_question)


    # Save user question

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })


    # STEP 11: Prepare Conversation History

    history = st.session_state.messages[:-1]


    # STEP 12: Generate AI Response

    with st.spinner(
        "🤖 Tavlish AI is thinking..."
    ):

        try:

            ai_reply, retrieved_info = get_response(
                user_question,
                history
            )

        except Exception as e:

            ai_reply = (
                f"Sorry! Something went wrong: {e}"
            )

            retrieved_info = ""


    # STEP 13: Display AI Response

    with st.chat_message("assistant"):

        st.markdown(ai_reply)


    # Save assistant response

    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_reply
    })


    # STEP 14: Retrieved Document Information

    with st.expander(
        "🔍 View Retrieved Document Information"
    ):

        st.write(retrieved_info)
