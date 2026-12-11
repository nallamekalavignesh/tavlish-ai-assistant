
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from knowledge import get_knowledge
from semantic_rag import semantic_search


# STEP 1: Load API key

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# STEP 2: Connect to Groq

client = Groq(api_key=api_key)


# STEP 3: Load project knowledge

knowledge = get_knowledge()

SYSTEM_PROMPT = f"""
You are Tavlish AI Assistant.

Developer: {knowledge['developer']}
Project: {knowledge['project_name']}

Your responsibilities:

1. Answer general questions using your AI knowledge.
2. Answer document-related questions using retrieved PDF/TXT context.
3. Explain concepts in simple Telugu mixed with English.
4. Be friendly and beginner-friendly.
5. Give examples whenever useful.
6. Never invent information from documents.
7. If document information is unavailable,
   answer using general knowledge when appropriate.
8. Clearly distinguish document information
   from general knowledge.
9. Maintain conversation continuity.
10. Understand follow-up questions using previous messages.
"""


# STEP 4: Generate AI response

def get_response(user_question, chat_history=None):

    if chat_history is None:
        chat_history = []


    # STEP 5: Prepare retrieval query

    retrieval_query = user_question

    follow_up_words = [
        "it", "its", "they", "them",
        "this", "that", "these", "those",
        "their", "he", "she"
    ]

    question_words = user_question.lower().split()

    is_follow_up = any(
        word.strip(".,?!") in follow_up_words
        for word in question_words
    )


    # Find previous user question

    if is_follow_up:

        for message in reversed(chat_history):

            if message["role"] == "user":

                previous_question = message["content"]

                retrieval_query = (
                    previous_question + " " + user_question
                )

                break


    # STEP 6: Retrieve document information

    retrieved_info = semantic_search(retrieval_query)


    # STEP 7: Prepare user prompt

    user_message = f"""
User Question:
{user_question}

Retrieval Query:
{retrieval_query}

Retrieved Document Context:
{retrieved_info}

Instructions:
- Understand the current question using previous conversation history.
- If the user uses words like it, he, she, that, or this,
  identify the reference from previous messages.
- If the retrieved context is relevant, use it.
- If it is irrelevant or empty, answer using general knowledge.
- Do not invent facts from documents.
- Answer naturally in Telugu mixed with English.
- Maintain conversation continuity.
- Clearly distinguish document information from general knowledge.
"""


    # STEP 8: Prepare conversation

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Include previous 10 messages

    messages.extend(chat_history[-10:])


    # Add current user question

    messages.append({
        "role": "user",
        "content": user_message
    })


    # STEP 9: Call Groq API

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.6,
        max_completion_tokens=2048
    )


    # STEP 10: Extract AI response

    ai_reply = response.choices[0].message.content

    return ai_reply, retrieved_info
