
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from knowledge import get_knowledge
from rag import retrieve_information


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
"""


# STEP 4: Generate AI response
def get_response(user_question, chat_history=None):

    if chat_history is None:
        chat_history = []

    # Retrieve document information
    retrieved_info = retrieve_information(user_question)

    # Prepare user prompt
    user_message = f"""
User Question:
{user_question}

Retrieved Document Context:
{retrieved_info}

Instructions:
- If the retrieved context is relevant, use it.
- If it is irrelevant or empty, answer using general knowledge.
- Do not invent facts from documents.
- Answer naturally in Telugu mixed with English.
"""

    # Prepare conversation
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    messages.extend(chat_history[-10:])

    messages.append({
        "role": "user",
        "content": user_message
    })

    # Call Groq API
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.6,
        max_completion_tokens=2048
    )

    ai_reply = response.choices[0].message.content

    return ai_reply, retrieved_info
