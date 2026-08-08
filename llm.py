from groq import Groq
from dotenv import load_dotenv
import os
from rag.retrieve import retrieve

load_dotenv()

client=Groq(
    api_key=os.getenv("GROQ_API_KEY")
)
print("Groq Client created Successfully")

def generate_answer(query):

    context = retrieve(query)
    context_text = "\n\n".join(context)

    prompt=f"""
You are a Sales Analitics AI Assistance
Use only the information below to answer the question
context:
{context_text}
Question:
{query}
Answer:
"""

    response=client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]

    )
    return response.choices[0].message.content



