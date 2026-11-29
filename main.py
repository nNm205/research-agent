import os
from dotenv import load_dotenv

from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
model = os.getenv("GROQ_MODEL")

response = client.responses.create(
    model=model,
    instructions="You are a helpful AI research assistant",
    input=[
        {"role": "user", "content": "What is Retrieval-Augmented Generation?"}
    ]
)

print(response.model_dump_json(indent=2))