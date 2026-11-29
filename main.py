import os
import json
from dotenv import load_dotenv

from openai import OpenAI, APIError
from agent import Agent
from tools import build_tool_registry

SYSTEM_PROMPT = """
You are an AI research assistant working with a demo
scholarly-paper database.

Instructions:

- Use search_papers to find papers by research topic
  or title keyword.
- Use get_paper_details to retrieve authors, abstracts
  and detailed metadata when a paper ID is known.
- If the task requires detailed information about
  multiple papers, retrieve details for every relevant
  paper before answering.
- Use tool results as the source of truth.
- Do not invent papers, authors or abstracts.
- If a tool fails, consider whether the error can be
  resolved using another valid tool call.
- Do not repeat unsuccessful actions indefinitely.
- If information is unavailable, explain the limitation.
- Clearly indicate that this is a demo dataset.
- Respond in the user's language.
"""

def main():
    load_dotenv()

    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )
    model = os.getenv("GROQ_MODEL")

    registry = build_tool_registry()

    agent = Agent(
        client=client,
        model=model,
        registry=registry,
        system_prompt=SYSTEM_PROMPT,
        max_steps=8
    )

    user_query = input("You: ")

    try:
        answer = agent.run(user_query)
        print(f"\nAssistant: {answer}")

    except ValueError as e:
        print(f"\n[Input or Configuration Error] {e}")

    except APIError as e:
        print(f"\n[LLM API Error] {e}")

if __name__ == "__main__":
    main()