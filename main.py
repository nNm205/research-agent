import os
import json
from dotenv import load_dotenv

from openai import OpenAI

from tools import TOOL_DEFINITIONS, search_papers

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
model = os.getenv("GROQ_MODEL")

SYSTEM_PROMPT = """
You are an AI research assistant.
Use the available tools to find papers.
Only report papers returned by the tools.
Clearly indicate that the database is a demo dataset.
Do not invent papers.
"""

user_query = input("You: ")

messages = [
    {"role": "user", "content": user_query}
]

# Step 1. Ask the LLM what to do.
response = client.responses.create(
    model=model,
    instructions=SYSTEM_PROMPT,
    input=messages,
    tools=TOOL_DEFINITIONS
)

# Step 2. Preserve model output items.
messages.extend(response.output)

# Step 3. Detect and extract tool calls.
tool_called = False

for item in response.output:
    if item.type != "function_call":
        continue 

    tool_called = True

    print(f"\n[Tool Call] {item.name}")
    print(f"[Arguments] {item.arguments}")

    try:
        arguments = json.loads(item.arguments)

        if item.name != "search_papers":
            raise ValueError("Unknown tool")

        if not isinstance(arguments, dict):
            raise ValueError("Invalid arguments")

        query = arguments.get("query")

        if not isinstance(query, str):
            raise ValueError("Query must be a string")

        result = search_papers(query=query)

        observation = {
            "success": True,
            "data": result
        }
        
    except (ValueError, TypeError) as error: 
        observation = {
            "success": False,
            "error": str(error)
        }

    print(f"[Observation] {observation}")

    # Step 4. Return the tool result to the LLM
    messages.append({
        "type": "function_call_output",
        "call_id": item.call_id,
        "output": json.dumps(observation, ensure_ascii=False)
    })

# Step 5. Generate the final answer.
if tool_called:
    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=messages
    )

print(f"\nAssistant: {response.output_text}")