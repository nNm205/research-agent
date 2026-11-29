import os
import json
from dotenv import load_dotenv

from openai import OpenAI

from tools import (
    TOOL_DEFINITIONS, 
    search_papers,
    get_paper_details
)

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
model = os.getenv("GROQ_MODEL")

SYSTEM_PROMPT = """
You are an AI research assistant.

Use search_papers when searching for papers.
Use get_paper_details when detailed information
about a specific paper is requested.

Only report information returned by the tools.
Do not invent papers or paper details.

Clearly indicate that the database is a demo dataset.
If the requested information is unavailable,
explain the limitation to the user.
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

        if not isinstance(arguments, dict):
            raise ValueError("Invalid arguments")

        # Execute the search_papers tool
        if item.name == "search_papers":
            query = arguments.get("query")

            if set(arguments) != {"query"}:
                raise ValueError("Expected only the query argument")

            if not isinstance(query, str):
                raise ValueError("Query must be a string")

            result = search_papers(query=query)

        # Execute the get_paper_details tool
        elif item.name == "get_paper_details":
            paper_id = arguments.get("paper_id")

            if set(arguments) != {"paper_id"}:
                raise ValueError("Expected only the paper_id argument")

            if not isinstance(paper_id, str):
                raise ValueError("Paper ID must be a string")

            result = get_paper_details(paper_id=paper_id)

        # Handle unknown tools
        else:
            raise ValueError(f"Unknown tool: {item.name}")

        # Create a successful observation
        observation = {
            "success": True,
            "data": result
        }
        
    except (ValueError, TypeError) as error: 
        # Create a error observation
        observation = {
            "success": False,
            "error": str(error)
        }

    print(f"[Observation] {json.dumps(observation, ensure_ascii=False, indent=2)}")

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