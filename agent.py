import json

from openai import OpenAI

from tool_registry import ToolRegistry

class Agent:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        registry: ToolRegistry,
        system_prompt: str,
        max_steps: int = 8
    ):
        if max_steps < 1:
            raise ValueError("max_steps must be a positive")
        
        self.client = client
        self.model = model
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, user_query: str) -> str:
        if not user_query.strip():
            raise ValueError("User query must not be empty")

        messages = [
            {"role": "user", "content": user_query}
        ]

        tools = self.registry.get_definitions()

        # Agent Loop
        for step in range(1, self.max_steps + 1):
            print(f"\n{'=' * 100}")
            print(f"[Agent Step {step}/{self.max_steps}]")
            print(f"{'=' * 100}")

            # 1. Ask the LLM to decide the next action
            response = self.client.responses.create(
                model=self.model,
                instructions=self.system_prompt,
                input=messages,
                tools=tools,
                tool_choice="auto"
            )

            # Check whether the model response completed
            if response.status != "completed":
                return (
                    f"Agent stopped: model response status is {response.status}"
                )

            # 2. Preserve model output in the context
            messages.extend(response.output)

            # 3. Extract function calls
            tool_calls = [
                item 
                for item in response.output
                if item.type == "function_call"
            ]

            # 4. Stop if the model returns a final answer
            if not tool_calls:
                if not response.output_text.strip():
                    return "Agent stopped without a text answer."

                print("\n[Agent Finished]")
                return response.output_text

            # Reserve enough iterations for interpreting results
            if step == self.max_steps:
                break

            # 5. Execute every requested tool
            for tool_call in tool_calls:
                print(f"\n[Tool Call] {tool_call.name}")
                print(f"[Arguments] {tool_call.arguments}")

                observation = self.registry.execute(
                    name=tool_call.name,
                    raw_arguments=tool_call.arguments
                )

                print(
                    "[Observation]",
                    json.dumps(observation, ensure_ascii=False, indent=2)
                )

                # 6. Update the agent context
                messages.append({
                    "type": "function_call_output",
                    "call_id": tool_call.call_id,
                    "output": json.dumps(observation, ensure_ascii=False)
                })

            # 7. Continue to the next iteration
        
        print("\n[Agent Stopped] Maximum steps reached")

        return (
            f"Agent could not finish the task within {self.max_steps} model calls."
        )