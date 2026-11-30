from dataclasses import dataclass
from typing import Any, Callable
from pydantic import BaseModel, ValidationError

class ToolExecutionError(Exception):
    def __init__(
        self,
        error_type: str,
        message: str
    ):
        super().__init__(message)
        self.error_type = error_type

@dataclass
class Tool:
    name: str
    description: str
    input_schema: type[BaseModel]
    handler: Callable[..., Any]

    def to_definition(self) -> dict:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema.model_json_schema(),
            "strict": True
        }

class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered"
            )

        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")

        return self._tools[name]

    def get_definitions(self) -> list[dict]:
        return [
            tool.to_definition()
            for tool in self._tools.values()
        ]

    def execute(
        self, 
        name: str, 
        raw_arguments: str
    ) -> dict:
        try:
            # 1. Find the registered tool
            tool = self.get(name)

            # 2. Parse JSON and validate arguments
            validated = tool.input_schema.model_validate_json(
                raw_arguments
            )

            # 3. Convert validated arguments to dictionary
            arguments = validated.model_dump()

            # 4. Execute the corresponding Python function
            result = tool.handler(**arguments)

            # 5. Return a successful observation
            return {
                "success": True,
                "data": result
            }

        except ValidationError as e:
            return {
                "success": False,
                "error_type": "validation_error",
                "error": str(e)
            }

        except ToolExecutionError as e:
            return {
                "success": False,
                "error_type": e.error_type,
                "error": str(e)
            } 

        except ValueError as e:
            return {
                "success": False,
                "error_type": "tool_error",
                "error": str(e)
            }
        