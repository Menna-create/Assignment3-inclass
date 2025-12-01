"""
OpenAI-Compatible Function Calling System with Conversation Memory

This module extends the basic tool-calling system with conversation memory,
allowing the system to maintain context between queries.

Author: LLM Assignment Implementation
Date: 2025-12-01
"""

import os
import ast
import operator
import json
from datetime import datetime
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv

# Third-party imports
from openai import OpenAI
import pytz

# Load environment variables from .env file
load_dotenv()

# Import existing tool functions
from tool_calling_basic import (
    calculate, get_current_time, safe_eval_math_expression,
    TOOLS_SCHEMA, execute_tool
)


class ConversationMemory:
    """
    Manages conversation history and context between queries.
    """

    def __init__(self, max_history: int = 10):
        """
        Initialize conversation memory.

        Args:
            max_history: Maximum number of previous messages to keep
        """
        self.messages: List[Dict[str, Any]] = []
        self.max_history = max_history
        self.last_result: Optional[float] = None
        self.last_operation: Optional[str] = None

    def add_system_message(self, content: str):
        """Add a system message to the conversation."""
        self.messages.append({
            "role": "system",
            "content": content
        })

    def add_user_message(self, content: str):
        """Add a user message to the conversation."""
        self.messages.append({
            "role": "user",
            "content": content
        })

    def add_assistant_message(self, content: str, tool_calls: Optional[List] = None):
        """Add an assistant message to the conversation."""
        msg = {
            "role": "assistant",
            "content": content
        }
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)

    def add_tool_message(self, tool_call_id: str, tool_name: str, content: str):
        """Add a tool result message to the conversation."""
        self.messages.append({
            "tool_call_id": tool_call_id,
            "role": "tool",
            "name": tool_name,
            "content": content
        })

    def get_messages(self) -> List[Dict[str, Any]]:
        """Get the conversation history."""
        return self.messages

    def clear(self):
        """Clear the conversation history."""
        self.messages = []
        self.last_result = None
        self.last_operation = None

    def set_last_calculation(self, operation: str, result: float):
        """Store the last calculation for context."""
        self.last_operation = operation
        self.last_result = result

    def get_context_info(self) -> str:
        """Get a summary of the current context."""
        if self.last_result is not None and self.last_operation is not None:
            return f"Previous calculation: '{self.last_operation}' = {self.last_result}"
        return ""


def run_tool_calling_with_memory(
    query: str,
    memory: Optional[ConversationMemory] = None,
    model: Optional[str] = None
) -> str:
    """
    Run the tool-calling workflow with conversation memory.

    Args:
        query: The user's query or question
        memory: ConversationMemory object to maintain context
        model: Optional model name override

    Returns:
        str: The final answer from the LLM after tool execution
    """
    # Initialize memory if not provided
    if memory is None:
        memory = ConversationMemory()

    # Initialize OpenAI client
    client = OpenAI(
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL", "https://api.openai.com/v1")
    )

    model = model or os.getenv("MODEL", "gpt-4")

    # Add context info to the query if we have previous results
    context_info = memory.get_context_info()
    if context_info:
        enhanced_query = f"{query}\n\nContext: {context_info}"
    else:
        enhanced_query = query

    # Prepare messages
    messages = memory.get_messages()

    # Add or update system message with context awareness
    system_msg = {
        "role": "system",
        "content": """You are a helpful assistant with access to tools. Use tools when necessary to answer user questions accurately.

IMPORTANT: Pay attention to the context of previous calculations. If the user refers to "it", "that result", "add to it", etc., they are likely referring to the most recent calculation result mentioned in the context."""
    }

    if not messages:
        messages.append(system_msg)
    else:
        # Update system message to include context awareness
        messages[0] = system_msg

    # Add the current query
    messages.append({
        "role": "user",
        "content": enhanced_query
    })

    print(f"\n{'='*60}")
    print(f"USER QUERY: {query}")
    if context_info:
        print(f"CONTEXT: {context_info}")
    print(f"{'='*60}")

    try:
        # Initial LLM call with tools
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto"
        )

        # Check if the LLM wants to call any tools
        message = response.choices[0].message

        if not message.tool_calls:
            # No tools needed, return direct answer
            answer = message.content or "No response generated."
            print(f"\nDIRECT ANSWER (No tools used):\n{answer}\n")

            # Update memory
            memory.add_user_message(enhanced_query)
            memory.add_assistant_message(answer)

            return answer

        # Process tool calls
        tool_results = []
        calculations_performed = []

        print(f"\nTOOL CALLS DETECTED:")

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"\n  • Calling: {function_name}({function_args})")

            # Execute the tool
            result = execute_tool(function_name, function_args)

            print(f"    Result: {result}")

            # Track calculations for context
            if function_name == "calculate" and result.get("success"):
                calculations_performed.append({
                    "expression": function_args.get("expression", ""),
                    "result": result.get("result", 0)
                })

            # Add tool result to messages
            tool_results.append({
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": function_name,
                "content": json.dumps(result)
            })

        # Add the assistant's message with tool calls to memory
        memory.add_user_message(enhanced_query)
        memory.add_assistant_message(
            message.content or "",
            [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
                for tool_call in message.tool_calls
            ]
        )

        # Add all tool results to memory
        for tool_result in tool_results:
            memory.messages.append(tool_result)

        # Update memory with the last calculation
        if calculations_performed:
            last_calc = calculations_performed[-1]
            memory.set_last_calculation(
                last_calc["expression"],
                last_calc["result"]
            )

        print(f"\n{'='*60}")

        # Second API call with tool results
        final_response = client.chat.completions.create(
            model=model,
            messages=memory.get_messages()
        )

        final_answer = final_response.choices[0].message.content or "No response generated."

        print(f"\nFINAL ANSWER:\n{final_answer}\n")
        print(f"{'='*60}\n")

        # Update memory with final answer
        memory.messages.append({
            "role": "assistant",
            "content": final_answer
        })

        return final_answer

    except Exception as e:
        error_msg = f"Error during tool calling: {str(e)}"
        print(f"\nERROR: {error_msg}\n")
        return error_msg


def main():
    """Demonstrate the memory-enabled tool-calling system."""
    # Verify environment variables are set
    if not os.getenv("API_KEY"):
        print("ERROR: API_KEY not found in environment variables!")
        print("Please copy .env.example to .env and set your API key.")
        return

    print("🧠 LLM Function Calling System WITH MEMORY Demo")
    print("=" * 60)

    # Initialize conversation memory
    memory = ConversationMemory()

    # Test queries that build on each other
    sequential_queries = [
        "What is 15 * 8 + 12?",  # First calculation
        "Now add 5 to that result",  # Reference previous result
        "Multiply that by 2",  # Reference the new result
        "What's half of that?",  # Reference again
        "What time is it now in Tokyo?",  # Different query
        "What was that original calculation result?",  # Check if it remembers
    ]

    print("\n📋 Running Sequential Test Cases (with memory):\n")

    for i, query in enumerate(sequential_queries, 1):
        print(f"\n--- Query {i} ---")
        run_tool_calling_with_memory(query, memory)

        # Show memory state
        context = memory.get_context_info()
        if context:
            print(f"📝 Memory now contains: {context}")


if __name__ == "__main__":
    main()