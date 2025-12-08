"""
OpenAI-Compatible Function Calling System

This module demonstrates a complete function-calling system for LLMs with proper
error handling, structured outputs, and educational inline comments.

Author: LLM Assignment Implementation
Date: 2025-12-01
"""

import os
import ast
import operator
import json
import requests
from datetime import datetime
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Third-party imports
from openai import OpenAI
import pytz

# Load environment variables from .env file
load_dotenv()

# Weather API key
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")


def safe_eval_math_expression(expression: str) -> float:
    """
    Safely evaluate a mathematical expression using AST parsing.

    This function uses Python's ast module to parse and evaluate mathematical
    expressions safely, preventing code injection attacks.

    Args:
        expression: A string containing the mathematical expression to evaluate

    Returns:
        float: The result of the evaluation

    Raises:
        ValueError: If the expression contains unsupported operations
        SyntaxError: If the expression has invalid syntax
        ZeroDivisionError: If division by zero occurs
    """
    # Define allowed operations for safety
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def eval_node(node):
        if isinstance(node, ast.Constant):  # For Python >= 3.8
            if isinstance(node.value, (int, float)):
                return node.value
            else:
                raise ValueError(f"Unsupported constant type: {type(node.value)}")
        elif hasattr(ast, 'Num') and isinstance(node, ast.Num):  # For Python < 3.8 (backward compatibility)
            return node.n
        elif isinstance(node, ast.BinOp):
            left = eval_node(node.left)
            right = eval_node(node.right)
            op_type = type(node.op)
            if op_type in allowed_operators:
                return allowed_operators[op_type](left, right)
            else:
                raise ValueError(f"Unsupported operator: {op_type}")
        elif isinstance(node, ast.UnaryOp):
            operand = eval_node(node.operand)
            op_type = type(node.op)
            if op_type in allowed_operators:
                return allowed_operators[op_type](operand)
            else:
                raise ValueError(f"Unsupported unary operator: {op_type}")
        elif isinstance(node, ast.Expression):
            return eval_node(node.body)
        else:
            raise ValueError(f"Unsupported AST node: {type(node)}")

    # Parse the expression
    try:
        parsed = ast.parse(expression, mode='eval')
        return eval_node(parsed)
    except (SyntaxError, ValueError) as e:
        raise
    except ZeroDivisionError:
        raise
    except Exception as e:
        raise ValueError(f"Error evaluating expression: {str(e)}")


def calculate(expression: str) -> Dict[str, Any]:
    """
    Safely evaluate a mathematical expression and return the result.

    This function uses ast.literal_eval() wrapped in a safe evaluation function
    to calculate math expressions. It handles division by zero, invalid syntax,
    and unsupported operations gracefully.

    Args:
        expression: A string containing the mathematical expression to evaluate.
                   Examples: "2 + 3 * 4", "10 / 2", "2 ** 8"

    Returns:
        Dictionary with:
        - result: float - The calculated result if successful
        - success: bool - True if calculation was successful, False otherwise
        - error: str - Error message if calculation failed, empty string if successful
    """
    try:
        # Strip whitespace and validate expression
        if not expression or not isinstance(expression, str):
            return {
                "result": 0.0,
                "success": False,
                "error": "Expression must be a non-empty string"
            }

        expression = expression.strip()

        # Check for potentially dangerous content
        dangerous_keywords = ['import', 'exec', 'eval', 'open', 'file', '__', 'lambda']
        for keyword in dangerous_keywords:
            if keyword in expression.lower():
                return {
                    "result": 0.0,
                    "success": False,
                    "error": f"Expression contains forbidden keyword: {keyword}"
                }

        # Safely evaluate the expression
        result = safe_eval_math_expression(expression)

        return {
            "result": float(result),
            "success": True,
            "error": ""
        }

    except ZeroDivisionError:
        return {
            "result": 0.0,
            "success": False,
            "error": "Division by zero error"
        }
    except SyntaxError as e:
        return {
            "result": 0.0,
            "success": False,
            "error": f"Syntax error in expression: {str(e)}"
        }
    except ValueError as e:
        return {
            "result": 0.0,
            "success": False,
            "error": str(e)
        }
    except Exception as e:
        return {
            "result": 0.0,
            "success": False,
            "error": f"Unexpected error: {str(e)}"
        }


def get_current_time(timezone: str) -> Dict[str, Any]:
    """
    Get the current time for a specified timezone using pytz.

    This function returns the current time in the specified timezone. It handles
    invalid timezone names gracefully and returns a structured response.

    Args:
        timezone: A string containing the timezone name.
                 Examples: "UTC", "America/New_York", "Europe/London", "Asia/Tokyo"

    Returns:
        Dictionary with:
        - time: str - The current time in ISO format if successful
        - timezone: str - The validated timezone name
        - success: bool - True if time retrieval was successful, False otherwise
        - error: str - Error message if time retrieval failed, empty string if successful
    """
    try:
        # Validate input
        if not timezone or not isinstance(timezone, str):
            return {
                "time": "",
                "timezone": timezone or "",
                "success": False,
                "error": "Timezone must be a non-empty string"
            }

        timezone = timezone.strip()

        # Get the timezone object
        try:
            tz = pytz.timezone(timezone)
        except pytz.UnknownTimeZoneError:
            # Try to find similar timezones
            available_zones = [z for z in pytz.all_timezones if timezone.lower() in z.lower()]
            suggestion = f"Did you mean: {', '.join(available_zones[:5])}" if available_zones else "Invalid timezone name"
            return {
                "time": "",
                "timezone": timezone,
                "success": False,
                "error": f"Unknown timezone: {timezone}. {suggestion}"
            }

        # Get current time in the specified timezone
        now = datetime.now(tz)
        time_str = now.strftime("%Y-%m-%d %H:%M:%S %Z%z")

        return {
            "time": time_str,
            "timezone": str(tz),
            "success": True,
            "error": ""
        }

    except Exception as e:
        return {
            "time": "",
            "timezone": timezone or "",
            "success": False,
            "error": f"Unexpected error retrieving time: {str(e)}"
        }


def get_weather(location: str, unit: str = "celsius") -> Dict[str, Any]:
    """
    Get current weather for a location using WeatherAPI.

    Args:
        location: City name or coordinates
        unit: "celsius" or "fahrenheit"

    Returns:
        dict with temperature, condition, humidity, wind_speed
    """
    try:
        # Validate inputs
        if not location or not isinstance(location, str):
            return {
                "location": location,
                "temperature": None,
                "condition": None,
                "humidity": None,
                "wind_speed": None,
                "unit": unit,
                "success": False,
                "error": "Location must be a non-empty string"
            }

        if unit not in ["celsius", "fahrenheit"]:
            return {
                "location": location,
                "temperature": None,
                "condition": None,
                "humidity": None,
                "wind_speed": None,
                "unit": unit,
                "success": False,
                "error": "Unit must be 'celsius' or 'fahrenheit'"
            }

        if not WEATHER_API_KEY:
            return {
                "location": location,
                "temperature": None,
                "condition": None,
                "humidity": None,
                "wind_speed": None,
                "unit": unit,
                "success": False,
                "error": "Weather API key not configured"
            }

        # Make API request
        url = f"http://api.weatherapi.com/v1/current.json"
        params = {
            "key": WEATHER_API_KEY,
            "q": location.strip(),
            "aqi": "no"
        }

        response = requests.get(url, params=params, timeout=10)

        if response.status_code == 401:
            return {
                "location": location,
                "temperature": None,
                "condition": None,
                "humidity": None,
                "wind_speed": None,
                "unit": unit,
                "success": False,
                "error": "Invalid Weather API key"
            }

        if response.status_code == 400:
            return {
                "location": location,
                "temperature": None,
                "condition": None,
                "humidity": None,
                "wind_speed": None,
                "unit": unit,
                "success": False,
                "error": f"Location '{location}' not found"
            }

        if response.status_code != 200:
            return {
                "location": location,
                "temperature": None,
                "condition": None,
                "humidity": None,
                "wind_speed": None,
                "unit": unit,
                "success": False,
                "error": f"Weather API error: HTTP {response.status_code}"
            }

        data = response.json()

        # Extract weather data
        current = data["current"]
        location_data = data["location"]

        # Convert temperature to requested unit
        temp_c = current["temp_c"]
        temp_f = current["temp_f"]
        temperature = temp_c if unit == "celsius" else temp_f

        return {
            "location": f"{location_data['name']}, {location_data['country']}",
            "temperature": temperature,
            "condition": current["condition"]["text"],
            "humidity": current["humidity"],
            "wind_speed": current["wind_kph"] if unit == "celsius" else current["wind_mph"],
            "unit": unit,
            "success": True,
            "error": ""
        }

    except requests.exceptions.Timeout:
        return {
            "location": location,
            "temperature": None,
            "condition": None,
            "humidity": None,
            "wind_speed": None,
            "unit": unit,
            "success": False,
            "error": "Weather API request timed out"
        }
    except requests.exceptions.RequestException as e:
        return {
            "location": location,
            "temperature": None,
            "condition": None,
            "humidity": None,
            "wind_speed": None,
            "unit": unit,
            "success": False,
            "error": f"Network error: {str(e)}"
        }
    except KeyError as e:
        return {
            "location": location,
            "temperature": None,
            "condition": None,
            "humidity": None,
            "wind_speed": None,
            "unit": unit,
            "success": False,
            "error": f"Error parsing weather data: {str(e)}"
        }
    except Exception as e:
        return {
            "location": location,
            "temperature": None,
            "condition": None,
            "humidity": None,
            "wind_speed": None,
            "unit": unit,
            "success": False,
            "error": f"Unexpected error: {str(e)}"
        }


def convert_temperature(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
    """
    Convert temperature between celsius and fahrenheit.

    Args:
        value: Temperature value
        from_unit: "celsius" or "fahrenheit"
        to_unit: "celsius" or "fahrenheit"

    Returns:
        dict with converted value
    """
    try:
        # Validate inputs
        if not isinstance(value, (int, float)):
            return {
                "original_value": value,
                "converted_value": None,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "success": False,
                "error": "Value must be a number"
            }

        if from_unit not in ["celsius", "fahrenheit"]:
            return {
                "original_value": value,
                "converted_value": None,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "success": False,
                "error": "From unit must be 'celsius' or 'fahrenheit'"
            }

        if to_unit not in ["celsius", "fahrenheit"]:
            return {
                "original_value": value,
                "converted_value": None,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "success": False,
                "error": "To unit must be 'celsius' or 'fahrenheit'"
            }

        # If units are the same, no conversion needed
        if from_unit == to_unit:
            return {
                "original_value": float(value),
                "converted_value": float(value),
                "from_unit": from_unit,
                "to_unit": to_unit,
                "success": True,
                "error": ""
            }

        # Perform conversion
        if from_unit == "celsius" and to_unit == "fahrenheit":
            converted = (value * 9/5) + 32
        elif from_unit == "fahrenheit" and to_unit == "celsius":
            converted = (value - 32) * 5/9
        else:
            return {
                "original_value": value,
                "converted_value": None,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "success": False,
                "error": "Unsupported conversion"
            }

        return {
            "original_value": float(value),
            "converted_value": round(float(converted), 2),
            "from_unit": from_unit,
            "to_unit": to_unit,
            "success": True,
            "error": ""
        }

    except Exception as e:
        return {
            "original_value": value,
            "converted_value": None,
            "from_unit": from_unit,
            "to_unit": to_unit,
            "success": False,
            "error": f"Conversion error: {str(e)}"
        }


# Tool schemas following OpenAI's function calling format
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": """
            Safely evaluate a mathematical expression and return the result.
            Supports basic arithmetic operations: addition (+), subtraction (-),
            multiplication (*), division (/), exponentiation (**), modulo (%),
            and floor division (//).
            Examples: "2 + 3 * 4" evaluates to 14, "10 / 2" evaluates to 5,
            "2 ** 8" evaluates to 256
            """,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate. Use standard Python arithmetic syntax."
                    }
                },
                "required": ["expression"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": """
            Get the current time for a specified timezone using pytz.
            Returns the current time in ISO format including timezone offset.
            Examples of valid timezones: "UTC", "America/New_York", "Europe/London",
            "Asia/Tokyo", "Australia/Sydney"
            """,
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "The timezone name (e.g., 'UTC', 'America/New_York', 'Europe/London')"
                    }
                },
                "required": ["timezone"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather data for a location including temperature, condition, humidity, and wind speed",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name or coordinates (e.g., 'Paris', 'New York', '51.5074,-0.1278')"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit to use (default: celsius)",
                        "default": "celsius"
                    }
                },
                "required": ["location"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_temperature",
            "description": "Convert temperature between celsius and fahrenheit",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "Temperature value to convert"
                    },
                    "from_unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Current temperature unit"
                    },
                    "to_unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Target temperature unit"
                    }
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False
            }
        }
    }
]


def execute_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute a tool function by name with given arguments.

    This helper function maps tool names to their corresponding functions
    and executes them with the provided arguments.

    Args:
        tool_name: The name of the tool to execute
        arguments: A dictionary of arguments to pass to the tool

    Returns:
        The result of the tool execution
    """
    if tool_name == "calculate":
        return calculate(**arguments)
    elif tool_name == "get_current_time":
        return get_current_time(**arguments)
    elif tool_name == "get_weather":
        return get_weather(**arguments)
    elif tool_name == "convert_temperature":
        return convert_temperature(**arguments)
    else:
        return {
            "result": None,
            "success": False,
            "error": f"Unknown tool: {tool_name}"
        }


def run_tool_calling(query: str, model: Optional[str] = None) -> str:
    """
    Run the complete tool-calling workflow for a given query.

    This function demonstrates the full tool-calling loop:
    1. Call LLM with tools parameter
    2. Check if tools are needed in the response
    3. Execute tools and collect results
    4. Make second LLM call with tool results
    5. Return final answer

    Args:
        query: The user's query or question
        model: Optional model name override. Defaults to environment MODEL value.

    Returns:
        str: The final answer from the LLM after tool execution
    """
    # Initialize OpenAI client with environment variables
    client = OpenAI(
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL", "https://api.openai.com/v1")
    )

    # Use specified model or default from environment
    model = model or os.getenv("MODEL", "gpt-4")

    # First API call with tools
    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools. Use tools when necessary to answer user questions accurately."},
        {"role": "user", "content": query}
    ]

    print(f"\n{'='*60}")
    print(f"USER QUERY: {query}")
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
            return answer

        # Process tool calls
        tool_results = []

        print(f"\nTOOL CALLS DETECTED:")

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"\n  • Calling: {function_name}({function_args})")

            # Execute the tool
            result = execute_tool(function_name, function_args)

            print(f"    Result: {result}")

            # Add tool result to messages
            tool_results.append({
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": function_name,
                "content": json.dumps(result)
            })

        # Add the assistant's message with tool calls
        messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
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
        })

        # Add all tool results
        messages.extend(tool_results)

        print(f"\n{'='*60}")

        # Second API call with tool results
        final_response = client.chat.completions.create(
            model=model,
            messages=messages
        )

        final_answer = final_response.choices[0].message.content or "No response generated."

        print(f"\nFINAL ANSWER:\n{final_answer}\n")
        print(f"{'='*60}\n")

        return final_answer

    except Exception as e:
        error_msg = f"Error during tool calling: {str(e)}"
        print(f"\nERROR: {error_msg}\n")
        return error_msg


def main():
    """
    Main function to demonstrate the tool-calling system with test cases.
    """
    # Verify environment variables are set
    if not os.getenv("API_KEY"):
        print("ERROR: API_KEY not found in environment variables!")
        print("Please copy .env.example to .env and set your API key.")
        return

    if not os.getenv("WEATHER_API_KEY"):
        print("WARNING: WEATHER_API_KEY not found. Weather functionality will not work.")
        print("Sign up for free API key at https://www.weatherapi.com/")

    print("🤖 LLM Function Calling System Demo")
    print("=" * 60)

    # Test queries covering all scenarios
    test_queries = [
        "What is 15 * 8 + 12?",  # Simple calculation
        "What time is it in Tokyo?",  # Timezone query
        "Calculate (100 - 25) * 4 / 2 and then tell me the time in New York",  # Multiple tools
        "What's the current time in London and also calculate 2 to the power of 10?",  # Multiple tools
    ]

    # Weather assistant test queries
    weather_queries = [
        "What's the weather in Tokyo?",
        "Compare the weather in Paris and London",
        "What's the temperature in New York in Fahrenheit?",
        "Get weather for Berlin and convert the temperature to Fahrenheit",
        "Is it warmer in Miami or Seattle? By how much in Fahrenheit?",
    ]

    # Edge cases for testing
    edge_case_queries = [
        "Calculate 10 / 0",  # Division by zero
        "What time is it in InvalidTimezone?",  # Invalid timezone
        "Calculate invalid syntax ++*/",  # Invalid expression
        "Tell me a joke without using tools",  # No tools needed
    ]

    print("\n📋 Running Standard Test Cases:\n")

    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Test Case {i} ---")
        run_tool_calling(query)

    print("\n🌤️ Running Weather Assistant Test Cases:\n")

    for i, query in enumerate(weather_queries, 1):
        print(f"\n--- Weather Test Case {i} ---")
        run_tool_calling(query)

    print("\n🔧 Running Edge Case Tests:\n")

    for i, query in enumerate(edge_case_queries, 1):
        print(f"\n--- Edge Case {i} ---")
        run_tool_calling(query)


if __name__ == "__main__":
    main()