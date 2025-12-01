# LLM Function Calling System

A production-ready Python implementation of OpenAI-compatible function calling with proper error handling and structured outputs.

## Project Structure

```
.
├── tool_calling_basic.py      # Basic version without memory
├── interactive_test.py        # Interactive test for basic version
├── with_memory/               # Enhanced version WITH memory
│   ├── tool_calling_with_memory.py  # Core implementation with memory
│   ├── interactive_memory_test.py   # Interactive test with memory
│   └── README.md              # Memory version documentation
├── test_tools.py              # Tool testing script
├── requirements.txt           # Python dependencies
├── .env.example              # Environment configuration template
└── README.md                 # This file
```

## Features

- ✅ **Safe Math Evaluation**: Calculates mathematical expressions using AST parsing to prevent code injection
- ✅ **Timezone Handling**: Gets current time for any timezone using pytz with graceful error handling
- ✅ **OpenAI Compatible**: Works with any OpenAI-compatible API (OpenAI, Mistral, local LLMs)
- ✅ **Comprehensive Error Handling**: Handles all edge cases gracefully
- ✅ **Type Hints & Documentation**: Fully typed with detailed docstrings
- ✅ **Educational Comments**: Inline comments explaining the tool-calling workflow

## Setup

1. **Clone or create the files:**
   ```bash
   # Ensure you have all files:
   # - tool_calling_basic.py
   # - requirements.txt
   # - .env.example
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment:**
   ```bash
   # Copy the example environment file
   cp .env.example .env

   # Edit .env with your API configuration
   nano .env  # or use your preferred editor
   ```

## Configuration

### Option 1: OpenAI
```env
API_KEY=sk-your-openai-api-key-here
BASE_URL=https://api.openai.com/v1
MODEL=gpt-4
```

### Option 2: Mistral
```env
API_KEY=your-mistral-api-key-here
BASE_URL=https://api.mistral.ai/v1
MODEL=mistral-small-latest
```

### Option 3: Local LLM (via Ollama)
```env
API_KEY=dummy
BASE_URL=http://localhost:11434/v1
MODEL=llama3.1:8b
```

## Usage

### Option 1: Basic Version (No Memory)

**Run the demo:**
```bash
python tool_calling_basic.py
```

**Interactive test:**
```bash
python interactive_test.py
```

**Use in your code:**
```python
from tool_calling_basic import run_tool_calling

# Single query
result = run_tool_calling("What is 25 * 4?")
print(result)

# Custom model
result = run_tool_calling("What time is it in Tokyo?", model="gpt-3.5-turbo")
```

### Option 2: Enhanced Version (With Memory)

**Navigate to the with_memory folder:**
```bash
cd with_memory
```

**Run the memory-enabled interactive test:**
```bash
python interactive_memory_test.py
```

**Use in your code:**
```python
from tool_calling_with_memory import run_tool_calling_with_memory, ConversationMemory

# Initialize memory
memory = ConversationMemory()

# First query
result1 = run_tool_calling_with_memory("What is 15 * 8?", memory)
print(result1)  # 120

# Second query that references the first
result2 = run_tool_calling_with_memory("Add 5 to it", memory)
print(result2)  # 125 (understands "it" = 120)
```

## Available Tools

### 1. calculate(expression: str)
Safely evaluates mathematical expressions.

**Supported Operations:**
- Addition: `+`
- Subtraction: `-`
- Multiplication: `*`
- Division: `/`
- Exponentiation: `**`
- Modulo: `%`
- Floor Division: `//`

**Examples:**
- `"2 + 3 * 4"` → `14`
- `"10 / 2"` → `5`
- `"2 ** 8"` → `256`
- `"(100 - 25) * 4 / 2"` → `150`

### 2. get_current_time(timezone: str)
Gets current time for any valid timezone.

**Common Timezones:**
- `"UTC"`
- `"America/New_York"`
- `"Europe/London"`
- `"Asia/Tokyo"`
- `"Australia/Sydney"`

**Examples:**
- `"UTC"` → Current UTC time
- `"Europe/Paris"` → Current time in Paris
- `"Asia/Dubai"` → Current time in Dubai

## Test Cases

The system handles these test scenarios:

1. **Simple Calculation**: `"What is 15 * 8 + 12?"`
2. **Timezone Query**: `"What time is it in Tokyo?"`
3. **Multiple Tools**: `"Calculate (100 - 25) * 4 / 2 and then tell me the time in New York"`
4. **Tool Combination**: `"What's the current time in London and also calculate 2 to the power of 10?"`

## Error Handling

The system gracefully handles:
- **Division by zero**: Returns descriptive error
- **Invalid syntax**: Provides syntax error details
- **Unknown timezones**: Suggests similar timezone names
- **Missing parameters**: Validates required inputs
- **Network errors**: Captures and reports API failures

## Security Features

- **AST-based Evaluation**: Prevents code injection in math expressions
- **Keyword Filtering**: Blocks dangerous keywords in expressions
- **Input Validation**: Validates all parameters before processing
- **Type Safety**: Uses type hints throughout the codebase

## Output Format

All tool responses follow a consistent structure:
```python
{
    "success": bool,      # True if operation succeeded
    "result": Any,        # The result (for calculate)
    "time": str,          # The time string (for get_current_time)
    "timezone": str,      # The validated timezone
    "error": str          # Error message if failed
}
```

## Architecture

The tool-calling workflow follows these steps:

1. **Initial LLM Call**: Send query with available tools
2. **Tool Detection**: Check if LLM wants to use tools
3. **Tool Execution**: Execute requested tools with validation
4. **Result Collection**: Gather tool results in structured format
5. **Final LLM Call**: Send results back for final answer
6. **Response Formatting**: Return clean, formatted answer

## Contributing

Feel free to extend with additional tools:
1. Implement your tool function with error handling
2. Add it to `TOOLS_SCHEMA` with proper description
3. Update `execute_tool()` to handle the new tool
4. Test with various edge cases

## License

Educational use - Feel free to modify and learn!