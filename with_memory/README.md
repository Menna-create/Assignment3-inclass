# LLM Function Calling System WITH MEMORY

This folder contains the enhanced version of the function-calling system with conversation memory, allowing the system to maintain context between queries.

## Files in this folder:

- **`tool_calling_with_memory.py`** - Core implementation with memory support
- **`interactive_memory_test.py`** - Interactive testing script with memory
- **`README.md`** - This documentation

## Quick Start

1. **Make sure you're in the `with_memory` directory:**
   ```bash
   cd with_memory
   ```

2. **Run the interactive test:**
   ```bash
   python interactive_memory_test.py
   ```

## Features

### 🧠 Conversation Memory
- Remembers previous calculations
- Understands contextual references like "it", "that", "add to it"
- Maintains full conversation history
- Smart context injection

### 📝 Example Usage

```bash
# Start the interactive test
python interactive_memory_test.py

# Try these queries in sequence:
❓ Your query: What is 15 * 8 + 12?
# Response: The result is 132

❓ Your query: Add 5 to that
# Response: The result is 137 (understands "that" = 132)

❓ Your query: Multiply by 2
# Response: The result is 274 (understands "that" = 137)

❓ Your query: What was the original calculation?
# Response: The original calculation was 15 * 8 + 12 = 132
```

### 🎮 Special Commands
- **"clear memory"** - Reset conversation history
- **"what was the last result?"** - Check memory state
- **"help"** - Show examples and commands
- **"quit"** - Exit the program

## Key Differences from Basic Version

| Feature | Basic Version | Memory Version |
|---------|--------------|----------------|
| Context | No memory | Remembers previous calculations |
| References | Doesn't understand "it", "that" | Understands contextual references |
| History | Single query only | Full conversation history |
| State | Stateless | Stateful conversation |

## Technical Implementation

The memory system uses:
- `ConversationMemory` class to track context
- Last calculation storage for quick reference
- Full message history for complete context
- Smart context injection for related queries

## Requirements

Make sure you have the dependencies installed (from parent directory):
```bash
pip install -r ../requirements.txt
```

And your `.env` file configured in the parent directory.