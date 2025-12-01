#!/usr/bin/env python3
"""
Interactive test script for the LLM function-calling system WITH MEMORY.
Run this and type your queries to test the system with conversation context.
"""

import os
import sys
from tool_calling_with_memory import run_tool_calling_with_memory, ConversationMemory

def check_environment():
    """Check if API credentials are configured."""
    if not os.getenv("API_KEY"):
        print("❌ ERROR: API_KEY not found in environment variables!")
        print("\nPlease configure your API settings:")
        print("1. Copy .env.example to .env")
        print("2. Edit .env and add your API key and base URL")
        print("\nExample .env file:")
        print("API_KEY=your-api-key-here")
        print("BASE_URL=https://api.openai.com/v1")
        print("MODEL=gpt-4")
        return False
    return True

def show_help():
    """Show help and examples."""
    print("\n💡 Available tools:")
    print("   • calculate(expression) - Safely evaluate math expressions")
    print("   • get_current_time(timezone) - Get time in any timezone")

    print("\n📝 Example queries you can try:")
    print('   • "What is 25 * 4 + 10?"')
    print('   • "Now add 5 to that"')
    print('   • "Multiply it by 2"')
    print('   • "What time is it in Tokyo?"')
    print('   • "What was the first number we calculated?"')

    print("\n🧠 Memory Commands:")
    print('   • "clear memory" - Reset conversation history')
    print('   • "what was the last result?" - Check memory state')

def main():
    """Interactive testing loop with memory."""
    print("🧠 LLM Function Calling System - Interactive Test WITH MEMORY")
    print("=" * 60)

    if not check_environment():
        sys.exit(1)

    print(f"\n✅ Configuration loaded!")
    print(f"   Model: {os.getenv('MODEL', 'gpt-4')}")
    print(f"   Base URL: {os.getenv('BASE_URL')}")

    # Initialize conversation memory
    memory = ConversationMemory()
    print("\n💬 Conversation memory ENABLED - The system will remember previous results!")

    show_help()

    print("\n🚀 Enter your queries (type 'help' for examples, 'quit' to stop):")
    print("-" * 60)

    while True:
        try:
            # Get user input
            query = input("\n❓ Your query: ").strip()

            # Check for exit commands
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break

            # Check for help command
            if query.lower() == 'help':
                show_help()
                continue

            # Check for memory clear command
            if query.lower() in ['clear memory', 'clear', 'reset']:
                memory.clear()
                print("\n🧹 Memory cleared! Starting fresh.")
                continue

            # Skip empty input
            if not query:
                continue

            # Show current memory state if available
            context = memory.get_context_info()
            if context and "result" in query.lower() or "remember" in query.lower():
                print(f"\n📝 Memory context: {context}")

            # Process the query with memory
            print("\n⚙️ Processing...")
            result = run_tool_calling_with_memory(query, memory)

            # Show the final answer
            print("\n💬 Response:")
            print(result)

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please try again or check your configuration.")

if __name__ == "__main__":
    main()