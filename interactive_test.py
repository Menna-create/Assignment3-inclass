#!/usr/bin/env python3
"""
Interactive test script for the LLM function-calling system.
Run this and type your queries to test the system in real-time.
"""

import os
import sys
from tool_calling_basic import run_tool_calling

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

def main():
    """Interactive testing loop."""
    print("🤖 LLM Function Calling System - Interactive Test")
    print("=" * 60)

    if not check_environment():
        sys.exit(1)

    print(f"\n✅ Configuration loaded!")
    print(f"   Model: {os.getenv('MODEL', 'gpt-4')}")
    print(f"   Base URL: {os.getenv('BASE_URL')}")

    print("\n💡 Available tools:")
    print("   • calculate(expression) - Safely evaluate math expressions")
    print("   • get_current_time(timezone) - Get time in any timezone")

    print("\n📝 Example queries you can try:")
    print('   • "What is 25 * 4 + 10?"')
    print('   • "Calculate 2 to the power of 10"')
    print('   • "What time is it in Tokyo?"')
    print('   • "Tell me the time in London and calculate 100 / 5"')
    print('   • "What is (50 - 10) * 3?"')

    print("\n🚀 Enter your queries (type 'quit' or 'exit' to stop):")
    print("-" * 60)

    while True:
        try:
            # Get user input
            query = input("\n❓ Your query: ").strip()

            # Check for exit commands
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break

            # Skip empty input
            if not query:
                continue

            # Process the query
            print("\n⚙️ Processing...")
            result = run_tool_calling(query)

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