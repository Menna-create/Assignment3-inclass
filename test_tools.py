"""
Test script to verify tool functionality independently of LLM calls.
"""

from tool_calling_basic import calculate, get_current_time

def test_calculate():
    """Test the calculate function with various inputs."""
    print("Testing calculate function:")
    print("-" * 40)

    test_cases = [
        ("2 + 3 * 4", "Basic arithmetic"),
        ("10 / 2", "Simple division"),
        ("2 ** 8", "Exponentiation"),
        ("(100 - 25) * 4 / 2", "Complex expression"),
        ("10 % 3", "Modulo operation"),
        ("10 // 3", "Floor division"),
        ("10 / 0", "Division by zero"),
        ("invalid syntax ++", "Invalid syntax"),
        ("", "Empty input"),
        ("2 + lambda x: x", "Dangerous input"),
    ]

    for expr, description in test_cases:
        result = calculate(expr)
        print(f"\n{description}: '{expr}'")
        print(f"  Result: {result}")
        if result['success']:
            print(f"  ✅ Calculation successful: {result['result']}")
        else:
            print(f"  ❌ Error: {result['error']}")

def test_get_current_time():
    """Test the get_current_time function with various timezones."""
    print("\n\nTesting get_current_time function:")
    print("-" * 40)

    test_cases = [
        ("UTC", "UTC timezone"),
        ("America/New_York", "US Eastern"),
        ("Europe/London", "UK timezone"),
        ("Asia/Tokyo", "Japan timezone"),
        ("InvalidTimezone", "Invalid timezone"),
        ("", "Empty timezone"),
        ("Europe/Paris", "European timezone"),
    ]

    for tz, description in test_cases:
        result = get_current_time(tz)
        print(f"\n{description}: '{tz}'")
        print(f"  Result: {result}")
        if result['success']:
            print(f"  ✅ Time retrieved: {result['time']}")
        else:
            print(f"  ❌ Error: {result['error']}")

if __name__ == "__main__":
    test_calculate()
    test_get_current_time()
    print("\n\n✨ Tool testing complete!")