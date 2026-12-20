responses = {
    "hello": "Hi there! I'm your DecodeLabs Rule-Based AI Chatbot. How can I help?",
    "hi": "Hello! Type 'help' to see what I can do.",
    "how are you": "I'm running on pure deterministic logic—100% operational!",
    "help": "Try asking: 'hello', 'about', 'rules', 'who made you', 'status', or type 'exit' to quit.",
    "about": "I am a rule-based chatbot built with Python dictionaries and a continuous while loop.",
    "rules": "I normalize your input, check a hash map in O(1) time, and return a fallback if no match is found.",
    "who made you": "I was built as part of the DecodeLabs AI Industrial Training (Project 1).",
    "status": "All deterministic guardrails are active."
}

exit_commands = {"exit", "quit", "bye"}
fallback_response = "I don't understand that yet. Type 'help' to see supported commands."

def run_chatbot():
    print("=" * 45)
    print("  DecodeLabs Rule-Based AI Chatbot (v1.0)")
    print("  Type 'exit' or 'quit' to end the chat.")
    print("=" * 45)

    while True:
        # 1. Input & Sanitization
        raw_input = input("\nYou: ")
        clean_input = raw_input.lower().strip()

        # Skip empty accidental presses
        if not clean_input:
            continue

        # 2. Exit Strategy (Kill Command)
        if clean_input in exit_commands:
            print("Bot: Goodbye! Have a great day.")
            break

        # 3. O(1) Lookup + Fallback
        reply = responses.get(clean_input, fallback_response)
        print(f"Bot: {reply}")

if __name__ == "__main__":
    run_chatbot()