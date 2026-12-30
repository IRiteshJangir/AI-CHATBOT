
import os
from google import genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize AI client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Chatbot instructions
SYSTEM_PROMPT = """
You are a helpful AI assistant.

Your job is to:
1. Answer questions clearly.
2. Explain technical topics simply.
3. Use Hinglish when appropriate.
4. Give practical examples.
5. Be friendly and educational.
"""

# Store conversation history
conversation_history = []

print("================================")
print("       MY AI CHATBOT")
print("================================")
print("Type 'exit' to stop the chatbot.\n")

while True:

    # Get input from user
    user_message = input("You: ").strip()

    # Check for empty input
    if not user_message:
        print("Please enter a message.\n")
        continue

    # Exit chatbot
    if user_message.lower() == "exit":
        print("AI: Goodbye! Have a nice day.")
        break

    # Add user message to history
    conversation_history.append({
        "role": "user",
        "parts": [{"text": user_message}]
    })

    try:

        # Send conversation to AI
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=conversation_history,
            config={
                "system_instruction": SYSTEM_PROMPT
            }
        )

        # Extract AI response
        ai_message = response.text

        # Display AI response
        print("\nAI:", ai_message, "\n")

        # Save AI response in history
        conversation_history.append({
            "role": "model",
            "parts": [{"text": ai_message}]
        })

    except Exception as error:

        print("\nSomething went wrong:", error)

        # Remove the unanswered user message
        conversation_history.pop()

        print("Please try again.\n")

# Close AI client
client.close()
