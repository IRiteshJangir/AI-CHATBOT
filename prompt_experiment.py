
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"

prompts = [
    "What is Python?",
    "Explain Python in simple words.",
    "Explain Python to a 10-year-old child.",
    "Explain Python with a real-world example."
]

for index, prompt in enumerate(prompts, start=1):

    print(f"\n--- Experiment {index} ---")
    print("Prompt:", prompt)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    print("AI Response:")
    print(response.text)

client.close()
