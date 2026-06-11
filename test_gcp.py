import os
from google import genai
from dotenv import load_dotenv

# Load your .env file
load_dotenv()

PROJECT_ID = os.getenv("GCP_PROJECT_ID")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")

print(f"Connecting to GCP Project: {PROJECT_ID} in {LOCATION}...")

try:
    # Initialize the Gemini Enterprise Client via Vertex AI SDK
    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION
    )

    # Ask a simple compliance question to test the connection
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Give me a 1-sentence description of what the CAC does in Nigeria."
    )

    print("\n--- GOOGLE VERTEX AI RESPONSE SUCCESS ---")
    print(response.text)
    print("-----------------------------------------\n")
    print("Your environment is 100% married to Google Cloud. Ready to build!")

except Exception as e:
    print("\n❌ CONNECTION ERROR:")
    print(str(e))