from dotenv import load_dotenv
import os
import google.generativeai as genai

# Load .env file
load_dotenv()

# Get API key from environment
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Add it to .env file or set as environment variable.")

# Configure Gemini API
genai.configure(api_key=GOOGLE_API_KEY)
