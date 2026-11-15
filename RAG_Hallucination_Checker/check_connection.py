"""Run: python check_connection.py  -> tells you which services your network can reach."""
import os, socket
from dotenv import load_dotenv
load_dotenv()

def can_reach(host):
    try:
        socket.create_connection((host, 443), timeout=8).close()
        return "OK"
    except Exception as e:
        return f"BLOCKED/SLOW ({type(e).__name__})"

print("Gemini host :", can_reach("generativelanguage.googleapis.com"))
print("Groq host   :", can_reach("api.groq.com"))
print("HuggingFace :", can_reach("huggingface.co"))
print("GEMINI key set:", bool(os.getenv("GEMINI_API_KEY")))
print("GROQ key set  :", bool(os.getenv("GROQ_API_KEY")))