import httpx
import sys

BASE_URL = "http://127.0.0.1:8000"
history = []

def chat(prompt: str) -> str:
    history.append({"role":"user","content":prompt})
    r = httpx.post(f"{BASE_URL}/chat", json={"messages":history}, timeout=60.0)
    r.raise_for_status()
    reply = r.json()["output"]
    history.append({"role":"assistant","content":reply})
    return reply

def main():
    print("Chat with Qwen3-4B  (ctrl+c or 'quit' to exit)\n")
    while True:
        try:
            prompt = input("you: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nbye")
            sys.exit(0)
        if not prompt or prompt.lower() == "quit":
            continue
        reply = chat(prompt)
        print(f"\nmodel: {reply}\n")

if __name__ == "__main__":
    main()