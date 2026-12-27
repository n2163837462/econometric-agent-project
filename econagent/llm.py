import requests
from .config import BASE_URL, API_KEY, MODEL

def chat(messages, temperature=0):
    if not (BASE_URL and API_KEY and MODEL):
        raise RuntimeError("API not configured. Copy .env.example to .env and set API key/model.")
    response = requests.post(BASE_URL + "/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type":"application/json"},
        json={"model":MODEL, "messages":messages, "temperature":temperature}, timeout=120)
    response.raise_for_status()
    payload = response.json()
    return payload["choices"][0]["message"]["content"], payload.get("usage", {})

def json_chat(messages):
    answer, usage = chat(messages)
    return answer, usage
