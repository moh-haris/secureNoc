import os
from openai import OpenAI

api_key = os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6IEUOwd7Bp-gzzByO4bHyDSKevf_EMzcYtLt5YWurVRFw")
client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

try:
    print("Testing models.list()...")
    models = client.models.list()
    for m in list(models)[:10]:
        print(f" - {m.id}")
except Exception as e:
    print(f"models.list failed: {e}")

for test_model in ["gemini-3.8-flash", "gemini-flash-latest", "gemini-pro-latest"]:
    try:
        print(f"Testing chat completion with {test_model}...")
        resp = client.chat.completions.create(
            model=test_model,
            messages=[{"role": "user", "content": "say hello"}]
        )
        print(f"SUCCESS with {test_model}: {resp.choices[0].message.content}")
        break
    except Exception as e:
        print(f"FAILED with {test_model}: {e}")

