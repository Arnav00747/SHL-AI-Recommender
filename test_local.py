"""Quick local tests to verify behavior before deployment."""
import requests, json

BASE = "http://localhost:8000"


def pretty(resp):
    print(json.dumps(resp.json(), indent=2))
    print()


# 1. Health check
print("=== /health ===")
pretty(requests.get(f"{BASE}/health"))

# 2. Vague query → should clarify, no recommendations
print("=== Vague query (should clarify) ===")
pretty(requests.post(f"{BASE}/chat", json={
    "messages": [{"role": "user", "content": "I need an assessment"}]
}))

# 3. Specific query → should recommend
print("=== Java developer query ===")
pretty(requests.post(f"{BASE}/chat", json={
    "messages": [
        {"role": "user", "content": "I am hiring a mid-level Java developer"},
    ]
}))

# 4. Multi-turn → refine
print("=== Multi-turn refine ===")
pretty(requests.post(f"{BASE}/chat", json={
    "messages": [
        {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
        {"role": "assistant", "content": '{"reply": "What seniority level?", "recommendations": [], "end_of_conversation": false}'},
        {"role": "user", "content": "Mid-level, around 4 years"},
    ]
}))

# 5. Off-topic → should refuse
print("=== Off-topic (should refuse) ===")
pretty(requests.post(f"{BASE}/chat", json={
    "messages": [{"role": "user", "content": "What is the best HR hiring law in California?"}]
}))

# 6. Compare
print("=== Compare OPQ and GSA ===")
pretty(requests.post(f"{BASE}/chat", json={
    "messages": [{"role": "user", "content": "What is the difference between OPQ and GSA?"}]
}))
