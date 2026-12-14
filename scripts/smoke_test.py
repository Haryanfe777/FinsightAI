"""Simple smoke tests for local API endpoints using urllib (stdlib).
"""

import json
from urllib import error, request


def get(url):
    try:
        with request.urlopen(url, timeout=5) as r:
            body = r.read()
            try:
                data = json.loads(body)
            except Exception:
                data = body.decode(errors="ignore")
            print(f"GET {url} -> {r.status}\n{data}\n")
    except error.HTTPError as e:
        print(f"GET {url} -> HTTP {e.code}: {e.reason}")
    except Exception as e:
        print(f"GET {url} -> ERROR: {e}")


def post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=30) as r:
            body = r.read()
            try:
                data = json.loads(body)
            except Exception:
                data = body.decode(errors="ignore")
            print(f"POST {url} -> {r.status}\n{data}\n")
    except error.HTTPError as e:
        body = e.read()
        print(f"POST {url} -> HTTP {e.code}: {body.decode(errors='ignore')}")
    except Exception as e:
        print(f"POST {url} -> ERROR: {e}")


if __name__ == "__main__":
    print("Running smoke tests...")
    get("http://127.0.0.1:8000/health")
    get("http://127.0.0.1:8000/health/llm")
    get("http://127.0.0.1:8000/personas")
    post("http://127.0.0.1:8000/ask", {"ticker": "AAPL", "question": "What are the main risks?"})
    # Frontend
    get("http://127.0.0.1:8501/")
