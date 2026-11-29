"""Illinois Chat client (settings from William's notebook). Needs ILLINOIS_CHAT_KEY."""
from __future__ import annotations
import json, os, time, urllib.error, urllib.request


def chat(messages: list[dict]) -> str:
    url = os.environ.get("ILLINOIS_CHAT_URL", "https://chat.illinois.edu/api/chat-api/chat")
    body = {"model": os.environ.get("LLM_MODEL", "gpt-oss:120b"), "messages": messages, "temperature": 0.1,
            "api_key": os.environ["ILLINOIS_CHAT_KEY"],
            "course_name": os.environ.get("ILLINOIS_CHAT_COURSE", "521-Final-Project"),
            "stream": False, "retrieval_only": False}
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read())
            return data.get("message") or data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"LLM HTTP {e.code}: {e.read()[:500]!r}") from None
        except urllib.error.URLError:
            if attempt == 3:
                raise
        time.sleep(5 * 2 ** attempt)
