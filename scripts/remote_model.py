"""Bounded HTTP client for a configured remote teacher or evaluation model."""
from urllib.parse import urlsplit


def chat_endpoint(base_url):
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Use an HTTP(S) API base URL without credentials, query parameters or fragments")
    return base_url.rstrip("/") + "/chat/completions"


def call_chat(session, base_url, payload, api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    response = session.post(chat_endpoint(base_url), json=payload, headers=headers, timeout=(15, 180), allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise ValueError("Refusing inference-server redirect")
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    content = choice["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("Server did not return text assistant content")
    # Do not store provider reasoning_content or request authorization headers.
    return content, choice.get("finish_reason"), data.get("usage")
