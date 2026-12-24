import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply(body: dict, skip_tools: bool, bad_query: bool) -> dict:
    messages = body["messages"]
    system = " ".join(str(m["content"]) for m in messages if m["role"] in ("system", "developer"))
    user = next(str(m["content"]) for m in messages if m["role"] == "user")
    question = user.split("Question: ")[-1].split("Query: ")[-1]
    tools = {t["function"]["name"] for t in body.get("tools", [])}
    done = [m for m in messages if m["role"] == "tool"]
    if "query router" in system:
        intent = "hybrid" if "Team plan" in question else "knowledge" if "refund" in question or "CEO" in question else "general"
        return {"content": json.dumps({"intent": intent, "agents": ["general"], "reason": "test"})}
    call = None
    if not done and not skip_tools:
        if "search_knowledge_base" in tools:
            call = ("search_knowledge_base", {"query": "zzzz" if bad_query else question})
        elif "calculator" in tools and "Team plan" in question:
            call = ("calculator", {"expression": "12 * 899"})
    if call:
        return {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": call[0], "arguments": json.dumps(call[1])}}]}
    return {"content": "answer: " + (str(done[-1]["content"])[:80] if done else question)}


def start(skip_tools: bool = False, bad_query: bool = False) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payload = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                                  "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                      "role": "assistant", **reply(body, skip_tools, bad_query)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"
