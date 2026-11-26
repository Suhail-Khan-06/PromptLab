import json

import httpx

from promptlab.providers import GenParams, MockProvider, OllamaProvider, OpenAICompatProvider


def test_ollama_request_mapping_and_response():
    seen = {}

    def handler(req: httpx.Request):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"message": {"content": '{"intent": "other"}'}, "prompt_eval_count": 10, "eval_count": 5,
                                         "eval_duration": 1_000_000_000, "done_reason": "stop"})

    p = OllamaProvider(host="http://x", client=httpx.Client(transport=httpx.MockTransport(handler)))
    r = p.generate("m", "sys", "usr", GenParams(temperature=0.7, top_k=20, top_p=0.9, repeat_penalty=1.3, seed=5, max_tokens=32), "schema")
    o = seen["body"]["options"]
    assert (o["temperature"], o["top_k"], o["top_p"], o["repeat_penalty"], o["seed"], o["num_predict"]) == (0.7, 20, 0.9, 1.3, 5, 32)
    assert seen["body"]["format"]["properties"]["intent"]["enum"][-1] == "other"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert r.gen_tokens_per_s == 5.0 and not r.not_applied


def test_ollama_omits_empty_system_and_retries():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500)
        assert json.loads(req.content)["messages"][0]["role"] == "user"
        return httpx.Response(200, json={"message": {"content": "ok"}})

    import promptlab.providers as pv
    pv.time.sleep = lambda *_: None
    p = OllamaProvider(host="http://x", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert p.generate("m", "", "u", GenParams()).text == "ok" and calls["n"] == 2


def test_groq_records_unsupported_params(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    p = OpenAICompatProvider(client=httpx.Client(transport=httpx.MockTransport(handler)))
    r = p.generate("m", "s", "u", GenParams(top_k=20, repeat_penalty=1.3), "schema")
    assert {"top_k", "repeat_penalty", "num_ctx", "format_schema"} <= set(r.not_applied)
    assert "top_k" not in seen["body"] and seen["body"]["response_format"] == {"type": "json_object"}


def test_groq_retries_on_429(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    import promptlab.providers as pv
    pv.time.sleep = lambda *_: None
    n = {"c": 0}

    def handler(req):
        n["c"] += 1
        if n["c"] < 3:
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}})

    p = OpenAICompatProvider(client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert p.generate("m", "", "u", GenParams()).text == "x" and n["c"] == 3


def test_mock_is_deterministic_and_flagged():
    m = MockProvider()
    a = m.generate("x", "", "Ticket:\nmy transfer is pending", GenParams())
    b = m.generate("x", "", "Ticket:\nmy transfer is pending", GenParams())
    assert a.text == b.text and m.is_mock
