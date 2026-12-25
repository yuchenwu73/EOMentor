"""Teacher service requests and response handling for cue proposal and verification."""

import base64
import concurrent.futures as cf
import io
import json
import re
import urllib.request

TEACHER_SEED = 0


def to_data_url(im):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def call_teacher(
    api, model, prompt_text, images, temperature, thinking=False, timeout=180, max_tokens=1536
):
    content = [{"type": "image_url", "image_url": {"url": to_data_url(im)}} for im in images]
    content.append({"type": "text", "text": prompt_text})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "seed": TEACHER_SEED,
        "max_tokens": max_tokens if thinking else min(max_tokens, 1024),
        "response_format": {"type": "json_object"},
    }
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{api}/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    last = None
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except Exception as e:
            last = e
    raise last


def check_teacher_health(api, timeout=10):

    url = api.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.load(response)
    except Exception as exc:
        raise RuntimeError(f"Teacher health check failed: {url} ({type(exc).__name__}: {exc})") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RuntimeError(f"Unexpected teacher health response: {url}")
    return payload


def teacher_runtime_contract(payload, model):

    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("The teacher endpoint returned no models")
    entry = next((item for item in entries if item.get("id") == model), entries[0])
    model_id = entry.get("id")
    max_model_len = entry.get("max_model_len")
    if (
        not isinstance(model_id, str)
        or not model_id
        or not isinstance(max_model_len, int)
        or isinstance(max_model_len, bool)
        or max_model_len <= 0
    ):
        raise RuntimeError("The teacher endpoint must report a model ID and max_model_len")
    return {"served_model": model_id, "max_model_len": max_model_len}


def bounded_thread_map(fn, items, workers, prefetch=2):
    """Bound queued image requests as well as running requests to limit memory use for large source images."""

    iterator = iter(items)
    executor = cf.ThreadPoolExecutor(max_workers=workers)
    pending = set()

    def submit_one():
        try:
            item = next(iterator)
        except StopIteration:
            return False
        pending.add(executor.submit(fn, item))
        return True

    for _ in range(max(workers * prefetch, 1)):
        if not submit_one():
            break
    try:
        while pending:
            done, pending_now = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            pending = set(pending_now)
            for future in done:
                yield future.result()
                submit_one()
    except BaseException:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def parse_json_obj(text, key):

    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    decoder = json.JSONDecoder()
    candidates = [m.start() for m in re.finditer(r"\{", text)]
    for start in reversed(candidates):
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and key in obj:
            return obj
    raise ValueError("no_valid_json")
