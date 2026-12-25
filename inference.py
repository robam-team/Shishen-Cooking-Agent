"""Submit FoodieQA tasks to the asynchronous Shishen API and collect local predictions."""

import argparse
import errno
import getpass
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import socket
import ssl
import sys
import tempfile
import time
from urllib.parse import urlsplit
import zipfile

import httpx

from evaluate import add_common_args, read_rows, row_id, save_json, settings

ROUTE = "/api/v1/evaluation-jobs"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def endpoint(cfg):
    url = os.getenv("SHISHEN_API_URL") or cfg.get("api_url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Set api_url in config.yaml or SHISHEN_API_URL")
    url = url.strip().rstrip("/")
    p = urlsplit(url)
    if (p.scheme not in ("http", "https") or not p.hostname or p.username is not None
            or "\\" in url or any(ch.isspace() for ch in url)
            or p.query or p.fragment or p.path.endswith("/v1/answer")):
        raise ValueError(f"Use the server base URL or the full {ROUTE} URL")
    if p.scheme == "http" and p.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Use HTTPS for the Nginx endpoint. HTTP is allowed only on loopback.")
    if url.endswith(ROUTE):
        return url
    return url + ("/evaluation-jobs" if url.endswith("/api/v1") else ROUTE)


def tls_context(cfg, config_path, url):
    """Trust only the supplied public PEM for a private deployment."""
    if urlsplit(url).scheme == "http":  # local loopback only
        return True
    env_cert = os.getenv("SHISHEN_CA_CERT")
    cert = env_cert or cfg.get("ca_cert")
    if cert is None or cert == "":
        return True  # normal HTTPX verification for publicly trusted certificates
    if not isinstance(cert, str):
        raise ValueError("ca_cert must be a PEM path, not a verification switch")
    path = Path(cert).expanduser()
    if not env_cert and not path.is_absolute():
        path = config_path.parent / path
    try:
        pem = path.read_bytes()
        if b"PRIVATE KEY" in pem or b"-----BEGIN CERTIFICATE-----" not in pem:
            raise ValueError("Use the public fullchain.pem only, never a private key")
        return ssl.create_default_context(cadata=pem.decode("ascii"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Cannot load public TLS certificate {path}. "
                         "Check ca_cert or update fullchain.pem from the official repository.") from exc


def token_headers(cfg):
    token = (os.getenv("SHISHEN_API_TOKEN") or os.getenv("SHISHEN_API_KEY")
             or cfg.get("api_token") or cfg.get("api_key"))
    if not token and sys.stdin.isatty() and sys.stderr.isatty():
        try:
            token = getpass.getpass("Shishen API Token: ")
        except EOFError:
            token = None
    if not isinstance(token, str) or not re.fullmatch(r"[!-~]+", token.strip()):
        raise ValueError("Set SHISHEN_API_TOKEN or api_token to the issued token, without a prefix.")
    return {"X-API-Key": token.strip()}


def form_options(cfg):
    lang = cfg.get("lang", "zh")
    template = cfg.get("template", 0)
    workers = cfg.get("workers")
    if lang not in ("zh", "en") or type(template) is not int or template not in range(4):
        raise ValueError("Use lang zh/en and template 0..3")
    if cfg.get("fuzzy_match"):
        raise ValueError("This API uses exact matching. Remove fuzzy_match from config.yaml.")
    if workers is None:
        workers = 0
    if type(workers) is not int or not 0 <= workers <= 5:
        raise ValueError("Use workers=0 for the server default or choose a value from 1 to 5")
    return {"lang": lang, "template": str(template), "workers": str(workers)}


def image_path(root, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing image path")
    rel = Path(name.strip().replace("\\", "/"))
    if rel.is_absolute() or PureWindowsPath(name).drive or ".." in rel.parts:
        raise ValueError("Expected a relative path inside the dataset")
    for base in (root, root / "images"):
        path = (base / rel).resolve()
        if root not in path.parents:
            raise ValueError("Image outside the dataset directory")
        if path.is_file():
            return path
    raise ValueError(f"Image not found: {name}")


def image_alias(path):
    """Identify the image from its bytes, never disclose local filenames."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        head = f.read(12)
        h.update(head)
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if head.startswith(b"\xff\xd8\xff"):
        suffix = ".jpg"
    elif head.startswith(b"\x89PNG\r\n\x1a\n"):
        suffix = ".png"
    elif head.startswith(b"RIFF") and head[8:] == b"WEBP":
        suffix = ".webp"
    elif head.startswith((b"GIF87a", b"GIF89a")):
        suffix = ".gif"
    elif head.startswith(b"BM"):
        suffix = ".bmp"
    else:
        raise ValueError(f"Unsupported image: {path.name}")
    return f"images/{h.hexdigest()}{suffix}"


def prepare(task, data, lang, limit, cache):
    """Build only the server's required fields. Keep source IDs and answers local."""
    source = read_rows(data / f"{task}_tidy.json")
    root = data.resolve()
    files, rows = {}, {}
    suffix = "_en" if lang == "en" and task != "textqa" else ""
    qfield, cfield = "question" + suffix, "choices" + suffix

    def image_ref(name):
        path = image_path(root, name)
        if path not in cache:
            cache[path] = image_alias(path)
        alias = cache[path]
        files[alias] = path
        return alias

    for i, (qid, row) in enumerate(list(source.items())[:limit], 1):
        question = row.get(qfield)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{task}/{qid}: missing {qfield}")
        item = {"question_id": f"item-{i}", qfield: question}
        if task != "mivqa":
            choices = row.get(cfield)
            if not isinstance(choices, list) or len(choices) != 4 or not all(
                    isinstance(c, str) and c.strip() for c in choices):
                raise ValueError(f"{task}/{qid}: expected four {cfield}")
            item[cfield] = choices
        if task == "sivqa":
            meta = row.get("food_meta")
            name = meta.get("food_file") if isinstance(meta, dict) else None
            item["food_meta"] = {"food_file": image_ref(name)}
        elif task == "mivqa":
            names = row.get("images")
            if not isinstance(names, list) or len(names) != 4:
                raise ValueError(f"{task}/{qid}: expected four images")
            item["images"] = [image_ref(name) for name in names]
        rows[qid] = item
    print(f"{task}: selected {len(rows)}/{len(source)} questions, {len(files)} unique images")
    return rows, files


def connection_hint(exc, trust_env):
    """Diagnose wrapped socket errors without printing URLs, headers or proxy credentials."""
    cause = exc
    # HTTPX uses explicit chaining, while httpcore can use implicit context.
    for _ in range(6):
        inner = cause.__cause__ or cause.__context__
        if inner is None or isinstance(cause, OSError):
            break
        cause = inner
    code = getattr(cause, "winerror", None) or getattr(cause, "errno", None)
    proxy_tip = " Try --check-api --no-proxy to test a direct connection." if trust_env else ""
    if isinstance(cause, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(exc):
        return ("TLS certificate verification failed. Check fullchain.pem, the exact DNS name "
                "in api_url, certificate validity and the system clock.")
    if isinstance(cause, ssl.SSLError) or "[SSL:" in str(exc):
        return "TLS handshake failed. Check the HTTPS port and TLS settings." + proxy_tip
    if isinstance(exc, httpx.ProxyError):
        return "Proxy connection failed. Check the proxy address and authentication." + proxy_tip
    if isinstance(exc, httpx.TimeoutException) or isinstance(cause, TimeoutError):
        if isinstance(exc, httpx.ConnectTimeout):
            return "Connection timed out. Check network access and the target port." + proxy_tip
        if isinstance(exc, httpx.ReadTimeout):
            return "Read timed out while waiting for the service. Check timeout_seconds."
        if isinstance(exc, httpx.WriteTimeout):
            return "Write timed out during upload. Check the network and timeout_seconds."
        return "Request timed out. Check network access and timeout_seconds."
    if isinstance(cause, socket.gaierror) or code in (11001, 11002, 11004):
        return "DNS lookup failed. Check the API or proxy hostname and DNS settings." + proxy_tip
    if code in (errno.ECONNREFUSED, 10061):
        return "Connection refused. Check the service or proxy listening port." + proxy_tip
    if code in (errno.ENETUNREACH, errno.EHOSTUNREACH, 10051, 10065):
        return "Network or host unreachable. Check routing and network access." + proxy_tip
    if code in (errno.ECONNRESET, errno.ECONNABORTED, 10054, 10053):
        return "Connection reset or aborted. Check the network and gateway." + proxy_tip
    detail = f" (OS error {code})" if isinstance(code, int) else ""
    return f"Network request failed{detail}. Check the service address and connection." + proxy_tip


def request_json(client, method, url, **kwargs):
    try:
        response = client.request(method, url, **kwargs)
    except httpx.HTTPError as exc:
        hint = connection_hint(exc, client.trust_env)
        if method == "POST" and isinstance(exc, (httpx.ReadError, httpx.ReadTimeout,
                                                httpx.RemoteProtocolError)):
            hint += " The job may have been accepted. Confirm before resubmitting."
        raise ValueError(f"{method} failed ({type(exc).__name__}). {hint}") from None
    if not response.is_success:
        if response.status_code in (401, 403):
            reason = "missing, invalid or revoked token" if response.status_code == 401 else "expired token"
            raise ValueError(f"HTTP {response.status_code}: {reason}. Update SHISHEN_API_TOKEN "
                             "or api_token and rerun the same command. Keep saved job files.") from None
        if response.is_redirect:
            raise ValueError("Redirect refused. Set api_url to the final HTTPS endpoint.")
        if response.status_code == 407:
            raise ValueError("HTTP 407: proxy authentication required. Check proxy credentials.")
        hints = {400: "check dataset and form options", 404: "check API route or job retention",
                 409: "results not ready", 413: "upload too large", 422: "invalid form",
                 429: "rate limited", 502: "gateway cannot reach the service",
                 503: "service or token store not ready", 504: "gateway timed out"}
        raise ValueError(f"{method} HTTP {response.status_code}: "
                         f"{hints.get(response.status_code, 'check the service')}")
    try:
        obj = response.json()
    except ValueError:
        raise ValueError("Expected a JSON response from the evaluation service") from None
    if not isinstance(obj, dict):
        raise ValueError("Invalid response: expected an object")
    return obj


def check_access(client, url, tasks, form):
    """Validate access before transmitting any dataset files."""
    info = request_json(client, "GET", url.removesuffix(ROUTE) + "/api/v1/tasks")
    advertised = info.get("tasks")
    if not isinstance(advertised, list):
        raise ValueError("Expected a task list from /api/v1/tasks")
    available = {t.get("task") for t in advertised if isinstance(t, dict)}
    if not set(tasks) <= available:
        raise ValueError("The requested task is unavailable on this service")
    if (form["lang"] not in info.get("languages", [])
            or int(form["template"]) not in info.get("templates", [])):
        raise ValueError("The requested language or template is unavailable on this service")


def submit(client, url, task, form, items, files):
    """Stream a temporary image-only ZIP; never upload a full source archive."""
    check_access(client, url, [task], form)
    refs = set()
    for item in items:
        if task == "sivqa":
            refs.add(item["food_meta"]["food_file"])
        elif task == "mivqa":
            refs.update(item["images"])
    body = json.dumps(items, ensure_ascii=False).encode("utf-8")
    uploads = {"data_file": (f"{task}_tidy.json", body, "application/json")}
    with tempfile.TemporaryFile() as tmp:
        if refs:
            with zipfile.ZipFile(tmp, "w") as archive:
                for alias in sorted(refs):
                    data = files[alias].read_bytes()
                    if hashlib.sha256(data).hexdigest() != Path(alias).stem:
                        raise ValueError("Image changed during preparation. Run again.")
                    archive.writestr(alias, data)
            tmp.seek(0)
            uploads["images_archive"] = ("images.zip", tmp, "application/zip")
        # Apply --limit before upload, so even a trial sends only selected rows.
        return request_json(client, "POST", url, data={**form, "task": task, "limit": "0"},
                            files=uploads)


def check_job(job, task, expected=None):
    job_id = job.get("job_id")
    if (not isinstance(job_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id)
            or (expected and job_id != expected) or job.get("task") != task
            or job.get("context_mode", "recipe_struct") != "recipe_struct"):
        raise ValueError(f"{task}: inconsistent job, task or context_mode")
    return job_id


def collect(client, url, task, job_id, interval, *, submitted):
    # Keep every request on the configured gateway even behind a reverse proxy.
    status_url = f"{url}/{job_id}"
    last = None
    if submitted:
        time.sleep(interval)
    while True:
        state = request_json(client, "GET", status_url)
        check_job(state, task, job_id)
        status = state.get("status")
        p = state.get("progress") or {}
        progress = f"{task}: {p.get('phase') or status} {p.get('current', 0)}/{p.get('total', 0)}"
        if progress != last:
            print(progress, flush=True)
            last = progress
        if status == "completed":
            break
        if status == "failed":
            raise ValueError(f"{task}: job failed. Check with the operator. Use --retry-failed to resubmit.")
        if status not in ("uploading", "queued", "running"):
            raise ValueError(f"{task}: unexpected job status")
        time.sleep(interval)
    # The download contains only task and results. The job ID belongs to the
    # submission/status protocol and is not required in the downloaded file.
    obj = request_json(client, "GET", status_url + "/results")
    if obj.get("task") != task or obj.get("job_id", job_id) != job_id:
        raise ValueError(f"{task}: wrong task or job in result download")
    return obj


def restore_results(obj, rows, keys):
    """Validate a complete batch and restore IDs without interpreting the model's answer."""
    lookup = {rows[k]["question_id"]: k for k in keys}
    records = obj.get("results")
    if not isinstance(records, list) or len(records) != len(keys):
        raise ValueError("Wrong result count. Checkpoint retained.")
    restored = {}
    for record in records:
        qid = row_id(record) if isinstance(record, dict) else ""
        if qid not in lookup:
            raise ValueError("Unknown or duplicate result ID. Checkpoint retained.")
        key = lookup.pop(qid)
        response = record.get("response")
        error = record.get("error", False)
        if not isinstance(response, str) or not isinstance(error, bool):
            raise ValueError("Expected a response string and optional boolean error. Checkpoint retained.")
        restored[key] = {"question_id": key, "response": "" if error else response}
        if error:
            restored[key]["error"] = True
    return {k: restored[k] for k in keys}


def run_task(client, url, task, form, rows, files, output, interval, retry_failed):
    target = output / f"{task}_predictions.json"
    state_file = output / f"{task}_job.json"
    manifest = output / f"{task}_run.json"
    previous = {}
    saved_hashes = {}
    fingerprints = {key: digest([url, task, form, row]) for key, row in rows.items()}
    if target.exists():
        doc = json.loads(target.read_text(encoding="utf-8-sig"))
        if not manifest.exists() or not isinstance(doc, dict) or doc.get("task") != task:
            raise ValueError(f"{task}: cannot resume an imported or legacy file. Use a new --output-dir.")
        saved_hashes = json.loads(manifest.read_text(encoding="utf-8"))["input_hashes"]
        records = doc.get("results")
        if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
            raise ValueError(f"{task}: malformed local results")
        for record in records:
            key = row_id(record)
            if (not key or key in previous or key not in saved_hashes
                    or not isinstance(record.get("response"), str)
                    or not isinstance(record.get("error", False), bool)):
                raise ValueError(f"{task}: inconsistent local results. Use a new --output-dir.")
            if key in rows and saved_hashes[key] != fingerprints[key]:
                raise ValueError(f"{task}: inputs or settings changed. Use a new --output-dir.")
            previous[key] = record
    while True:
        pending = [k for k in rows if k not in previous]
        job_id = None
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            job_id = check_job(state, task)
            keys = state["ids"]
            if not keys or not set(keys) <= rows.keys() or state["signature"] != digest(
                    [(k, fingerprints[k]) for k in keys]):
                raise ValueError(f"{task}: resume using the original inputs or use a new --output-dir")
            if all(k in previous for k in keys):
                state_file.unlink()
                continue
            if set(keys) & previous.keys():
                raise ValueError(f"{task}: inconsistent checkpoint, use a new --output-dir")
            if retry_failed:
                remote = request_json(client, "GET", f"{url}/{job_id}")
                check_job(remote, task, job_id)
                if remote.get("status") == "failed":
                    job_id = None
        elif pending:
            keys = pending
        else:
            print(f"{task}: complete, saved in {target}")
            return

        submitted = not job_id
        if submitted:
            response = submit(client, url, task, form, [rows[k] for k in keys], files)
            job_id = check_job(response, task)
            save_json(state_file, {"task": task, "job_id": job_id, "ids": keys,
                                   "signature": digest([(k, fingerprints[k]) for k in keys])})
            print(f"{task}: submitted, checkpoint saved in {state_file}", flush=True)
        else:
            print(f"{task}: resuming saved job", flush=True)
        obj = collect(client, url, task, job_id, interval, submitted=submitted)
        previous.update(restore_results(obj, rows, keys))
        saved_hashes.update({k: fingerprints[k] for k in keys})
        # Write checkpoint metadata first. A crash before saving the responses
        # leaves the pending job available for download without re-submitting.
        save_json(manifest, {"input_hashes": saved_hashes})
        save_json(target, {"task": task, "results": list(previous.values())})
        state_file.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-only", action="store_true", help="Validate selected inputs offline")
    checks.add_argument("--check-api", action="store_true",
                        help="Test TLS, token and service readiness without loading the dataset")
    parser.add_argument("--no-proxy", action="store_true",
                        help="Connect directly for this run, ignoring system and environment proxies")
    parser.add_argument("--limit", type=int, help="Select only the first N questions per task")
    parser.add_argument("--retry-failed", action="store_true", help="Resubmit a failed job only")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.config is None and not Path("config.yaml").exists() and not args.check_only:
        args.config = Path(__file__).resolve().with_name("config.example.yaml")
    cfg, data, output, tasks = settings(args)
    form = form_options(cfg)
    if args.check_only:
        cache = {}
        for task in tasks:
            prepare(task, data, form["lang"], args.limit, cache)
        print("Local checks passed. No API requests.")
        return
    url = endpoint(cfg)
    verify = tls_context(cfg, args.config or Path("config.yaml"), url)
    headers = token_headers(cfg)
    timeout = float(cfg.get("timeout_seconds", 300))
    poll = float(cfg.get("poll_seconds", 5))
    if not all(math.isfinite(v) and v > 0 for v in (timeout, poll)):
        raise ValueError("timeout_seconds and poll_seconds must be positive")
    try:
        client = httpx.Client(headers=headers, verify=verify, timeout=timeout,
                              trust_env=not args.no_proxy, follow_redirects=False)
    except (httpx.InvalidURL, ValueError, ImportError):
        hint = " Check proxy settings or try --no-proxy." if not args.no_proxy else ""
        raise ValueError("Cannot initialize HTTP client." + hint) from None
    with client:
        if args.check_api:
            check_access(client, url, tasks, form)
            print("Token accepted. Requested tasks available.")
            root = url.removesuffix(ROUTE)
            # Public probes do not need the token. This branch exits after probing.
            client.headers.pop("X-API-Key")
            health = request_json(client, "GET", root + "/health")
            ready = request_json(client, "GET", root + "/ready")
            if ready.get("ready") is not True or health.get("ready") is not True:
                raise ValueError("Service is not ready")
            print(f"Service ready. Default workers: {health.get('default_workers', '?')}, "
                  f"maximum: {health.get('max_workers', '?')}. No job submitted.")
            return
        cache = {}
        batches = {t: prepare(t, data, form["lang"], args.limit, cache) for t in tasks}
        output.mkdir(parents=True, exist_ok=True)
        for task, (rows, files) in batches.items():
            run_task(client, url, task, form, rows, files, output, poll, args.retry_failed)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped. Rerun the same command to resume any saved job.")
    except (OSError, ValueError, TypeError, KeyError, httpx.InvalidURL) as exc:
        sys.exit(f"Error: {exc}")
