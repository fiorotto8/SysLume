"""Per-model token throughput for the SysLume cluster view (DGX01).

A small sampler thread polls, read-only and once a second:

* standalone ``llama-server`` processes on DGX01 (``/slots``, by port): qwen
  (Qwen4 since 5 December 2026), plus any Ollama runner still configured;
* the TensorFold engine of the DGX02+DGX03 pool (``/metrics``, plus
  ``/health`` when a prefill has just finished): glm.

No inference request is ever sent and no prompt or response text is read.
:meth:`ThroughputSampler.window` returns what each model did since the
previous call (the central runtime calls it once per 15 s cycle):

``decode_tps``    generated tokens per second while generating;
``prefill_tps``   prompt tokens per second while reading the prompt;
``tokens_out``    tokens generated in the window;
``state``         busy | idle | unloaded | unreachable at the last poll;
``last_*``        the latest non-empty speeds and when they were measured.

Speeds are tokens divided by the time that phase was seen running, so an
idle model reports ``None`` (nothing measured), never 0.

How each source becomes tokens and seconds
------------------------------------------
* Ollama runners expose per slot the task id, ``n_prompt_tokens_processed``
  (it grows in batch-sized steps during prefill) and ``n_decoded``.  Each
  increase is credited with the time since the previous increase of the
  same counter for the same task, so batch steps do not inflate the rate.
  A new task is assumed to have started half-way between two polls; its
  first decoded tokens only set the decode baseline, and prompt-counter
  changes after decoding began are not counted as prefill.  Both counters
  drop to 0 when the request ends, so the last fraction of a second of a
  request can be missed.  A window reports a prefill rate only from 256
  prompt tokens up, so short prompts show no prefill speed.
* TensorFold counts finished requests (``generation_tokens_total``) plus
  ``generation_tokens_running`` for requests in flight; their sum grows at
  every decode step, so decode is measured live.  Prefill is reported when
  it ends: the growth of ``prefill_busy_seconds_total`` is the time and the
  engine's own ``live.prefill_tokens_per_second`` the rate.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.request

__all__ = [
    "ThroughputSampler",
    "find_llama_runners",
    "parse_prometheus",
    "build_sampler",
    "MODEL_ORDER",
    "DEFAULT_OLLAMA_MODELS",
]

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
#: alias -> Ollama tag of the light models served on DGX01.
# Ollama was retired on DGX01 on 5 December 2026; kept configurable.
DEFAULT_OLLAMA_MODELS = {}
#: Standalone llama-server processes polled directly: alias -> local port.
DEFAULT_SERVERS = {"qwen": 18090}
DEFAULT_POOL_URL = "http://192.168.0.2:8888"
DEFAULT_POOL_ALIAS = "glm"
#: Display / storage order of the aliases.
MODEL_ORDER = ("qwen", "glm")

POLL_SECONDS = 1.0
HTTP_TIMEOUT_SECONDS = 2.0
#: How often the runner list is rebuilt from /proc while nothing fails.
RESCAN_SECONDS = 10.0
#: How often the tag -> blob map is refreshed from Ollama.
MAP_REFRESH_SECONDS = 600.0
#: Speeds measured over less than this many seconds are not reported.
MIN_PHASE_SECONDS = 0.2
#: A window's prefill rate needs at least this many prompt tokens: the last
#: few tokens of a prompt, timed from the previous batch step, would give a
#: meaningless rate on their own (short prompts report no prefill speed).
MIN_PREFILL_TOKENS = 256
#: Largest HTTP body read from any endpoint.
MAX_BODY_BYTES = 4 * 1024 * 1024

_PROM_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def _err_str(exc):
    return "%s: %s" % (type(exc).__name__, " ".join(str(exc).split())[:160])


def _count(value):
    """Non-negative integer counter value, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return int(value)


def _round(value, digits=1):
    return None if value is None else round(value, digits)


def parse_prometheus(body):
    """``{name: value}`` for unlabelled samples of a Prometheus text body
    (labelled samples of the same name are summed)."""
    out = {}
    for line in body.splitlines():
        if not line or line[0] == "#":
            continue
        match = _PROM_LINE.match(line)
        if match is None:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        name = match.group(1)
        out[name] = out.get(name, 0.0) + value
    return out


def _arg(args, flag):
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def find_llama_runners(proc_root="/proc"):
    """``[(model_path, port)]`` of every ``llama-server`` process.

    Ollama starts one such runner per loaded model with ``--model <blob>``
    and ``--port <n>`` on 127.0.0.1.  Only the executable name is matched,
    so a process merely mentioning llama-server in its arguments (earlyoom's
    ``--prefer`` list, for one) is ignored.
    """
    found = []
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return found
    for pid in entries:
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join(proc_root, pid, "cmdline"), "rb") as fh:
                args = fh.read(65536).split(b"\0")
        except OSError:
            continue
        if not args or os.path.basename(args[0]) != b"llama-server":
            continue
        model, port = _arg(args, b"--model"), _arg(args, b"--port")
        if model and port and port.isdigit():
            found.append((model.decode("utf-8", "replace"), int(port)))
    return sorted(found, key=lambda item: item[1])


class _Http:
    """Minimal JSON/text client; never uses a proxy."""

    def __init__(self, timeout=HTTP_TIMEOUT_SECONDS):
        self.timeout = timeout
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))

    def text(self, url, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data else {}
        req = urllib.request.Request(url, data=data, headers=headers)
        with self._opener.open(req, timeout=self.timeout) as resp:
            return resp.read(MAX_BODY_BYTES).decode("utf-8", "replace")

    def json(self, url, body=None):
        return json.loads(self.text(url, body))


class _Acc:
    """Tokens and seconds credited to one model in the current window."""

    __slots__ = ("dec_tok", "dec_s", "pre_tok", "pre_s", "out", "busy")

    def __init__(self):
        self.dec_tok = self.dec_s = self.pre_tok = self.pre_s = 0.0
        self.out = 0
        self.busy = False

    def decode(self, tokens, seconds):
        self.dec_tok += tokens
        self.dec_s += seconds

    def prefill(self, tokens, seconds):
        self.pre_tok += tokens
        self.pre_s += seconds


def _rate(tokens, seconds):
    if tokens > 0 and seconds >= MIN_PHASE_SECONDS:
        return tokens / seconds
    return None


class ThroughputSampler:
    """Background sampler; :meth:`window` is the only read path.

    ``http``, ``runner_finder`` and ``clock``/``wall`` are injectable so the
    accounting can be tested without a network, /proc or real time.
    """

    def __init__(self, ollama_url=DEFAULT_OLLAMA_URL, ollama_models=None, servers=None,
                 pool_url=DEFAULT_POOL_URL, pool_alias=DEFAULT_POOL_ALIAS,
                 interval_seconds=POLL_SECONDS, http=None, runner_finder=None,
                 clock=None, wall=None):
        self._ollama_url = ollama_url.rstrip("/") if ollama_url else None
        self._ollama_models = dict(DEFAULT_OLLAMA_MODELS
                                   if ollama_models is None else ollama_models)
        self._servers = dict(servers or {})  # build_sampler supplies DEFAULT_SERVERS
        self._pool_url = pool_url.rstrip("/") if pool_url else None
        self._pool_alias = pool_alias
        self._interval = float(interval_seconds)
        self._http = http if http is not None else _Http()
        self._find_runners = runner_finder if runner_finder is not None \
            else find_llama_runners
        self._clock = clock if clock is not None else time.monotonic
        self._wall = wall if wall is not None else time.time

        aliases = list(self._ollama_models) + [a for a in self._servers
                                               if a not in self._ollama_models]
        if self._pool_url and pool_alias:
            aliases.append(pool_alias)
        self.aliases = tuple(sorted(
            aliases, key=lambda a: (MODEL_ORDER.index(a)
                                    if a in MODEL_ORDER else len(MODEL_ORDER), a)))

        self._lock = threading.Lock()
        self._acc = {alias: _Acc() for alias in self.aliases}
        self._state = {alias: "unknown" for alias in self.aliases}
        self._last = {alias: {"decode_tps": None, "decode_ts": None,
                              "prefill_tps": None, "prefill_ts": None}
                      for alias in self.aliases}
        self._window_start = self._clock()
        self.last_error = None

        # Ollama bookkeeping
        self._blob_alias = {}         # blob path -> alias
        self._map_at = None           # clock time of the last map refresh
        self._map_attempt = None      # clock time of the last refresh attempt
        self._runners = []            # [(alias, port)]
        self._scan_at = None
        self._slots = {}              # (alias, port, slot id) -> state
        self._runner_tick = {}        # (alias, port) -> clock of last poll
        # TensorFold bookkeeping
        self._pool = None             # {"gen", "running", "busy_s", "t"}

        self._stop = threading.Event()
        self._thread = None

    # -- lifecycle ----------------------------------------------------------
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run,
                                        name="syslume-throughput", daemon=True)
        self._thread.start()

    def stop(self, timeout=5.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _run(self):
        while not self._stop.is_set():
            started = self._clock()
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - never kill the thread
                self.last_error = _err_str(exc)
            self._stop.wait(max(0.05, self._interval
                                - (self._clock() - started)))

    # -- one poll of every source -------------------------------------------
    def tick(self):
        if (self._ollama_url and self._ollama_models) or self._servers:
            self._tick_ollama()
        if self._pool_url and self._pool_alias:
            self._tick_pool()

    # Ollama ----------------------------------------------------------------
    def _refresh_map(self, now):
        self._map_attempt = now
        mapping = {}
        for alias, tag in self._ollama_models.items():
            try:
                doc = self._http.json(self._ollama_url + "/api/show",
                                      {"model": tag})
            except Exception:  # noqa: BLE001 - model missing or Ollama down
                continue
            text = doc.get("modelfile") if isinstance(doc, dict) else None
            for line in (text or "").splitlines():
                if line.startswith("FROM "):
                    mapping[line[5:].strip()] = alias
                    break        # the first FROM is the model, not a projector
        if mapping or self._map_at is None:
            self._blob_alias = mapping
            self._map_at = now

    def _rescan(self, now):
        self._scan_at = now
        runners = []
        unknown = False
        for blob, port in (self._find_runners() if self._ollama_models else ()):
            alias = self._blob_alias.get(blob)
            if alias is None:
                unknown = True
                continue
            runners.append((alias, port))
        runners.extend(self._servers.items())
        self._runners = runners
        return unknown

    def _tick_ollama(self):
        now = self._clock()
        if self._ollama_models and (self._map_at is None
                                    or now - self._map_at >= MAP_REFRESH_SECONDS):
            self._refresh_map(now)
        if self._scan_at is None or now - self._scan_at >= RESCAN_SECONDS:
            if self._rescan(now) and (self._map_attempt is None
                                      or now - self._map_attempt >= 60.0):
                self._refresh_map(now)
                self._rescan(now)
        seen = set()
        failed = False
        for alias, port in list(self._runners):
            try:
                slots = self._http.json("http://127.0.0.1:%d/slots" % port)
            except Exception:  # noqa: BLE001
                failed = True
                with self._lock:
                    self._state[alias] = "unreachable"
                seen.add(alias)
                continue
            self._apply_slots(alias, port, slots)
            seen.add(alias)
        with self._lock:
            for alias in list(self._ollama_models) + list(self._servers):
                if alias not in seen:
                    self._state[alias] = "unloaded"
        if failed:
            self._scan_at = None      # a runner may have moved: rescan next tick
        live = {(alias, port) for alias, port in self._runners}
        for key in [k for k in self._slots if (k[0], k[1]) not in live]:
            del self._slots[key]
        for key in [k for k in self._runner_tick if k not in live]:
            del self._runner_tick[key]

    def _apply_slots(self, alias, port, slots):
        now = self._clock()
        prev_tick = self._runner_tick.get((alias, port))
        self._runner_tick[(alias, port)] = now
        if not isinstance(slots, list):
            return
        busy = False
        with self._lock:
            acc = self._acc[alias]
            for slot in slots:
                if not isinstance(slot, dict):
                    continue
                key = (alias, port, slot.get("id"))
                task = slot.get("id_task")
                processing = slot.get("is_processing") is True
                pre = _count(slot.get("n_prompt_tokens_processed")) or 0
                nxt = slot.get("next_token")
                dec = 0
                if isinstance(nxt, list) and nxt and isinstance(nxt[0], dict):
                    dec = _count(nxt[0].get("n_decoded")) or 0
                elif isinstance(nxt, dict):
                    dec = _count(nxt.get("n_decoded")) or 0
                busy = busy or processing
                st = self._slots.get(key)
                if st is None:
                    # first sight: what happened before cannot be timed
                    self._slots[key] = {"task": task, "pre": pre, "dec": dec,
                                        "pre_t": now,
                                        "dec_t": now if dec else None}
                    continue
                if task != st["task"]:
                    start = now if prev_tick is None else (prev_tick + now) / 2
                    st = {"task": task, "pre": 0, "dec": 0,
                          "pre_t": start, "dec_t": None}
                    self._slots[key] = st
                if not processing:
                    st["pre"], st["dec"] = pre, dec   # released: counters reset
                    continue
                if pre > st["pre"]:
                    # Prompt-counter changes after generation began are not
                    # prompt processing: move the baseline, credit nothing.
                    if st["dec"] == 0:
                        acc.prefill(pre - st["pre"], now - st["pre_t"])
                    st["pre"], st["pre_t"] = pre, now
                if dec > st["dec"]:
                    gained = dec - st["dec"]
                    acc.out += gained
                    if st["dec_t"] is not None:
                        acc.decode(gained, now - st["dec_t"])
                    st["dec"], st["dec_t"] = dec, now
            acc.busy = acc.busy or busy
            self._state[alias] = "busy" if busy else "idle"

    # TensorFold -------------------------------------------------------------
    def _tick_pool(self):
        alias = self._pool_alias
        try:
            metrics = parse_prometheus(self._http.text(self._pool_url
                                                       + "/metrics"))
        except Exception:  # noqa: BLE001 - pool stopped or loading
            with self._lock:
                self._state[alias] = "unreachable"
            self._pool = None
            return
        now = self._clock()
        total = metrics.get("tensorfold:generation_tokens_total")
        running_tokens = metrics.get("tensorfold:generation_tokens_running", 0.0)
        busy_s = metrics.get("tensorfold:prefill_busy_seconds_total")
        requests = metrics.get("tensorfold:requests_running",
                               metrics.get("tensorfold:num_requests_running", 0.0))
        if total is None:
            with self._lock:
                self._state[alias] = "unreachable"
            self._pool = None
            return
        gen = total + running_tokens
        prefill_rate = None
        prev = self._pool
        if prev is not None and busy_s is not None and prev["busy_s"] is not None \
                and busy_s > prev["busy_s"]:
            try:
                live = (self._http.json(self._pool_url + "/health") or {}).get("live")
                rate = live.get("prefill_tokens_per_second") if isinstance(live, dict) else None
                if isinstance(rate, (int, float)) and not isinstance(rate, bool) \
                        and math.isfinite(rate) and rate > 0:
                    prefill_rate = float(rate)
            except Exception:  # noqa: BLE001
                prefill_rate = None
        with self._lock:
            acc = self._acc[alias]
            busy = requests > 0
            acc.busy = acc.busy or busy
            self._state[alias] = "busy" if busy else "idle"
            if prev is not None and gen >= prev["gen"]:
                gained = gen - prev["gen"]
                if gained > 0:
                    acc.out += int(gained)
                    if prev["running"] > 0:   # decode was already under way
                        acc.decode(gained, now - prev["t"])
                if prefill_rate is not None:
                    seconds = busy_s - prev["busy_s"]
                    acc.prefill(prefill_rate * seconds, seconds)
        # a counter that went backwards means the engine restarted: rebase
        self._pool = {"gen": gen, "running": running_tokens,
                      "busy_s": busy_s, "t": now}

    # -- read path ------------------------------------------------------------
    def window(self):
        """Per-model results since the previous call, then start a new window."""
        with self._lock:
            now = self._clock()
            wall = self._wall()
            result = {"ts": wall, "seconds": _round(now - self._window_start, 2),
                      "error": self.last_error, "models": {}}
            for alias in self.aliases:
                acc = self._acc[alias]
                decode = _rate(acc.dec_tok, acc.dec_s)
                prefill = (_rate(acc.pre_tok, acc.pre_s)
                           if acc.pre_tok >= MIN_PREFILL_TOKENS else None)
                last = self._last[alias]
                if decode is not None:
                    last["decode_tps"], last["decode_ts"] = decode, wall
                if prefill is not None:
                    last["prefill_tps"], last["prefill_ts"] = prefill, wall
                result["models"][alias] = {
                    "state": self._state[alias],
                    "active": bool(acc.busy or acc.out or acc.pre_tok),
                    "decode_tps": _round(decode),
                    "prefill_tps": _round(prefill),
                    "tokens_out": int(acc.out),
                    "last_decode_tps": _round(last["decode_tps"]),
                    "last_decode_ts": last["decode_ts"],
                    "last_prefill_tps": _round(last["prefill_tps"]),
                    "last_prefill_ts": last["prefill_ts"],
                }
                self._acc[alias] = _Acc()
            self._window_start = now
        return result


def build_sampler(cfg):
    """Sampler from the optional ``throughput`` block of the central config
    (``None`` or ``{"enabled": false}`` disables it)."""
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError("throughput must be an object")
    if cfg.get("enabled", True) is False:
        return None
    models = cfg.get("ollama_models", DEFAULT_OLLAMA_MODELS)
    if not isinstance(models, dict) or not all(
            isinstance(k, str) and k and isinstance(v, str) and v
            for k, v in models.items()):
        raise ValueError("throughput.ollama_models must map aliases to tags")
    servers = cfg.get("servers", DEFAULT_SERVERS)
    if not isinstance(servers, dict) or not all(
            isinstance(k, str) and k and isinstance(v, int) and 0 < v < 65536
            for k, v in servers.items()):
        raise ValueError("throughput.servers must map aliases to local ports")
    for key in ("ollama_url", "pool_url", "pool_alias"):
        value = cfg.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError("throughput.%s must be a string" % key)
    return ThroughputSampler(
        ollama_url=cfg.get("ollama_url", DEFAULT_OLLAMA_URL),
        ollama_models=models,
        servers=servers,
        pool_url=cfg.get("pool_url", DEFAULT_POOL_URL),
        pool_alias=cfg.get("pool_alias", DEFAULT_POOL_ALIAS))
