"""Preflight health checks — one implementation, two renderers.

The same checks were previously duplicated: ``scripts/run_baseline.py``
printed a Chinese stdout report and ``web/health.py`` carried a "faithful
copy" returning structured JSON (scripts/ is not an importable package, so
the web side could not import the script). This module is the single
implementation returning structured data; both renderers format it.

Checks: (1) Python deps incl. PySocks, (2) env/key presence, (3) proxy port
reachable, (3b) a proxy variable exported as an empty string — a row only
when one is, (4) a real yfinance price pull, (4b) a yfinance news pull — a
separate Yahoo endpoint, so a separate check, (5) provider API probe (free
GET .../models over the NO_PROXY direct route — zero LLM cost; DeepSeek keeps
its historical /v1/models branch, every other OpenAI-compatible provider
probes its resolved base URL).

Run as a sync callable when serving HTTP (register the endpoint as ``def``;
the yfinance and DeepSeek probes block for several seconds and must not stall
the event loop driving the analysis watcher).
"""

from __future__ import annotations

import contextlib
import importlib
import os
import socket


def _resolve_proxy_probe() -> tuple[str, int]:
    """Host/port to TCP-probe, resolved from the project's proxy knobs.

    Priority mirrors the project's first-class configuration surface
    (``SOCKS5_PROXY`` in .env.example / config-check; ``ALL_PROXY`` as the
    requests-level fallback in ``proxy_map``): SOCKS5_PROXY, then ALL_PROXY,
    then the generic HTTPS_PROXY / HTTP_PROXY. Only when none is set does the
    probe fall back to the historical default (a local V2Ray/Xray SOCKS
    listener on 127.0.0.1:1080) so an unset knob is still diagnosable.
    """
    proxy = ""
    for var in ("SOCKS5_PROXY", "ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"):
        proxy = os.environ.get(var, "")
        if proxy:
            break
    host, port = "127.0.0.1", 1080  # legacy default; kept as the unset-knob fallback
    if proxy:
        # Strip scheme, path, query, and userinfo (user:pass@) down to host:port.
        host_port = (
            proxy.split("://", 1)[-1].split("/", 1)[0].split("?", 1)[0].split("@")[-1]
        )
        if ":" in host_port:
            host = host_port.rsplit(":", 1)[0] or host
            if host.startswith("[") and host.endswith("]"):
                # RFC 3986: brackets delimit an IPv6 literal in authority,
                # they are not part of the address — socket.getaddrinfo (and
                # therefore create_connection) cannot resolve "[::1]".
                host = host[1:-1]
            with contextlib.suppress(ValueError):
                port = int(host_port.rsplit(":", 1)[1])
    return host, port


def _resolve_probe_base(provider: str) -> str:
    """Resolve the probe endpoint with the CLIENT's own precedence (round-6).

    ``YIALPHA_LLM_BACKEND_URL`` (config backend_url, what the chat client's
    ``self.base_url`` carries) wins FIRST, then the provider's own env
    override (e.g. ``ZHIPU_CN_BASE_URL``), then the spec default. Returns ""
    for providers outside the OpenAI-compatible registry.
    """
    from yialpha.llm_clients.openai_client import OPENAI_COMPATIBLE_PROVIDERS

    spec = OPENAI_COMPATIBLE_PROVIDERS.get(provider)
    if spec is None:
        return ""
    if os.environ.get("YIALPHA_LLM_BACKEND_URL", "").strip():
        return os.environ["YIALPHA_LLM_BACKEND_URL"].strip()
    if spec.base_url_env and os.environ.get(spec.base_url_env, "").strip():
        return os.environ[spec.base_url_env].strip()
    return spec.base_url or ""


# The variables ``yialpha.dataflows.utils.proxy_map`` reads. The row below
# judges exactly what that function acts on; the two lists move together.
_PROXY_MAP_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


def run_health(ticker: str = "SPY") -> dict:
    """Run the preflight checks; returns ``{ok, checks: [{name, ok, hint}]}``.

    The web UI prints a check's ``hint`` whatever its colour, so a green
    check carries text only when it is information (an HTTP status, why a
    probe was vacuous) — never the advice for the red branch.
    """
    checks: list[dict] = []

    def check(name: str, cond: bool, hint: str = "") -> None:
        checks.append({"name": name, "ok": bool(cond), "hint": hint})

    # 1) Python deps — PySocks is load-bearing for the SOCKS5 proxy that
    #    yfinance / market data / the Binance vendor all traverse.
    for mod in ("socks", "yfinance", "pandas", "httpx", "dotenv"):
        try:
            importlib.import_module(mod)
            check(f"dep {mod}", True)
        except ImportError:
            hint = 'pip install "requests[socks]"' if mod == "socks" else f"pip install {mod}"
            check(f"dep {mod}", False, hint)

    # 2) env / key — .env loads via load_dotenv(usecwd=True), so it is only
    #    present when the process was started from the project root. The key
    #    requirement is satisfied by either the provider's single-key var
    #    (api_key_env) or a populated key pool (GLM Coding Plan: ZHIPU*_API_KEYS).
    from yialpha.llm_clients.api_key_env import get_api_key_env
    from yialpha.llm_clients.key_pool import api_key_pool, has_pool

    provider = os.environ.get("YIALPHA_LLM_PROVIDER", "openai")
    key_env = get_api_key_env(provider) or f"{provider.upper()} API KEY"
    pool = api_key_pool(provider)
    key = os.environ.get(get_api_key_env(provider) or "", "")
    # A hint is advice for the red branch. The web UI prints whatever text a
    # check carries, green or red, so a passing check must not carry it: a
    # green "DEEPSEEK_API_KEY set" next to ".env not loaded" reads as a
    # failure (seen on a healthy install, 2026-12-13).
    key_ok = bool(key) or (has_pool(provider) and bool(pool))
    check(
        f"{key_env} set",
        key_ok,
        "" if key_ok else ".env not loaded — start from the project root (dir with .env)",
    )
    provider_set = bool(os.environ.get("YIALPHA_LLM_PROVIDER"))
    check(
        "YIALPHA_LLM_PROVIDER set",
        provider_set,
        "" if provider_set else ".env missing YIALPHA_LLM_PROVIDER",
    )

    # 3) proxy port reachable (TCP probe of the resolved proxy host:port —
    #    SOCKS5_PROXY first, then ALL_PROXY/HTTPS_PROXY/HTTP_PROXY)
    host, port = _resolve_proxy_probe()
    try:
        socket.create_connection((host, port), timeout=3).close()
        check(f"proxy {host}:{port} reachable", True)
    except OSError:
        check(f"proxy {host}:{port} reachable", False, "confirm V2Ray/Xray on that port")

    # 3b) proxy variables exported as EMPTY strings (round-18). python-dotenv
    #     never overrides a variable that is already in the environment, even
    #     with an empty value, so `.env` cannot repair this and the vendor
    #     calls go direct. The row exists only in the suspicious state — a
    #     blank variable while none is usable — so the healthy paths keep
    #     their exact row list.
    blank = [name for name in _PROXY_MAP_VARS if name in os.environ and not os.environ[name].strip()]
    if blank and not any(os.environ.get(name, "").strip() for name in _PROXY_MAP_VARS):
        check(
            "proxy variables usable",
            False,
            "a proxy variable is exported as an empty string; .env cannot override it — "
            "unset it or export a URL",
        )

    # 4) yfinance real pull — proves the proxy + data path end to end (the
    #    news pull in 4b does the same for its own endpoint).
    stock = None
    try:
        import yfinance as yf

        stock = yf.Ticker(ticker)
        df = stock.history(period="5d", auto_adjust=True)
        pulled = len(df) > 0
        check(
            f"yfinance pulled {ticker}",
            pulled,
            "" if pulled else "proxy / PySocks / Yahoo rate-limit",
        )
    except Exception as e:  # noqa: BLE001 -- surface the raw failure for triage
        check(f"yfinance pulled {ticker}", False, repr(e)[:140])

    # 4b) yfinance news — its own Yahoo endpoint, so its own check: prices can
    #     answer while news is gone. News is a core, fail-closed category, so
    #     with this endpoint dead every analysis stops at the news analyst —
    #     which is what happened on 2026-11-29 with a yfinance release that
    #     still posted to an endpoint Yahoo had retired (HTTP 404), while this
    #     list read 10/10 because it only pulled prices. An empty list is
    #     green only when the endpoint really answered with a story list:
    #     yfinance hides a JSON decode error by default
    #     (``yf.config.debug.hide_exceptions``) and returns ``[]``, so an HTML
    #     error page — the retired-endpoint shape — read as green until
    #     2026-12-13. The setting is off for this one call and restored after.
    if stock is None:
        check(
            f"yfinance news for {ticker}", False,
            "not probed: the yfinance ticker could not be created (see the price check)",
        )
    else:
        debug = getattr(getattr(yf, "config", None), "debug", None)
        hide_exceptions = getattr(debug, "hide_exceptions", None)
        if debug is not None and hide_exceptions is not None:
            debug.hide_exceptions = False
        try:
            stories = stock.get_news(count=1)
            if not isinstance(stories, list):
                raise TypeError(
                    f"unexpected reply from Yahoo's news endpoint: {type(stories).__name__}"
                )
            check(f"yfinance news for {ticker}", True)
        except Exception as e:  # noqa: BLE001 -- surface the raw failure for triage
            # The hint is built here, in the red branch only: a green check
            # carries no text derived from what the network returned.
            check(
                f"yfinance news for {ticker}",
                False,
                f"{repr(e)[:110]}; news is a core category — an analysis "
                "would stop at the news analyst",
            )
        finally:
            if debug is not None and hide_exceptions is not None:
                debug.hide_exceptions = hide_exceptions

    # 5) Provider connectivity — free GET .../models, zero LLM
    #    (chat-completion) cost. DeepSeek keeps its historical /v1/models
    #    branch; every OTHER OpenAI-compatible provider resolves the endpoint
    #    the same way the client does (provider base_url_env override →
    #    YIALPHA_LLM_BACKEND_URL → spec default) and probes {base}/models
    #    (round-6: the GLM setups this project actually runs reported a
    #    vacuous True here — "probe implemented for deepseek only" — so a
    #    wrong endpoint/key only surfaced mid-run). Reachability semantics:
    #    transport error = red; 401/403 = red (key); any other HTTP status =
    #    green (the host+auth answered — a 404 just means no models-listing
    #    route, which chat completions do not depend on). Native providers
    #    (anthropic/google/azure/bedrock) keep the key-presence-only report.
    if provider == "deepseek" and key:
        try:
            import httpx

            r = httpx.get(
                "https://api.deepseek.com/v1/models",
                headers={"Authorization": f"Bearer {key}"},
                timeout=12,
            )
            hint = f"HTTP {r.status_code}"
            if r.status_code in (401, 403):
                hint += " (key invalid / no credit)"
            check("DeepSeek API reachable", r.status_code == 200, hint)
        except Exception as e:  # noqa: BLE001 -- surface the raw failure for triage
            check("DeepSeek API reachable", False, repr(e)[:140])
    elif provider != "deepseek":
        from yialpha.llm_clients.openai_client import OPENAI_COMPATIBLE_PROVIDERS

        spec = OPENAI_COMPATIBLE_PROVIDERS.get(provider)
        base = _resolve_probe_base(provider)
        probe_key = key or (pool[0] if pool else "")
        if spec is None or not base or not probe_key or spec.is_local:
            check(
                f"{provider} API reachable",
                True,
                "no probeable endpoint/key resolved; key presence checked above",
            )
        else:
            try:
                import httpx

                r = httpx.get(
                    base.rstrip("/") + "/models",
                    headers={"Authorization": f"Bearer {probe_key}"},
                    timeout=12,
                )
                ok = r.status_code < 500 and r.status_code not in (401, 403)
                hint = f"HTTP {r.status_code} from {base}"
                if r.status_code in (401, 403):
                    hint += " (key invalid / no credit / wrong endpoint tier)"
                check(f"{provider} API reachable", ok, hint)
            except Exception as e:  # noqa: BLE001 -- surface the raw failure for triage
                check(f"{provider} API reachable", False, repr(e)[:140])

    return {"ok": all(c["ok"] for c in checks), "checks": checks}
