import os
from pathlib import Path

import questionary
from dotenv import find_dotenv, set_key
from rich.console import Console

from yialpha.dataflows.utils import safe_ticker_component
from yialpha.llm_clients.api_key_env import get_api_key_env
from yialpha.llm_clients.model_catalog import get_model_options

from .models import AnalystType, AssetType

console = Console()

TICKER_INPUT_EXAMPLES = "SPY, AAPL, NVDA, BTC-USD"

ANALYST_ORDER = [
    ("Market Analyst", AnalystType.MARKET),
    ("Sentiment Analyst", AnalystType.SOCIAL),
    ("News Analyst", AnalystType.NEWS),
    ("Fundamentals Analyst", AnalystType.FUNDAMENTALS),
]

CRYPTO_SUFFIXES = ("-USD", "-USDT", "-USDC", "-BTC", "-ETH")


def is_valid_ticker_input(value: str) -> bool:
    """Whether a ticker entry passes the charset/shape pre-check only.

    Deliberately market-agnostic: it allows every character Yahoo symbols
    use (``.``/``-``/``^``/``=``) so an obvious typo is caught before the
    market gate runs — the gate's "unsupported market" error must only fire
    for charset-valid input, or a stray ``!`` would read as a policy
    rejection. WHICH markets are allowed is decided by the data layer's
    ``require_supported_market`` (US-listed equities + crypto only; see
    ``get_ticker``). Empty input is allowed (it defaults to SPY downstream).
    Values made of dots only are rejected: they pass the charset check but
    are path components that traverse out of the results/cache directories
    (``..``).
    """
    v = value.strip()
    return not v or (
        all(ch.isalnum() or ch in "._-^=" for ch in v)
        and len(v) <= 32
        and set(v) != {"."}
    )


def is_canonical_ymd(value: str) -> bool:
    """Whether ``value`` is a zero-padded canonical ``YYYY-MM-DD`` date.

    Bare ``strptime`` accepts non-canonical forms (``"2026-9-1"``); the
    strftime round-trip rejects them. Shared by the entry points that hand a
    date to a ``run_robust``/``run_batch`` subprocess (``run_robust --date``
    and the web ``/api/analyze`` endpoint): the child's own guard exits 2 on
    a non-canonical value, so the parents must reject exactly the same set —
    a task accepted upstream would flip to an error seconds later inside the
    subprocess (round-11: the two parents each kept a private copy of this
    check that could drift).
    """
    from datetime import datetime

    try:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d") == value
    except (ValueError, TypeError):
        return False


#: One wording for the future-date rejection, shared by every entry point so
#: it cannot drift (the web endpoint's 400 detail reads the same).
FUTURE_DATE_POLICY = "analysis date cannot be in the future"


def _local_today():
    """Today on the host's LOCAL calendar — the clock the future-date guard reads.

    Deliberately not the product's UTC clock (``stockstats_utils._utc_today``):
    the guard checks a date a human typed, against the same calendar the
    prompts offer as their default (``datetime.now().strftime("%Y-%m-%d")``),
    and the web endpoint's rule reads this clock too (``web/app.py``,
    ``api_analyze``: ``analysis_date > datetime.now().date()``). A UTC clock
    would refuse the local-today default between local 00:00 and 08:00 on a
    UTC+8 host. Tests freeze the clock by replacing this function.
    """
    from datetime import datetime

    return datetime.now().date()


def is_future_analysis_date(value: str, today=None) -> bool:
    """Whether a canonical ``YYYY-MM-DD`` is later than today (local calendar).

    Mirrors the web ``/api/analyze`` rule exactly (``web/app.py``:
    ``date.fromisoformat(req.date) > datetime.now().date()`` → "analysis date
    cannot be in the future") and the interactive prompt's. The batch
    frontends used to accept such a date and pay for the analysts on every
    attempt before the price staleness guard turned each price call into a
    core no-data sentinel. A value that is not a canonical date is not
    "future" here — its format is :func:`is_canonical_ymd`'s business, so the
    caller's format error keeps firing first.
    """
    from datetime import date, datetime

    if not is_canonical_ymd(value):
        return False
    current = _local_today() if today is None else today
    if isinstance(current, datetime):
        current = current.date()
    return date.fromisoformat(value) > current


def _ticker_prompt_error(value: str) -> str | None:
    """Validation message for the ticker prompt, or None when acceptable.

    Layered: charset first (:func:`is_valid_ticker_input` — a typo should
    read as a typo, not a policy rejection), then the shared market
    allowlist (``require_supported_market``) so an unsupported market
    (anything outside US-listed equities/ETFs and crypto) surfaces the
    policy message inside the
    prompt's retry loop instead of aborting the run after it. Empty input
    is charset-valid and skips the market gate (it defaults to SPY, a
    supported market, downstream).
    """
    if not is_valid_ticker_input(value):
        return "Please enter a valid ticker symbol, e.g. AAPL, BRK.B, BTC-USD."
    if not value.strip():
        return None
    from yialpha.dataflows.errors import UnsupportedMarketError
    from yialpha.dataflows.symbol_utils import require_supported_market

    try:
        require_supported_market(value)
    except UnsupportedMarketError as exc:
        return str(exc)
    return None


def get_ticker() -> str:
    """Prompt for a ticker symbol (US-listed stock/ETF or crypto only).

    Uses questionary.text (not typer.prompt, which strips trailing dot-suffixes
    like ``BRK.B`` on some shells). Validation is layered in the prompt's
    retry loop: charset/shape first, then the data layer's
    ``require_supported_market`` so unsupported markets are rejected with the
    policy message while the user can still retype. The authoritative gate
    re-runs after the prompt (questionary's validate is UI sugar, not a
    contract), then the resolved symbol is re-checked with the data layer's
    ``safe_ticker_component`` as the last line of defense: every path the CLI
    builds (results dir, locks) interpolates it.
    """
    ticker = questionary.text(
        f"Enter ticker symbol (e.g. {TICKER_INPUT_EXAMPLES}):",
        validate=lambda x: (_ticker_prompt_error(x) or True),
        style=questionary.Style(
            [
                ("text", "fg:green"),
                ("highlighted", "noinherit"),
            ]
        ),
    ).ask()

    if ticker is None:
        console.print("\n[red]No ticker symbol provided. Exiting...[/red]")
        exit(1)

    from yialpha.dataflows.errors import UnsupportedMarketError
    from yialpha.dataflows.symbol_utils import require_supported_market

    try:
        # Empty input defaults to SPY (a supported market), never to the gate.
        gated = require_supported_market(ticker) if ticker.strip() else "SPY"
    except UnsupportedMarketError as exc:
        console.print(f"\n[red]{exc}. Exiting...[/red]")
        exit(1)
    resolved = normalize_ticker_symbol(gated)
    try:
        safe_ticker_component(resolved)
    except ValueError as exc:
        console.print(f"\n[red]Invalid ticker symbol ({exc}). Exiting...[/red]")
        exit(1)
    return resolved


def normalize_ticker_symbol(ticker: str) -> str:
    """Resolve user input to its canonical Yahoo symbol (single source of truth).

    Delegates to the data layer's ``normalize_symbol`` so the symbol the CLI
    passes through the pipeline is exactly the one the data path will price
    (e.g. ``BTCUSD`` -> ``BTC-USD``; US equities pass through unchanged).
    Market admission is NOT this function's job — callers gate first with
    ``require_supported_market`` (US equities + crypto only). Falls back to
    the plain upper-case if the data layer is unavailable.
    """
    try:
        from yialpha.dataflows.symbol_utils import normalize_symbol

        return normalize_symbol(ticker)
    except Exception:
        return ticker.strip().upper()


def detect_asset_type(ticker: str) -> AssetType:
    """Classify on the canonical symbol so e.g. BTCUSD and BTC-USDT both read as
    crypto (#981/#982), matching what the data path will actually fetch.

    Whitelisted bases canonicalize to ``BASE-USD`` (dashed suffixes above),
    but compact ``<BASE>USDT``/``<BASE>USDC`` forms for bases OUTSIDE the
    Yahoo crypto whitelist — Binance tokenized-stock perps (MUUSDT, SPCXUSDT)
    and unlisted alts (PEPEUSDT, 1000PEPEUSDT) — survive normalization
    unchanged, so they need a second undashed check. No listed stock symbol
    ends in USDT/USDC, and spot forex (EURUSD) never reaches this check —
    the market allowlist gate rejects it at input — so the undashed form
    cannot misfire.
    """
    canonical = normalize_ticker_symbol(ticker)
    if canonical.endswith(CRYPTO_SUFFIXES):
        return AssetType.CRYPTO
    if canonical.replace("-", "").endswith(("USDT", "USDC")):
        return AssetType.CRYPTO
    return AssetType.STOCK


def filter_analysts_for_asset_type(
    analysts: list[AnalystType], asset_type: AssetType, ticker: str = ""
) -> list[AnalystType]:
    # Crypto spot and pure-crypto perps lack company fundamentals, so the
    # Fundamentals Analyst is dropped for them. A Binance tokenized-stock
    # perp (exchangeInfo underlyingType == EQUITY, e.g. MUUSDT tracking
    # Micron) keeps it: the analyst reads the UNDERLYING US equity through
    # the normal stock vendors (remap + nudge live in the analyst layer).
    # The applicability predicate lives in yialpha.graph.routing (shared
    # with the fundamentals node's runtime skip) so every entrance agrees;
    # STOCK is not in the drop set -> returns the full list unchanged
    # (baseline behavior); ticker defaults to "" so existing callers/tests
    # that never pass one keep the pre-perp-underlying behavior.
    from yialpha.graph.routing import fundamentals_applicable

    if asset_type not in (
        AssetType.CRYPTO,
        AssetType.CRYPTO_PERP,
        AssetType.CRYPTO_SPOT,
    ):
        return analysts
    filtered = list(analysts)
    if not fundamentals_applicable(asset_type.value, ticker):
        # crypto_native (default off): the flag-aware routing predicate
        # (single source, shared with the fundamentals node's runtime gate)
        # decides whether the analyst is kept for a pure-crypto instrument.
        # unknown_perp stays dropped on both sides — an unresolvable
        # contract gets no fabricated fundamentals. Flag off = the
        # historical drop, byte-for-byte.
        from yialpha.graph.routing import crypto_native_fundamentals_run

        if not crypto_native_fundamentals_run(asset_type.value, ticker):
            filtered = [
                analyst for analyst in filtered if analyst != AnalystType.FUNDAMENTALS
            ]
    # V2.3 positioning split: APPEND the Positioning Analyst for crypto_perp
    # runs when the flag is on (default off). Never user-selected; the
    # execution-plan builder pins its position right after "market", so the
    # append order here does not matter. Flag off -> the list is unchanged
    # (byte-compat). This one gate serves the CLI AND the batch runner (it
    # routes through this exact function).
    if asset_type == AssetType.CRYPTO_PERP:
        from yialpha.dataflows.config import get_config

        if get_config().get("positioning_split"):
            filtered.append(AnalystType.POSITIONING)
    return filtered


def resolve_run_analysts(
    selected: list[AnalystType], asset_type: AssetType, ticker: str = ""
) -> list[str]:
    """Analyst keys for graph construction: user selection + asset filter.

    Normalizes the user's checkbox selection to ANALYST_ORDER (the fixed
    ordering semantics run_analysis has always applied), then RE-APPLIES
    filter_analysts_for_asset_type. The checkbox's option set is the fixed
    four-key ANALYST_ORDER by design (POSITIONING is never user-selectable),
    so the filter's flag-appended POSITIONING cannot reach the user-selection
    funnel — callers must re-apply the single-source filter right before the
    graph is built, or the appended analyst is silently dropped and
    positioning_split runs dead end to end. The filter is idempotent on a
    user selection: it only drops the inapplicable FUNDAMENTALS and only
    appends POSITIONING — it never re-adds an analyst the user left
    unchecked. The appended analyst lands at the tail;
    build_analyst_execution_plan pins the real run order (positioning
    directly after market).
    """
    selected_set = {analyst.value for analyst in selected}
    normalized = [value for _, value in ANALYST_ORDER if value.value in selected_set]
    return [
        analyst.value
        for analyst in filter_analysts_for_asset_type(normalized, asset_type, ticker)
    ]


def select_analysts(
    asset_type: AssetType = AssetType.STOCK, ticker: str = ""
) -> list[AnalystType]:
    """Select analysts using an interactive checkbox."""
    available_analysts = filter_analysts_for_asset_type(
        [value for _, value in ANALYST_ORDER],
        asset_type,
        ticker,
    )
    choices = questionary.checkbox(
        "Select Your [Analysts Team]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in ANALYST_ORDER
            if value in available_analysts
        ],
        instruction="\n- Press Space to select/unselect analysts\n- Press 'a' to select/unselect all\n- Press Enter when done",
        validate=lambda x: len(x) > 0 or "You must select at least one analyst.",
        style=questionary.Style(
            [
                ("checkbox-selected", "fg:green"),
                ("selected", "fg:green noinherit"),
                ("highlighted", "noinherit"),
                ("pointer", "noinherit"),
            ]
        ),
    ).ask()

    if not choices:
        console.print("\n[red]No analysts selected. Exiting...[/red]")
        exit(1)

    return choices


def select_research_depth() -> int:
    """Select research depth using an interactive selection."""

    # Define research depth options with their corresponding values
    DEPTH_OPTIONS = [
        ("Shallow - Quick research, few debate and strategy discussion rounds", 1),
        ("Medium - Middle ground, moderate debate rounds and strategy discussion", 3),
        ("Deep - Comprehensive research, in depth debate and strategy discussion", 5),
    ]

    choice = questionary.select(
        "Select Your [Research Depth]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in DEPTH_OPTIONS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:yellow noinherit"),
                ("highlighted", "fg:yellow noinherit"),
                ("pointer", "fg:yellow noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No research depth selected. Exiting...[/red]")
        exit(1)

    return choice


# Mainstream OpenRouter chat-LLM provider namespaces. We surface the newest
# models from these rather than the universal-newest, which is dominated by
# niche/experimental releases. These are the general-purpose chat providers;
# more enterprise/specialised namespaces (nvidia, cohere, amazon, ...) tend to
# ship research/safety variants as their newest, so they're left out of the
# shortlist. Provider names are stable (unlike model IDs), so this rarely needs
# touching; anything not here is still reachable via Custom ID.
_OPENROUTER_MAINSTREAM = {
    "openai", "anthropic", "google", "deepseek", "qwen", "mistralai",
    "meta-llama", "x-ai", "z-ai", "minimax", "moonshotai",
}


def _fetch_openrouter_models() -> list[tuple[str, str]]:
    """Fetch available models from the OpenRouter API."""
    import requests
    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=10)
        resp.raise_for_status()
        models = resp.json().get("data", [])
        # Newest first so the top-N shown really is the latest available — the
        # API currently returns this order, but sort explicitly so the prompt's
        # "latest available" label holds regardless of response ordering.
        models.sort(key=lambda m: m.get("created") or 0, reverse=True)
        return [(m.get("name") or m["id"], m["id"]) for m in models]
    except Exception as e:
        console.print(f"\n[yellow]Could not fetch OpenRouter models: {e}[/yellow]")
        return []


def _require_text(message: str, hint: str) -> str:
    """Prompt for a required value; exit cleanly if the user cancels.

    ``questionary.text(...).ask()`` returns None on Ctrl-C/Esc; mirror the
    exit-on-cancel behavior of the other required selections so a cancelled
    prompt never returns an empty model/deployment that would fail downstream.
    """
    response = questionary.text(
        message,
        validate=lambda x: len(x.strip()) > 0 or hint,
    ).ask()
    if response is None:
        console.print("\n[red]Cancelled. Exiting...[/red]")
        exit(1)
    return response.strip()


def select_openrouter_model(mode: str) -> str:
    """Select an OpenRouter model from the newest available, or enter a custom ID.

    ``mode`` ("quick"/"deep") labels the prompt so the two consecutive
    OpenRouter selections are distinguishable, like the other providers (#1000).
    """
    models = _fetch_openrouter_models()  # newest first
    # Prefer the newest from mainstream providers so the shortlist isn't crowded
    # out by niche/experimental releases; fall back to all if none match.
    mainstream = [
        (name, mid) for name, mid in models
        if not mid.startswith("~")  # skip variant/alias duplicate routes
        and mid.split("/", 1)[0] in _OPENROUTER_MAINSTREAM
    ]
    top = (mainstream or models)[:5]

    choices = [questionary.Choice(name, value=mid) for name, mid in top]
    choices.append(questionary.Choice("Custom model ID", value="custom"))

    choice = questionary.select(
        f"Select Your [{mode.title()}-Thinking] OpenRouter Model (latest available):",
        choices=choices,
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style([
            ("selected", "fg:magenta noinherit"),
            ("highlighted", "fg:magenta noinherit"),
            ("pointer", "fg:magenta noinherit"),
        ]),
    ).ask()

    if choice is None:
        console.print("\n[red]No model selected. Exiting...[/red]")
        exit(1)
    if choice == "custom":
        return _require_text(
            "Enter OpenRouter model ID (e.g. google/gemma-4-26b-a4b-it):",
            "Please enter a model ID.",
        )
    return choice


def _prompt_custom_model_id() -> str:
    """Prompt user to type a custom model ID."""
    return _require_text("Enter model ID:", "Please enter a model ID.")


def _select_model(provider: str, mode: str) -> str:
    """Select a model for the given provider and mode (quick/deep)."""
    if provider.lower() == "openrouter":
        return select_openrouter_model(mode)

    if provider.lower() == "azure":
        return _require_text(
            f"Enter Azure deployment name ({mode}-thinking):",
            "Please enter a deployment name.",
        )

    choice = questionary.select(
        f"Select Your [{mode.title()}-Thinking LLM Engine]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in get_model_options(provider, mode)
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print(f"\n[red]No {mode} thinking llm engine selected. Exiting...[/red]")
        exit(1)

    if choice == "custom":
        return _prompt_custom_model_id()

    return choice


def select_shallow_thinking_agent(provider) -> str:
    """Select shallow thinking llm engine using an interactive selection."""
    return _select_model(provider, "quick")


def select_deep_thinking_agent(provider) -> str:
    """Select deep thinking llm engine using an interactive selection."""
    return _select_model(provider, "deep")

def _llm_provider_table() -> list[tuple[str, str, str | None]]:
    """(display_name, provider_key, base_url) for every supported provider.

    Shared by the interactive picker and by env-driven configuration so an
    env-set provider resolves to the same default endpoint the menu uses.
    Ollama users can point at a remote ollama-serve via OLLAMA_BASE_URL
    (convention from the broader Ollama ecosystem); falls back to the
    localhost default when unset.
    """
    ollama_url = os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
    return [
        ("OpenAI", "openai", "https://api.openai.com/v1"),
        ("Google", "google", None),
        ("Anthropic", "anthropic", "https://api.anthropic.com/"),
        ("xAI", "xai", "https://api.x.ai/v1"),
        ("DeepSeek", "deepseek", "https://api.deepseek.com"),
        ("Qwen", "qwen", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
        ("GLM", "glm", "https://open.bigmodel.cn/api/paas/v4/"),
        ("MiniMax", "minimax", "https://api.minimax.io/v1"),
        ("OpenRouter", "openrouter", "https://openrouter.ai/api/v1"),
        ("Mistral", "mistral", "https://api.mistral.ai/v1"),
        ("Kimi (Moonshot)", "kimi", "https://api.moonshot.ai/v1"),
        ("Groq", "groq", "https://api.groq.com/openai/v1"),
        ("NVIDIA NIM", "nvidia", "https://integrate.api.nvidia.com/v1"),
        ("Azure OpenAI", "azure", None),
        ("Amazon Bedrock", "bedrock", None),
        ("Ollama", "ollama", ollama_url),
        ("OpenAI-compatible (vLLM, LM Studio, llama.cpp, custom relay)", "openai_compatible", None),
    ]


def provider_default_url(provider_key: str) -> str | None:
    """Return the default backend URL for a provider key, or None if unknown."""
    key = provider_key.lower()
    for _, pk, url in _llm_provider_table():
        if pk == key:
            return url
    return None


def resolve_backend_url(
    provider: str, menu_url: str | None = None, env_url: str | None = None
) -> str | None:
    """Resolve the backend URL with the correct precedence.

    An explicit env override (``env_url``, from ``YIALPHA_LLM_BACKEND_URL``
    via ``DEFAULT_CONFIG['backend_url']``) is honored regardless of how the
    provider was chosen — interactively or from the environment (#978).
    Otherwise the menu/region URL, then the provider's default.
    """
    return env_url or menu_url or provider_default_url(provider)


def prompt_openai_compatible_url() -> str:
    """Prompt for a custom OpenAI-compatible endpoint base URL."""
    url = questionary.text(
        "Enter the OpenAI-compatible base URL "
        "(e.g. http://localhost:8000/v1 for vLLM, http://localhost:1234/v1 for LM Studio):",
        validate=lambda x: x.strip().startswith(("http://", "https://"))
        or "Enter a URL starting with http:// or https://",
    ).ask()
    if not url:
        console.print("\n[red]No endpoint URL provided. Exiting...[/red]")
        exit(1)
    return url.strip()


def select_llm_provider() -> tuple[str, str | None]:
    """Select the LLM provider and its API endpoint."""
    PROVIDERS = _llm_provider_table()

    choice = questionary.select(
        "Select your LLM Provider:",
        choices=[
            questionary.Choice(display, value=(provider_key, url))
            for display, provider_key, url in PROVIDERS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No LLM provider selected. Exiting...[/red]")
        exit(1)

    provider, url = choice
    return provider, url


def ask_openai_reasoning_effort() -> str:
    """Ask for OpenAI reasoning effort level."""
    choices = [
        questionary.Choice("Medium (Default)", "medium"),
        questionary.Choice("High (More thorough)", "high"),
        questionary.Choice("Low (Faster)", "low"),
    ]
    return questionary.select(
        "Select Reasoning Effort:",
        choices=choices,
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()


def ask_anthropic_effort() -> str | None:
    """Ask for Anthropic effort level.

    Controls token usage and response thoroughness on Claude 4.5 / 4.6 / 4.7
    models. The API also accepts "max"; we expose low/medium/high as the
    common selection range.
    """
    return questionary.select(
        "Select Effort Level:",
        choices=[
            questionary.Choice("High (recommended)", "high"),
            questionary.Choice("Medium (balanced)", "medium"),
            questionary.Choice("Low (faster, cheaper)", "low"),
        ],
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()


def ask_gemini_thinking_config() -> str | None:
    """Ask for Gemini thinking configuration.

    Returns thinking_level: "high" or "minimal".
    Client maps to appropriate API param based on model series.
    """
    return questionary.select(
        "Select Thinking Mode:",
        choices=[
            questionary.Choice("Enable Thinking (recommended)", "high"),
            questionary.Choice("Minimal/Disable Thinking", "minimal"),
        ],
        style=questionary.Style([
            ("selected", "fg:green noinherit"),
            ("highlighted", "fg:green noinherit"),
            ("pointer", "fg:green noinherit"),
        ]),
    ).ask()


def ask_glm_region() -> tuple[str, str]:
    """Ask which GLM platform (Z.AI international vs BigModel China) to use.

    Zhipu serves the same GLM models under two brands with separate
    accounts; keys aren't interchangeable. Returns (provider_key, backend_url).
    A cancelled prompt (Esc/Ctrl-C returns None) exits cleanly instead of
    blowing up on the tuple unpack at the call site.
    """
    choice = questionary.select(
        "Select GLM platform:",
        choices=[
            questionary.Choice(
                "Z.AI — api.z.ai (international, uses ZHIPU_API_KEY)",
                value=("glm", "https://api.z.ai/api/paas/v4/"),
            ),
            questionary.Choice(
                "BigModel — open.bigmodel.cn (China, uses ZHIPU_CN_API_KEY)",
                value=("glm-cn", "https://open.bigmodel.cn/api/paas/v4/"),
            ),
        ],
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()
    if choice is None:
        console.print("\n[red]No GLM platform selected. Exiting...[/red]")
        exit(1)
    return choice


def ask_qwen_region() -> tuple[str, str]:
    """Ask which Qwen region (international vs China) to use.

    Alibaba DashScope exposes two endpoints with separate accounts —
    a key from one region does NOT authenticate against the other
    (fixes #758). Returns (provider_key, backend_url). A cancelled prompt
    (Esc/Ctrl-C returns None) exits cleanly instead of blowing up on the
    tuple unpack at the call site.
    """
    choice = questionary.select(
        "Select Qwen region:",
        choices=[
            questionary.Choice(
                "International — dashscope-intl.aliyuncs.com (uses DASHSCOPE_API_KEY)",
                value=("qwen", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
            ),
            questionary.Choice(
                "China — dashscope.aliyuncs.com (uses DASHSCOPE_CN_API_KEY)",
                value=("qwen-cn", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            ),
        ],
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()
    if choice is None:
        console.print("\n[red]No Qwen region selected. Exiting...[/red]")
        exit(1)
    return choice


def ask_minimax_region() -> tuple[str, str]:
    """Ask which MiniMax region (global vs China) to use.

    MiniMax exposes two endpoints with separate accounts — a key from
    one region does NOT authenticate against the other. Returns
    (provider_key, backend_url). A cancelled prompt (Esc/Ctrl-C returns
    None) exits cleanly instead of blowing up on the tuple unpack at the
    call site.
    """
    choice = questionary.select(
        "Select MiniMax region:",
        choices=[
            questionary.Choice(
                "Global — api.minimax.io (uses MINIMAX_API_KEY)",
                value=("minimax", "https://api.minimax.io/v1"),
            ),
            questionary.Choice(
                "China — api.minimaxi.com (uses MINIMAX_CN_API_KEY)",
                value=("minimax-cn", "https://api.minimaxi.com/v1"),
            ),
        ],
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()
    if choice is None:
        console.print("\n[red]No MiniMax region selected. Exiting...[/red]")
        exit(1)
    return choice


def confirm_ollama_endpoint(url: str) -> None:
    """Show the resolved Ollama endpoint after provider selection.

    Surfaces three things the user benefits from seeing before model
    selection: which URL we'll actually hit, where it came from
    (`OLLAMA_BASE_URL` vs default), and a soft warning if the URL is
    missing the scheme/port that ollama-serve expects. The warning is
    advisory only — we don't reject malformed input, since the user may
    be doing something deliberately unusual (e.g. a reverse-proxy path).
    """
    from_env = os.environ.get("OLLAMA_BASE_URL")
    origin = " (from OLLAMA_BASE_URL)" if from_env and from_env == url else ""
    console.print(f"[green]✓ Using Ollama at {url}{origin}[/green]")

    if not url.startswith(("http://", "https://")):
        console.print(
            f"[yellow]Note: {url!r} is missing a scheme. "
            f"Ollama-serve typically expects a URL like "
            f"http://<host>:11434/v1.[/yellow]"
        )
    elif ":11434" not in url and "://localhost" not in url and "://127.0.0.1" not in url:
        # Soft hint when the port differs from the ollama-serve default
        # and the host isn't local (where users sometimes proxy on :80).
        console.print(
            f"[yellow]Note: {url!r} doesn't include port 11434. "
            f"Make sure your remote ollama-serve listens on the port "
            f"shown above.[/yellow]"
        )


def ensure_api_key(provider: str) -> str | None:
    """Make sure the API key for `provider` is available in the environment.

    If the env var is already set, returns its value untouched. Otherwise
    interactively prompts the user, persists the value to the project's
    .env file via python-dotenv's set_key (creating .env if needed), and
    exports it into os.environ so the current process picks it up.

    Returns None for providers that do not require a key (e.g. ollama)
    and for providers not found in the canonical mapping.
    """
    env_var = get_api_key_env(provider)
    if env_var is None:
        return None  # ollama / unknown — no key check possible

    # Key-optional providers (generic OpenAI-compatible / local servers) read the
    # key when present but must never force an interactive prompt.
    from yialpha.llm_clients.openai_client import OPENAI_COMPATIBLE_PROVIDERS
    spec = OPENAI_COMPATIBLE_PROVIDERS.get(provider.lower())
    if spec is not None and spec.key_optional:
        return os.environ.get(env_var)

    # Key-pool providers (GLM Coding Plan, yialpha/llm_clients/key_pool.py):
    # a populated *_API_KEYS pool satisfies the key requirement on its own —
    # return one of its keys instead of prompting for the single-key var.
    from yialpha.llm_clients.key_pool import api_key_pool, has_pool
    if has_pool(provider):
        pool = api_key_pool(provider)
        if pool:
            return pool[0]

    existing = os.environ.get(env_var)
    if existing:
        return existing

    console.print(
        f"\n[yellow]{env_var} is not set in your environment.[/yellow]"
    )
    key = questionary.password(
        f"Paste your {env_var} (will be saved to .env):",
        style=questionary.Style([
            ("text", "fg:cyan"),
            ("highlighted", "noinherit"),
        ]),
    ).ask()
    if not key:
        console.print(
            f"[red]Skipped. API calls will fail until {env_var} is set.[/red]"
        )
        return None

    env_path = find_dotenv(usecwd=True) or str(Path.cwd() / ".env")
    Path(env_path).touch(exist_ok=True)
    set_key(env_path, env_var, key)
    os.environ[env_var] = key
    console.print(f"[green]Saved {env_var} to {env_path}[/green]")
    return key


def ask_output_language() -> str:
    """Ask for report output language."""
    choice = questionary.select(
        "Select Output Language:",
        choices=[
            questionary.Choice("English (default)", "English"),
            questionary.Choice("Chinese (中文)", "Chinese"),
            questionary.Choice("Japanese (日本語)", "Japanese"),
            questionary.Choice("Korean (한국어)", "Korean"),
            questionary.Choice("Hindi (हिन्दी)", "Hindi"),
            questionary.Choice("Spanish (Español)", "Spanish"),
            questionary.Choice("Portuguese (Português)", "Portuguese"),
            questionary.Choice("French (Français)", "French"),
            questionary.Choice("German (Deutsch)", "German"),
            questionary.Choice("Arabic (العربية)", "Arabic"),
            questionary.Choice("Russian (Русский)", "Russian"),
            questionary.Choice("Custom language", "custom"),
        ],
        style=questionary.Style([
            ("selected", "fg:yellow noinherit"),
            ("highlighted", "fg:yellow noinherit"),
            ("pointer", "fg:yellow noinherit"),
        ]),
    ).ask()

    # Output language has a sensible default, so a cancel falls back to English
    # rather than exiting the run (unlike the required model/provider prompts).
    if choice is None:
        return "English"
    if choice == "custom":
        return (questionary.text(
            "Enter language name (e.g. Turkish, Vietnamese, Thai, Indonesian):",
            validate=lambda x: len(x.strip()) > 0 or "Please enter a language name.",
        ).ask() or "").strip() or "English"

    return choice
