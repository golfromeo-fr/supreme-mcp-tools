"""
Main Management UI Application.

NiceGUI-based web interface for managing MCP tools.

Run with:
    python -m mcp_ui
    # OR
    python -m mcp_ui.management_ui

Port is read from config/ports.json (reserved.management_ui) or
via MCP_UI_PORT environment variable.

Layout (2026-08 overhaul): ui.drawer navigation with the live tool list,
per-tool tab panels (Overview / Extensions / Env Vars / Auth), targeted
panel refreshes instead of full-page teardown, and a 10s status poll.
"""

import asyncio
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any
from collections.abc import Callable

from fastapi.responses import RedirectResponse
from dotenv import load_dotenv
from nicegui import ui, app as nicegui_app

# Set up structured logging
from .logging_config import setup_logging, get_logger
setup_logging(os.environ.get("MCP_UI_LOG_LEVEL", "INFO"))
logger = get_logger(__name__)

# Load environment variables from .env file
load_dotenv()


def _load_ports_config() -> dict:
    """
    Load the central ports configuration.

    Returns:
        Dictionary with ports configuration
    """
    possible_paths = [
        Path(__file__).parent.parent / "config" / "ports.json",
        Path(__file__).parent.parent / "ports.json",
    ]

    for path in possible_paths:
        if path.exists():
            try:
                with Path(path).open() as f:
                    return json.load(f)
            except Exception:
                pass

    raise ValueError(
        "ports.json not found. Please create config/ports.json with "
        "'reserved.management_ui' port."
    )


def _get_ui_port_from_config() -> int | None:
    """Get the UI port from ports.json."""
    try:
        ports_config = _load_ports_config()
        return ports_config.get("reserved", {}).get("management_ui")
    except Exception:
        return None


def _get_default_ui_port() -> int:
    """Get default UI port from config or environment."""
    # First check environment variable
    env_port = os.environ.get("MCP_UI_PORT")
    if env_port:
        return int(env_port)

    # Then check ports.json
    port = _get_ui_port_from_config()
    if port:
        return port

    # No fallback - require configuration
    raise ValueError(
        "UI port not configured. Set MCP_UI_PORT environment variable or "
        "create config/ports.json with reserved.management_ui port."
    )


def _get_ui_theme() -> str:
    """Get UI theme from environment or config."""
    env_theme = os.environ.get("MCP_UI_THEME")
    if env_theme:
        return env_theme
    try:
        ports_config = _load_ports_config()
        return ports_config.get("ui", {}).get("theme", "dark")
    except Exception:
        return "dark"


_storage_secret: str | None = None


def _get_storage_secret() -> str:
    """Get storage secret from environment, secrets file, or generate one.

    The secret signs session cookies (required by app.storage.user). It is
    resolved once per process and cached so both the run_with() and ui.run()
    call sites see the same value.

    Security: there is deliberately NO hardcoded fallback. Without a configured
    secret, an ephemeral random one is generated — sessions survive only until
    restart, and cookies signed with a leaked hardcoded default could be
    forged to bypass login.
    """
    global _storage_secret
    if _storage_secret:
        return _storage_secret

    secret = os.environ.get("MCP_UI_SECRET")
    if secret:
        _storage_secret = secret
        return secret

    # Check secrets file
    secrets_file = Path.home() / ".mcp_ui" / "secrets"
    if secrets_file.exists():
        try:
            with Path(secrets_file).open() as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        parts = line.split("=", 1)
                        if len(parts) == 2 and parts[0].strip() == "MCP_UI_SECRET":
                            _storage_secret = parts[1].strip()
                            return _storage_secret
        except Exception:
            pass

    # Ephemeral per-process secret: logins reset on restart, nothing forgeable.
    import secrets as _secrets

    _storage_secret = _secrets.token_hex(32)
    logger.warning(
        "MCP_UI_SECRET is not set — using an ephemeral in-memory secret. "
        "All logins are invalidated on restart. Set MCP_UI_SECRET for persistence."
    )
    return _storage_secret


# ---------------------------------------------------------------------------
# Session credential sealing (audit 2026-10-01 P1-2): the per-user mcp_key
# used to sit PLAINTEXT in .nicegui/storage-user-*.json (mode 664 at the
# time of the audit). It is now stored Fernet-encrypted under the same
# secret that signs the session cookies. Rotation invalidates the stored
# value naturally: the stale key decrypts fine but fails central auth,
# forcing a re-login. With an ephemeral secret the sealing is per-process
# only — same lifetime as the sessions themselves.
# ---------------------------------------------------------------------------

_fernet = None


def _session_cipher():
    global _fernet
    if _fernet is None:
        import base64
        import hashlib

        from cryptography.fernet import Fernet
        digest = hashlib.sha256(_get_storage_secret().encode()).digest()
        _fernet = Fernet(base64.urlsafe_b64encode(digest))
    return _fernet


_SEALED_FIELDS = ("mcp_key", "fresh_mcp_key", "bootstrapped_key")


def _seal_session(payload: dict) -> dict:
    """Session payload for storage.user: credential fields sealed, rest as-is."""
    stored = dict(payload)
    cipher = _session_cipher()
    for name in _SEALED_FIELDS:
        value = stored.pop(name, None)
        if value:
            stored[f"{name}_enc"] = cipher.encrypt(value.encode()).decode()
    return stored


def _seal_value(value: str | None) -> str | None:
    if not value:
        return None
    return _session_cipher().encrypt(value.encode()).decode()


def _unseal_value(token: str | None) -> str | None:
    if not token:
        return None
    try:
        return _session_cipher().decrypt(token.encode()).decode()
    except Exception:
        return None  # stale/foreign secret — treat as absent (re-login)


# =============================================================================
# Configuration
# =============================================================================

ENV_USERNAME = "MCP_UI_USERNAME"
ENV_PASSWORD = "MCP_UI_PASSWORD"

POLL_INTERVAL_SECONDS = 10.0


def _safe_redirect_target(target: str) -> str:
    """Restrict post-login redirects to same-site absolute paths."""
    return target if target.startswith("/") and not target.startswith("//") else "/"


# =============================================================================
# Imports
# =============================================================================

from .api_client import get_client
from .state import get_state
from .components import ToolList, show_success, show_error, show_global_tool_settings
from .components.tool_card import ToolOverview, render_empty_state, render_loading_state
from .components.data_sources_box import DataSourcesBox
from .components.actions_box import ActionsBox
from .components.auth_box import AuthBox
from .components.env_var_editor import EnvVarEditor, parse_env_vars_from_api
from .components.presets_panel import PresetsPanel
from .components.memory_tab import render_memory_tab
from .components.users_tab import render_users_tab
from .components.loading import loading_spinner


# =============================================================================
# Global State
# =============================================================================

_api_client = None


def _session_tool_filter() -> set[str] | None:
    """Server names the current session may see, or None = unrestricted
    (mono sessions, admins, or legacy sessions without a servers field).
    multi mode: users are limited to their store `servers` grant — the
    sidebar shows only those tools (enforcement stays server-side; this is
    presentation). An EMPTY grant list means the user sees no tools."""
    try:
        if not nicegui_app.storage.user.get("authenticated"):
            return None
        if nicegui_app.storage.user.get("role", "user") == "admin":
            return None
        servers = nicegui_app.storage.user.get("servers")
        if servers is None:
            return None
        return set(servers)
    except Exception:
        return None


def _session_central_key() -> str | None:
    """Central credential of the logged-in user (per-user audit on 8200).

    F02 (review 2026-12-03): this used to return the per-user key ONLY for
    admins and None for everyone else — and None made api_client fall back to
    the env MCP_MANAGEMENT_API_KEY (the break-glass ADMIN key). A non-admin
    session therefore acted with full admin power on 8200 (rotate tool keys,
    edit env, flip masks). Now every authenticated session uses its OWN key;
    the env-key fallback applies only when there is no per-user key (mono).
    Central rejects non-admin keys, so a non-admin can no longer ride the admin
    credential. None outside a request context."""
    try:
        if nicegui_app.storage.user.get("authenticated"):
            return _unseal_value(nicegui_app.storage.user.get("mcp_key_enc"))
    except Exception:
        pass
    return None


def get_api_client():
    """Get or create the API client."""
    global _api_client
    if _api_client is None:
        _api_client = get_client()
        _api_client.session_key_getter = _session_central_key
    return _api_client


def stored_env_password() -> str:
    """The configured ENV admin password (default 'admin') — ONE resolver so
    the login check and the default-password refusal can never disagree
    (F10, review 2026-10-24: try_login_user used to duplicate this read)."""
    return os.environ.get(ENV_PASSWORD) or "admin"


def verify_credentials(username: str, password: str) -> bool:
    """Check credentials against env config with per-credential defaults.

    Either MCP_UI_USERNAME or MCP_UI_PASSWORD may be overridden independently;
    unset values fall back to admin/admin. Comparison is constant-time.
    """
    stored_username = os.environ.get(ENV_USERNAME) or "admin"
    stored_password = stored_env_password()
    user_ok = hmac.compare_digest((username or "").encode(), stored_username.encode())
    pass_ok = hmac.compare_digest((password or "").encode(), stored_password.encode())
    return user_ok and pass_ok


def _multi_user_mode() -> bool:
    """E3: multi-user is active when MCP_AUTH_MODE=multi (round 2 decision)."""
    return os.environ.get("MCP_AUTH_MODE", "").strip().lower() == "multi"


def try_login_user(username: str, password: str) -> dict:
    """E3-M2 login resolution.

    multi mode: authenticate against the user store (per-user accounts);
    the ENV admin pair remains a break-glass path that write-through
    bootstraps the admin user on first use. mono mode: legacy env login.

    Returns the session payload {"username", "role", "mcp_key", "authenticated"}
    or raises ValueError with a user-facing message.
    """
    if not _multi_user_mode():
        if verify_credentials(username, password):
            # P1-1 mono twin (review 2026-10-18): the store-seeding path
            # refuses the default password on a non-loopback bind — the
            # mono env-pair login must not open it either. Only the literal
            # DEFAULT password is refused; an operator-set MCP_UI_PASSWORD
            # is fine on any bind.
            from tools.shared.users_store import _ui_bind_non_loopback
            if stored_env_password() == "admin" and _ui_bind_non_loopback():
                raise ValueError(
                    "default admin/admin login refused on a non-loopback "
                    "bind — set MCP_UI_PASSWORD (and MCP_UI_USERNAME if "
                    "wanted) first")
            # servers=None → sidebar unrestricted (mono sees every tool)
            return {"username": username or "admin", "role": "admin",
                    "mcp_key": None, "authenticated": True, "servers": None}
        raise ValueError("Wrong username or password")

    from tools.shared import users_store

    store_user = users_store.authenticate(username, password)
    if store_user is not None:
        if not store_user.get("enabled", True):
            raise ValueError("This account is disabled.")
        return {"username": store_user["username"],
                "role": store_user.get("role", "user"),
                "mcp_key": users_store.get_user_record(
                    store_user["username"]
                ).get("mcp_key"),
                "authenticated": True,
                "servers": list(store_user.get("servers") or [])}
    # break-glass: the env admin pair bootstraps the store admin (once)
    if verify_credentials(username, password):
        admin_name = (username or "admin").lower()
        try:
            created = users_store.create_user(
                admin_name, password, role="admin",
                servers=["simplemcp", "ragmcp", "seekmcp", "memorymcp",
                            "databasemcp", "convertermcp"],
            )
            logger.warning(
                f"[E3] store admin '{admin_name}' bootstrapped from legacy env "
                "login — mcp_key shown once in the UI"
            )
            return {"username": admin_name, "role": "admin",
                    "mcp_key": created["mcp_key"], "authenticated": True,
                    "bootstrapped_key": created["mcp_key"],
                    "servers": list(created["servers"])}
        except ValueError as e:
            # admin already exists in the store under this name but the
            # password mismatched — surface as a failed login, not an error
            if "already exists" in str(e):
                raise ValueError("Wrong username or password") from e
            if "8 characters" in str(e):
                # Counter-review 2026-10-27 (R2-1): the raw ValueError is
                # misleading here — the operator typed their ENV password
                # (e.g. admin/admin) and the store rejects it for length.
                # In the pod (which the image pins to multi) the default-
                # password admin is ALSO refused on a non-loopback bind, so
                # the store can end up with NO admin at all. Name the fix.
                raise ValueError(
                    "MCP_UI_PASSWORD must be at least 8 characters to "
                    "bootstrap the store admin (the pod runs multi-user and "
                    "refuses the default admin/admin on non-loopback binds). "
                    "Set MCP_UI_PASSWORD (and MCP_UI_USERNAME) in the "
                    ".env, then sign in with it."
                ) from e
            raise
    raise ValueError("Wrong username or password")


@ui.page("/users")
def users_page() -> None:
    """E3: user-account management page — admin only, multi mode only."""
    if not (_multi_user_mode()
            and nicegui_app.storage.user.get("role", "user") == "admin"
            and nicegui_app.storage.user.get("authenticated", False)):
        ui.navigate.to("/")
        return
    with ui.column().classes("w-full max-w-4xl p-4 gap-2 mx-auto"):
        with ui.row().classes("w-full items-center gap-2"):
            ui.button("Back", icon="arrow_back", on_click=lambda: ui.navigate.to("/"))                .props("flat dense")
            ui.label("User accounts").classes("text-h6")
        _users_container = ui.column().classes("w-full")
        render_users_tab(_users_container)


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    """Clamped int from the environment (MCP_UI_LOG_* view defaults)."""
    raw = str(os.environ.get(name, "")).strip()
    try:
        return max(lo, min(hi, int(raw))) if raw else default
    except ValueError:
        return default


@ui.page("/logs")
async def logs_page() -> None:
    """Launcher log viewer — admin only (central /api/logs is admin-gated).
    Reads the log through the central API, so it shows the launcher's own
    view of the world whether it runs on the host or in the node image.
    View defaults (tail/font/cols/rows/max) come from MCP_UI_LOG_* in .env;
    the in-page controls adjust the live session."""
    if not (nicegui_app.storage.user.get("authenticated", False)
            and nicegui_app.storage.user.get("role", "user") == "admin"):
        ui.navigate.to("/")
        return

    view = {
        "font": _env_int("MCP_UI_LOG_FONT", 12, 8, 24),   # px
        "cols": _env_int("MCP_UI_LOG_COLS", 160, 40, 1000),   # characters per line
        "rows": _env_int("MCP_UI_LOG_ROWS", 30, 10, 400),   # lines
        "max": os.environ.get("MCP_UI_LOG_MAX", "").strip().lower() in ("1", "true", "yes", "on"),
    }
    tail_default = _env_int("MCP_UI_LOG_TAIL", 500, 50, 20000)
    tail_size = {"value": tail_default}
    nums: dict = {}

    with ui.column().classes("w-full p-4 gap-2"):
        with ui.row().classes("w-full items-center gap-2"):
            ui.button("Back", icon="arrow_back",
                      on_click=lambda: ui.navigate.to("/")).props("flat dense")
            ui.label("Launcher log").classes("text-h6")
            ui.space()
            auto = ui.switch("Auto", value=True)
            # NOTE: the select's value MUST be one of its option keys
            # (NiceGUI raises at page build otherwise — the 500 lesson)
            tail_options = sorted({200, 500, 1000, 2000, 5000, 10000, tail_default})
            ui.select({v: str(v) for v in tail_options}, value=tail_default,
                      label="tail",
                      on_change=lambda e: tail_size.update(value=e.value),
                      ).classes("w-28").props("dense outlined")
        with ui.row().classes("w-full items-center gap-2"):
            grep_input = ui.input(placeholder="filter (substring, case-insensitive)")
            grep_input.classes("w-96").props("dense outlined clearable")
            ui.button("Refresh", icon="refresh", on_click=lambda: refresh())
            ui.space()
            ui.switch("Max out", value=view["max"], on_change=lambda e: set_max(e.value))
            for label, key in (("font", "font"), ("cols", "cols"), ("rows", "rows")):
                ui.label(label).classes("text-caption opacity-60")
                ui.button(icon="remove", on_click=lambda k=key: bump(k, -1)) \
                    .props("flat dense size=sm").tooltip(f"smaller {label}")
                # precision=0: nicegui 4.2 no longer rounds the stored value
                # from format alone (view stores int via set_value).
                num = ui.number(value=view[key], format="%.0f", precision=0,
                                on_change=lambda e, k=key: set_value(k, e.value))
                num.classes("w-24").props("dense outlined hide-bottom-space")
                nums[key] = num
                ui.button(icon="add", on_click=lambda k=key: bump(k, +1)) \
                    .props("flat dense size=sm").tooltip(f"bigger {label}")
        meta = ui.label("").classes("text-caption opacity-60")
        log_view = ui.log(max_lines=20000).classes("w-full font-mono")

    def apply_view() -> None:
        if view["max"]:
            css = "width:100%; height:calc(100vh - 250px);"
        else:
            height = int(view["rows"] * view["font"] * 1.35)
            css = f"width:{view['cols']}ch; height:{height}px;"
        css += f"font-size:{view['font']}px; line-height:1.35;"
        log_view.style(replace=css)

    def set_value(key: str, value) -> None:
        if value is None:
            return
        view[key] = int(value)
        apply_view()

    def bump(key: str, delta: int) -> None:
        bounds = {"font": (8, 24), "cols": (40, 1000), "rows": (10, 400)}[key]
        view[key] = max(bounds[0], min(bounds[1], view[key] + delta))
        nums[key].value = view[key]  # routes through set_value -> apply_view

    def set_max(enabled: bool) -> None:
        view["max"] = bool(enabled)
        apply_view()

    async def refresh() -> None:
        response = await get_api_client().get_logs(
            tail=tail_size["value"], grep=(grep_input.value or "").strip() or None)
        log_view.clear()
        if response.success and isinstance(response.data, dict):
            lines = response.data.get("lines", [])
            for line in lines:
                log_view.push(line)
            shown = f"{len(lines)} lines"
            if response.data.get("grep"):
                shown += f" (of {response.data.get('total_lines')} in file)"
            meta.set_text(f"{response.data.get('file') or '(no log file)'} · {shown}")
        else:
            meta.set_text(response.error or "failed to read the launcher log")

    async def auto_tick() -> None:
        if auto.value:
            await refresh()

    apply_view()
    await refresh()
    ui.timer(5.0, auto_tick)


# =============================================================================
# Page Functions
# =============================================================================

@ui.page("/login")
def login(redirect_to: str = "/") -> RedirectResponse | None:
    """Login page route."""
    logger.debug(f"Login page called, redirect_to={redirect_to}")

    def try_login() -> None:
        """Try to log in with the provided credentials (store or legacy env)."""
        try:
            session = try_login_user(username.value, password.value)
        except ValueError as e:
            show_error(str(e))
            return
        nicegui_app.storage.user.update(_seal_session(dict(session)))
        show_success("Login successful!")
        if session.get("bootstrapped_key"):
            ui.notify(
                "Multi-user mode: your admin MCP key was created — copy it now, "
                "it will not be shown again.",
                type="warning", duration=0, close_button="Got it",
            )
            nicegui_app.storage.user.update(
                {"fresh_mcp_key": _seal_value(session["bootstrapped_key"])})
        ui.navigate.to(_safe_redirect_target(redirect_to))

    # If already authenticated, redirect to main page
    if nicegui_app.storage.user.get("authenticated", False):
        return RedirectResponse("/")

    # Center via flex, NOT Quasar's absolute-center: absolutely-positioned
    # + transformed containers break hit-testing for client events (buttons
    # render but their click events never reach the server).
    with ui.column().classes("w-full h-screen items-center justify-center"):
        with ui.card():
            ui.label("Management UI Login").classes("text-h5 mb-4")
            username = ui.input("Username").on("keydown.enter", try_login).classes("w-full mb-2")
            # NOTE: no password_toggle_button here — NiceGUI 3.16.0's toggle
            # breaks event wiring for every element after it on the page
            # (bisected 2026-09-04: with the toggle, the Log in button's
            # on_click never fires; without it, everything works).
            password = ui.input("Password", password=True).on(
                "keydown.enter", try_login
            ).classes("w-full mb-4")
            ui.button("Log in", on_click=try_login).classes("w-full")

    return None


async def _refresh_tools(tools_filter: set[str] | None = None) -> None:
    """Refresh the tools list from the API.

    tools_filter: server names the session may see (computed at page build,
    where storage.user is bound — background refreshes have no storage
    context). None = unrestricted."""
    logger.info("action: refresh_tools started")

    state = get_state()
    state.loading_tools = True
    state.last_error = None
    state.tool_detail_cache.clear()

    try:
        client = get_api_client()
        response = await client.get_tools()

        if response.success:
            tools = response.data
            if tools_filter is not None:
                tools = [t for t in tools if t.name in tools_filter]
            state.set_tools(tools)
            state.connection_status = "connected"
            logger.info(f"action: refresh_tools success count={len(tools)}")
        else:
            state.set_error(response.error)
            show_error(f"Connection error: {response.error}")

    except Exception as e:
        state.connection_status = "error"
        state.last_error = str(e)
        show_error(f"Unexpected error: {e}")
    finally:
        state.loading_tools = False

    logger.debug(f"_refresh_tools completed, tools: {len(state.tools)}")


async def _open_tool_settings(state) -> None:
    """Open the global tool settings dialog."""
    from .components.tool_settings import _load_tools_config, _save_tools_config
    from launcher.tools_config import discover_tools_from_server, merge_discovered_tools
    from launcher.env_manager import load_auth_config

    servers = [tool.name for tool in state.tools]

    # Discover tools for servers that have empty tool lists in config
    config = _load_tools_config()
    needs_update = False
    for tool_info in state.tools:
        server_name = tool_info.name
        if not config.get("tools", {}).get(server_name) and tool_info.mcp_port:
            # In-pod the MCP ports are NOT on 127.0.0.1 — the discovery host
            # is overridden via MCP_DISCOVERY_HOST (e.g. the node hostname).
            discovery_host = os.environ.get("MCP_DISCOVERY_HOST", "127.0.0.1")
            mcp_url = f"http://{discovery_host}:{tool_info.mcp_port}/mcp"
            auth_cfg = load_auth_config(server_name)
            api_key = auth_cfg.get("api_key")
            discovered = await discover_tools_from_server(mcp_url, api_key=api_key)
            if discovered:
                # UNION, never replace: a live tools/list hides masked
                # functions (E1) — replacing the entry would permanently
                # drop them from the inventory, so a later re-discovery
                # could never restore them after unmasking.
                config = merge_discovered_tools(
                    config, {server_name: discovered})
                needs_update = True

    if needs_update:
        _save_tools_config(config)

    await show_global_tool_settings(servers)


def _purge_session_file() -> None:
    """F4 (review 2026-10-24): delete THIS browser session's on-disk
    ``.nicegui/storage-user-<id>.json`` on logout. storage.user.clear() only
    empties the in-memory dict — the sealed mcp_key used to survive in the
    file until the age-based pruner removed it. Best-effort: a missing
    request context or an already-gone file is fine (the key still went)."""
    try:
        from nicegui import request as ng_request
        sid = ng_request.session.get("id")
        if not sid:
            return
        # Drop the in-memory persistent dict FIRST so NiceGUI's request
        # teardown cannot write the file back after we unlink it.
        nicegui_app.storage._users.pop(sid, None)  # pylint: disable=protected-access
        (Path.cwd() / ".nicegui" / f"storage-user-{sid}.json").unlink(missing_ok=True)
        logger.info("Purged session storage file on logout")
    except Exception as e:
        logger.debug(f"Session-file purge skipped: {e}")


@ui.page("/")
async def main_page() -> None:
    """Main management page route."""
    logger.info("page: main_page loaded")

    # Check authentication inside the page function
    if not nicegui_app.storage.user.get("authenticated", False):
        ui.navigate.to("/login?redirect_to=/")
        return

    # F02 (review 2026-12-03): the central management API (8200) is admin-only —
    # it accepts the env break-glass key and enabled ADMIN user keys, and rejects
    # non-admin keys. The management UI is therefore an admin surface in multi
    # mode (as /users and /logs already are). A non-admin session must not reach
    # it: it used to fall back to the env admin key and mutate as admin. Mono
    # sessions carry role=admin, so they are unaffected.
    if _multi_user_mode() and nicegui_app.storage.user.get("role", "user") != "admin":
        ui.dark_mode(True)
        with ui.column().classes("absolute-center gap-3 w-96"):
            ui.label("MCP Tools Management").classes("text-h5")
            ui.label("The management UI is admin-only. Your account has the "
                     "'user' role — access your granted tools through your MCP "
                     "client instead.").classes("text-caption opacity-70")

            def _nonadmin_logout() -> None:
                nicegui_app.storage.user.clear()
                _purge_session_file()
                ui.navigate.to("/login")

            ui.button("Logout", icon="logout", on_click=_nonadmin_logout).props("flat")
        return

    def logout() -> None:
        nicegui_app.storage.user.clear()
        _purge_session_file()
        ui.navigate.to("/login")

    state = get_state()
    # per-user sidebar filter: computed HERE because storage.user is bound
    # during page build; background refreshes would fail-open to unrestricted
    tool_filter = _session_tool_filter()

    # Set up theme
    theme = _get_ui_theme()
    dark_handle = ui.dark_mode()
    if theme == "dark":
        dark_handle.enable()

    # Design tokens: consistent radii and a subtle drawer border in both modes
    ui.add_css("""
        .q-card { border-radius: 12px; }
        .q-drawer { border-right: 1px solid rgba(127, 127, 127, 0.2); }
    """)

    # === Region rebuilds: container.clear() + rebuild into the container ===
    # The @ui.refreshable pattern re-rendered into the ambient slot stack and
    # appended duplicate layouts whenever the page function re-ran (reconnect)
    # or handlers refreshed from outside the original slot. Explicit
    # containers are slot-safe by construction. The containers themselves are
    # created in the layout section below; these closures resolve them (and
    # the handlers) at call time.

    def rebuild_status_chip():
        chip_container.clear()
        with chip_container:
            connected = state.connection_status == "connected"
            ui.badge(
                state.connection_status,
                color="green" if connected else "red",
            ).classes("text-xs")

    def rebuild_error_banner():
        banner_container.clear()
        with banner_container:
            if state.last_error:
                show_error(
                    f"Connection error: {state.last_error}",
                    on_dismiss=lambda: (state.set_error(None), rebuild_error_banner()),
                    on_retry=on_refresh_tools,
                )

    def rebuild_sidebar():
        sidebar_container.clear()
        with sidebar_container:
            ToolList(
                tools=state.tools,
                selected_tool=state.selected_tool,
                on_select=on_select,
                on_refresh=on_refresh_tools,
                loading=state.loading_tools,
            )

    async def rebuild_content():
        """Rebuild the content area, serialized: overlapping rebuilds (tool
        selection + a status poll, say) used to interleave clear→await→build
        and APPEND a second copy of the whole tab structure (duplicated
        Memory Explorer, 2026-09-07). A rebuild that was superseded while
        waiting for the lock exits without rendering."""
        nonlocal _rebuild_generation
        _rebuild_generation += 1
        my_generation = _rebuild_generation
        async with _rebuild_lock:
            if my_generation != _rebuild_generation:
                return  # a newer rebuild is queued — ours would be stale
            content_container.clear()
            with content_container:
                await _render_content_area(state, handlers)

    def schedule_content_rebuild() -> None:
        """Content rebuild is async (env/auth fetches); schedule from sync handlers."""
        asyncio.create_task(rebuild_content())

    # === Handlers ===

    async def fetch_tool_detail(tool_name: str) -> None:
        """Fetch detail, extensions, and env vars for the selected tool.

        Every await is a chance for the user to select a different tool — a
        stale fetch must not write its results into shared state (UI-9 race).
        """
        client = get_api_client()
        tool_task = asyncio.create_task(client.get_tool(tool_name))
        ext_task = asyncio.create_task(client.get_extensions(tool_name))
        env_task = asyncio.create_task(client.get_tool_env(tool_name))

        tool_response = await tool_task
        if get_state().selected_tool != tool_name:
            return
        if tool_response.success:
            state.selected_tool_detail = tool_response.data
            await rebuild_content()
        else:
            state.selected_tool_detail = None
            show_error(f"Error loading tool: {tool_response.error}")

        ext_response = await ext_task
        if get_state().selected_tool != tool_name:
            return
        if ext_response.success and state.selected_tool_detail:
            state.selected_tool_detail.extensions = ext_response.data
            await rebuild_content()

        env_response = await env_task
        if get_state().selected_tool != tool_name:
            return
        if env_response.success and env_response.data:
            env_vars = parse_env_vars_from_api(env_response.data)
            state.env_variables = env_vars
            state.env_cache[tool_name] = env_vars
        else:
            state.env_variables = state.env_cache.get(tool_name, [])

        if state.selected_tool_detail:
            state.tool_detail_cache[tool_name] = state.selected_tool_detail
        state.loading_detail = False
        await rebuild_content()

    def on_select(tool_name: str) -> None:
        state = get_state()
        if state.selected_tool == tool_name:
            return
        state.active_tab = _resolve_sticky_tab(state.active_tab, tool_name == "memorymcp")
        state.select_tool(tool_name)
        cached = state.tool_detail_cache.get(tool_name)
        if cached:
            state.selected_tool_detail = cached
            state.loading_detail = False
        else:
            state.loading_detail = True
            state.selected_tool_detail = None
            state.env_variables = state.env_cache.get(tool_name, [])
        rebuild_sidebar()
        schedule_content_rebuild()
        if not cached:
            asyncio.create_task(fetch_tool_detail(tool_name))

    async def on_refresh_tools() -> None:
        await _refresh_tools(tools_filter=tool_filter)
        rebuild_sidebar()
        await rebuild_content()

    async def on_query(ext_name: str, params: dict[str, Any] | None = None) -> None:
        state = get_state()
        if not state.selected_tool:
            return
        try:
            response = await get_api_client().query_extension(
                state.selected_tool, ext_name, params
            )
            if response.success:
                for ext in (
                    state.selected_tool_detail.extensions if state.selected_tool_detail else []
                ):
                    if ext.name == ext_name:
                        ext.data = response.data
                        break
                show_success("Query successful")
                schedule_content_rebuild()
            else:
                show_error(f"Query failed: {response.error}")
        except Exception as e:
            show_error(f"Query failed: {e}")

    async def on_execute(ext_name: str, params: dict[str, Any] | None = None) -> None:
        state = get_state()
        if not state.selected_tool:
            return
        try:
            response = await get_api_client().execute_extension(
                state.selected_tool, ext_name, params
            )
            if response.success:
                show_success("Action executed successfully")
            else:
                show_error(f"Execution failed: {response.error}")
        except Exception as e:
            show_error(f"Execution failed: {e}")

    async def on_env_update(tool_name: str, var_name: str, value: str) -> None:
        """Handle environment variable update."""
        try:
            response = await get_api_client().update_tool_env(tool_name, {var_name: value})
            if response.success:
                show_success(f"Updated {var_name}")
                state.env_cache.pop(tool_name, None)  # force re-fetch at next render
                schedule_content_rebuild()
            else:
                show_error(f"Failed to update {var_name}: {response.error}")
        except Exception as e:
            show_error(f"Failed to update {var_name}: {e}")

    async def on_env_delete(tool_name: str, var_name: str) -> None:
        """Handle environment variable deletion."""
        try:
            response = await get_api_client().delete_tool_env(tool_name, var_name)
            if response.success:
                show_success(f"Removed {var_name}")
                state.env_cache.pop(tool_name, None)
                schedule_content_rebuild()
            else:
                show_error(f"Failed to delete {var_name}: {response.error}")
        except Exception as e:
            show_error(f"Failed to delete {var_name}: {e}")

    async def on_auth_update(tool_name: str, new_api_key: str) -> None:
        """Handle auth key update."""
        try:
            response = await get_api_client().update_tool_auth(tool_name, new_api_key)
            if response.success:
                show_success("Authorization key updated - restart tool to take effect")
                state.tool_auth.pop(tool_name, None)
                schedule_content_rebuild()
            else:
                show_error(f"Failed to update auth key: {response.error}")
        except Exception as e:
            show_error(f"Failed to update auth key: {e}")

    handlers = {
        "on_query": on_query,
        "on_execute": on_execute,
        "on_env_update": on_env_update,
        "on_env_delete": on_env_delete,
        "on_auth_update": on_auth_update,
        "schedule_content_rebuild": schedule_content_rebuild,
    }

    async def poll_status() -> None:
        """Periodic status poll: updates badges in place, never rebuilds panels."""
        state = get_state()
        response = await get_api_client().get_tools()
        if response.success:
            tools = response.data
            # keep the session's per-user grant filter (without this the
            # poller re-broadens the list the page build had filtered)
            # N1 (review 2026-12-03): this read `tools_filter` (plural) — a name
            # that exists only as _refresh_tools's parameter — so every poll for
            # a session WITH a filter raised NameError (status never refreshed).
            if tool_filter is not None:
                tools = [t for t in tools if t.name in tool_filter]
            old_status = {t.name: t.status for t in state.tools}
            state.set_tools(tools)
            state.connection_status = "connected"
            new_status = {t.name: t.status for t in state.tools}
            rebuild_status_chip()
            rebuild_sidebar()
            if new_status != old_status:
                # A selected tool changed state — refresh the visible detail.
                schedule_content_rebuild()
        else:
            state.connection_status = "disconnected"
            rebuild_status_chip()

    # === HEADER ===
    # Deliberately minimal: title + live status only. Buttons live in the
    # drawer's bottom block — header rows clip on narrow windows, the drawer
    # cannot (this is where the Logout button "disappeared" to).
    with ui.header().classes("w-full p-3"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("MCP Tools Management").classes("text-h6")
            chip_container = ui.row().classes("items-center")

    # === DRAWER: tool navigation ===
    is_admin = (_multi_user_mode() is False) or \
        nicegui_app.storage.user.get("role", "user") == "admin"
    # behavior=desktop pins the drawer open on narrow viewports too — Quasar's
    # default switches to an overlay below 1024px, hiding the navigation
    # (behavior change vs NiceGUI 3.9, where the drawer showed at any width).
    # mt-auto pins the action block to the drawer bottom, always visible.
    with ui.drawer(side="left").props("bordered behavior=desktop"):
        with ui.column().classes("w-full h-full p-3 gap-2"):
            sidebar_container = ui.column().classes("w-full gap-2")
            with ui.column().classes("w-full gap-2 mt-auto"):
                ui.separator()
                if _multi_user_mode() and nicegui_app.storage.user.get("role", "user") == "admin":
                    ui.button(
                        "Users",
                        icon="groups",
                        on_click=lambda: ui.navigate.to("/users"),
                    ).classes("w-full").tooltip("Manage user accounts (E3 multi-user)")
                if is_admin:
                    ui.button(
                        "Logs",
                        icon="receipt_long",
                        on_click=lambda: ui.navigate.to("/logs"),
                    ).classes("w-full").tooltip("Tail the launcher log (admin)")
                # E3: global mask editing is an admin operation — hide the
                # entry for non-admin sessions (surface-level; central also
                # gates in M3 style).
                if is_admin:
                    ui.button(
                        "Function Masks",
                        icon="visibility_off",
                        on_click=lambda: _open_tool_settings(state),
                    ).classes("w-full").tooltip("Enable or disable functions per server")
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-1"):
                        ui.icon("dark_mode", size="xs")
                        ui.label("Dark mode").classes("text-caption")
                    ui.switch(value=theme == "dark", on_change=lambda e: dark_handle.set_value(e.value))
                ui.button("Logout", icon="logout", on_click=logout).classes("w-full").props("flat")

    # === CONTENT ===
    with ui.column().classes("w-full p-4 gap-2"):
        banner_container = ui.column().classes("w-full")
        content_container = ui.column().classes("w-full")
    _rebuild_lock = asyncio.Lock()
    _rebuild_generation = 0

    rebuild_status_chip()
    rebuild_error_banner()
    rebuild_sidebar()
    await rebuild_content()

    # Initial load: ALWAYS fetch with this session's filter. state is a
    # process-wide singleton - without this, a new connection renders the
    # previous session's unfiltered tool list (a user-key session would see
    # tools its grant doesn't cover).
    if not state.loading_tools:
        await _refresh_tools(tools_filter=tool_filter)
        rebuild_sidebar()
        await rebuild_content()

    # Live status: poll without tearing down the user's open panels
    ui.timer(POLL_INTERVAL_SECONDS, poll_status)


def _resolve_sticky_tab(active_tab: str, memory_tab_available: bool) -> str:
    """Keep the user's tab across tool switches; the Memory tab exists only on
    memorymcp, so a tab the incoming tool can't serve falls back to Overview."""
    if active_tab == "memory" and not memory_tab_available:
        return "overview"
    return active_tab


async def _render_content_area(state, handlers: dict) -> None:
    """Render the detail area for the selected tool: tabs or empty state.

    ``handlers`` carries the page-level callbacks (on_query, on_execute,
    on_env_update, on_env_delete, on_auth_update) — these live as closures in
    main_page and must be passed down; referencing them directly here raises
    NameError at render time.
    """
    if state.selected_tool is None:
        render_empty_state()
        return

    detail = state.selected_tool_detail
    is_memory = detail is not None and detail.name == "memorymcp"
    # Render value only: while a fresh memorymcp detail is still loading the
    # Memory tab doesn't exist yet — show Overview without losing the choice.
    initial_tab = _resolve_sticky_tab(state.active_tab, is_memory)
    with ui.tabs(value=initial_tab, on_change=lambda e: setattr(state, "active_tab", e.value)).classes("w-full") as tabs:
        ui.tab("overview", icon="dashboard", label="Overview")
        if is_memory:
            ui.tab("memory", icon="memory", label="Memory")
        ui.tab("functions", icon="checklist", label="Functions")
        ui.tab("extensions", icon="extension", label="Extensions")
        ui.tab("env", icon="tune", label="Env Vars")
        ui.tab("auth", icon="key", label="Auth")

    with ui.tab_panels(tabs, value=initial_tab).classes("w-full"):
        with ui.tab_panel("overview"):
            await _render_overview_tab(state, detail, handlers)
        if is_memory:
            with ui.tab_panel("memory"):
                _memory_panel = ui.column().classes("w-full")
                render_memory_tab(
                    _memory_panel,
                    api_key=_unseal_value(nicegui_app.storage.user.get("mcp_key_enc")),
                )
        with ui.tab_panel("functions"):
            _render_functions_tab(state, detail, handlers)
        with ui.tab_panel("extensions"):
            _render_extensions_tab(state, detail, handlers)
        with ui.tab_panel("env"):
            await _render_env_tab(state, detail, handlers)
        with ui.tab_panel("auth"):
            await _render_auth_tab(state, detail, handlers)


def _render_functions_tab(state, detail, handlers: dict) -> None:
    """Functions tab: every MCP function of this server with mask state,
    an inline mask toggle, and usage counts from the request_stats extension."""
    if detail is None:
        if state.loading_detail:
            loading_spinner(f"Loading {state.selected_tool} functions...")
        else:
            ui.label("Tool details not loaded.").classes("text-grey")
        return

    from .components.tool_settings import (
        apply_function_mask, get_disabled_tools, get_function_descriptions,
        get_server_tools,
    )

    server_name = detail.name
    descriptions = get_function_descriptions(server_name)
    inventory = get_server_tools(server_name)
    disabled = set(get_disabled_tools(server_name))
    all_functions = sorted(set(inventory) | set(disabled))

    if not all_functions:
        with ui.card().classes("w-full"):
            ui.label("No function inventory for this server").classes("text-h6 mb-2")
            ui.label(
                "The launcher has not discovered functions for this server yet. "
                "Open Function Masks once while the server is online to populate it."
            ).classes("text-grey text-sm")
        return

    # Usage counts from the request_stats extension (per-process, resets on
    # launcher restart; absent on servers without the common extensions).
    usage = {}
    for ext in detail.extensions:
        if ext.name == "request_stats" and ext.data:
            usage = ext.data.get("by_tool", {}) or {}
            break

    # All functions are listed — masked ones stay visible with their switches
    # (user spec: "keep the switch with the masked functions and showing the
    # masked functions too"), each with its description and usage.
    on_mask_change = handlers.get("schedule_content_rebuild")

    with ui.column().classes("w-full gap-2"):
        ui.label(
            f"{len(all_functions)} functions — {len(disabled)} masked"
            if disabled else f"{len(all_functions)} functions — none masked"
        ).classes("text-body2 text-grey")

        # Sheet layout: aligned columns (Function | Description | Usage | Mask)
        grid_cols = "minmax(170px, 230px) minmax(240px, 1fr) 100px 64px"
        with ui.element("div").classes("w-full grid text-caption text-grey").style(
            f"grid-template-columns: {grid_cols}; gap: 4px 16px;"
        ):
            ui.label("Function").classes("font-medium")
            ui.label("Description")
            ui.label("Usage")
            ui.label("Mask")

        for fn in all_functions:
            is_masked = fn in disabled
            calls = usage.get(fn)
            with ui.element("div").classes(
                "w-full grid items-center py-1 border-t"
            ).style(f"grid-template-columns: {grid_cols}; gap: 4px 16px;"):
                with ui.column().classes("gap-0 min-w-0"):
                    with ui.row().classes("items-center gap-2"):
                        ui.label(fn).classes("font-mono text-sm")
                        if is_masked:
                            ui.badge("MASKED", color="orange").props("outline").classes("text-xs")
                fn_description = descriptions.get(fn, "")
                ui.label(
                    fn_description if fn_description else "—"
                ).classes("text-caption text-grey min-w-0")
                usage_label = ui.label(
                    f"{calls} calls" if calls is not None else "no usage data"
                ).classes("text-caption text-grey").tooltip(
                    "Call count since launcher start (from the "
                    "request_stats extension)" if calls is not None
                    else "Usage appears once this server's request_stats "
                         "extension has data"
                )
                # Bare switch: the column header already says "Mask", and the
                # "Enabled" label truncated the 64px cell.
                ui.switch(
                    value=not is_masked,
                    on_change=lambda e, s=server_name, f=fn:
                        apply_function_mask(s, f, e.value, on_done=on_mask_change),
                )


async def _render_overview_tab(state, detail, handlers: dict | None = None) -> None:
    """Overview tab: identity, status, special panels."""
    if detail is None:
        if state.loading_detail:
            render_loading_state(f"Loading {state.selected_tool}...")
        else:
            show_error(f"Could not load details for {state.selected_tool}")
        return

    ToolOverview(tool=detail)

    if detail.name == "databasemcp":
        await _render_presets_section(handlers or {})


async def _render_presets_section(handlers: dict) -> None:
    """databasemcp Overview: DB connection presets — always fetched fresh
    (same pattern as the Env Vars tab), with Connect/Disconnect actions."""
    client = get_api_client()
    response = await client.query_extension("databasemcp", "connection_presets")
    # The central proxy double-wraps tool responses: {"data": {"data": {...}}}.
    payload = response.data if isinstance(response.data, dict) else {}
    for _ in range(2):
        if "presets" not in payload and isinstance(payload.get("data"), dict):
            payload = payload["data"]
    presets_list: list[dict] = payload.get("presets", [])
    if not response.success:
        show_error(f"Presets unavailable: {response.error}")

    async def _run_preset_action(ext_name: str, params: dict) -> None:
        action = await client.execute_extension("databasemcp", ext_name, params)
        if not action.success:
            show_error(f"{ext_name} failed: {action.error}")
        else:
            # Central proxy wraps tool responses ({"result": {"result": ...}}
            # for actions, {"data": {"data": ...}} for queries) — unwrap.
            data = action.data if isinstance(action.data, dict) else {}
            for _ in range(3):
                if "success" in data:
                    break
                inner = data.get("result") or data.get("data")
                if not isinstance(inner, dict):
                    break
                data = inner
            if data.get("success", True):
                show_success(data.get("message", "Action executed"))
            else:
                show_error(data.get("message", "Action failed"))
        rebuild = handlers.get("schedule_content_rebuild")
        if rebuild:
            rebuild()

    async def _connect(number: str) -> None:
        await _run_preset_action("connect_preset", {"preset": number})

    async def _disconnect(name: str) -> None:
        await _run_preset_action("disconnect_connection", {"name": name})

    PresetsPanel(
        presets=presets_list,
        on_connect=_connect,
        on_disconnect=_disconnect,
        on_refresh=handlers.get("schedule_content_rebuild"),
    )


def _render_extensions_tab(state, detail, handlers: dict) -> None:
    """Extensions tab: data sources and actions, one expansion level each."""
    if detail is None:
        if state.loading_detail:
            loading_spinner(f"Loading {state.selected_tool} extensions...")
        else:
            ui.label("Tool details not loaded.").classes("text-grey")
        return

    if not detail.extensions:
        with ui.card().classes("w-full"):
            ui.label("No extensions registered").classes("text-h6 mb-2")
            ui.label(
                "This tool does not register any management extensions through the "
                "launcher's extension registry. Tool calls still work through the "
                "MCP endpoint — this panel only shows launcher-level extensions."
            ).classes("text-grey text-sm")
        return

    data_sources = [e for e in detail.extensions if e.type.value == "data_source"]
    actions = [e for e in detail.extensions if e.type.value == "action"]
    other = [
        e for e in detail.extensions
        if e.type.value not in ("data_source", "action")
    ]

    with ui.column().classes("w-full gap-3"):
        if data_sources:
            DataSourcesBox(extensions=data_sources, on_query=handlers.get("on_query"))
        if actions:
            ActionsBox(extensions=actions, on_execute=handlers.get("on_execute"))
        if other:
            ui.label(f"{len(other)} non-interactive extension(s) "
                     f"(event/stream) not shown here.").classes("text-caption text-grey")


async def _render_env_tab(state, detail, handlers: dict) -> None:
    """Env Vars tab: always fetch fresh values at render time."""
    if detail is None:
        ui.label("Select a tool to see its environment variables.").classes("text-grey")
        return

    env_variables = state.env_cache.get(detail.name, [])
    client = get_api_client()
    env_response = await client.get_tool_env(detail.name)
    if env_response.success and env_response.data:
        env_variables = parse_env_vars_from_api(env_response.data)
        state.env_variables = env_variables
        state.env_cache[detail.name] = env_variables

    EnvVarEditor(
        tool_name=detail.name,
        variables=env_variables,
        on_update=handlers.get("on_env_update"),
        on_delete=handlers.get("on_env_delete"),
    )


async def _render_auth_tab(state, detail, handlers: dict) -> None:
    """Auth tab: fetch current auth config at render time."""
    if detail is None:
        ui.label("Select a tool to see its authorization settings.").classes("text-grey")
        return

    tool_auth: dict = {}
    client = get_api_client()
    auth_response = await client.get_tool_auth(detail.name)
    if auth_response.success and auth_response.data:
        tool_auth = auth_response.data.get("api_key", {})
        state.tool_auth[detail.name] = tool_auth

    AuthBox(
        tool_name=detail.name,
        is_set=tool_auth.get("is_set", False),
        value_masked=tool_auth.get("value_masked"),
        on_update=handlers.get("on_auth_update"),
    )


# =============================================================================
# Entry point
# =============================================================================
# NOTE: there is deliberately NO ui.run_with(fastapi_app) at module scope.
# The earlier dual initialization (run_with at import + ui.run at startup)
# broke client event routing: pages rendered and sockets connected, but
# button events were dispatched into the wrong app instance and silently
# dropped. Standalone ui.run() in run_ui() is the single initialization.

logger.info("mcp_ui initialized (standalone ui.run() entry point)")


def _session_prune_days() -> int:
    """Session-file retention in days (F3, 2026-09-06); 0 disables pruning."""
    try:
        return max(0, int(os.environ.get("MCP_UI_SESSION_PRUNE_DAYS", "30")))
    except ValueError:
        return 30


def prune_stale_session_files(days: int, storage_dir: Path | None = None) -> int:
    """Delete NiceGUI ``storage-user-*.json`` session files idle > ``days``.

    Every browser session creates one file (cookie-session state only —
    nothing of value inside); 62 accumulated here in six months. Runs once
    at UI startup. Returns the number of files removed.
    """
    if days <= 0:
        return 0
    directory = Path(storage_dir) if storage_dir else Path.cwd() / ".nicegui"
    if not directory.is_dir():
        return 0
    cutoff = time.time() - days * 86400
    removed = 0
    for f in directory.glob("storage-user-*.json"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1
        except OSError as e:
            logger.warning(f"Could not prune session file {f.name}: {e}")
    return removed


def run_ui() -> None:
    """Run the UI server."""
    import signal
    import os
    import sys

    port = _get_default_ui_port()
    theme = _get_ui_theme()
    storage_secret = _get_storage_secret()

    host = os.environ.get("MCP_UI_HOST", "127.0.0.1")
    if not os.environ.get(ENV_USERNAME) and not os.environ.get(ENV_PASSWORD):
        logger.warning(
            "MCP_UI_USERNAME/MCP_UI_PASSWORD are unset — default admin/admin "
            f"credentials are active. UI is bound to {host}; set credentials "
            "before exposing it beyond localhost."
        )
    elif not os.environ.get(ENV_USERNAME) or not os.environ.get(ENV_PASSWORD):
        logger.warning(
            "Only one of MCP_UI_USERNAME/MCP_UI_PASSWORD is set — the other "
            "falls back to 'admin'."
        )

    logger.info(f"Starting UI server on port {port}, theme={theme}")

    pruned = prune_stale_session_files(days=_session_prune_days())
    if pruned:
        logger.info(f"Pruned {pruned} stale NiceGUI session file(s) (>30d idle)")

    run_kwargs = {
        "port": port,
        "host": os.environ.get("MCP_UI_HOST", "127.0.0.1"),
        "title": "MCP Tool Manager",
        "dark": theme == "dark",
        "reload": False,
        "show": False,
    }
    if storage_secret:
        run_kwargs["storage_secret"] = storage_secret

    # NiceGUI/uvicorn install their own signal handlers.
    # Use os._exit(0) to bypass NiceGUI's cleanup and ensure exit code 0.
    def _sigint_handler(signum, frame):
        logger.info("Received SIGINT, shutting down")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    # Install handler before NiceGUI starts
    signal.signal(signal.SIGINT, _sigint_handler)

    # Also handle SIGTERM
    def _sigterm_handler(signum, frame):
        logger.info("Received SIGTERM, shutting down")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    ui.run(**run_kwargs)


if __name__ in {"__main__", "__mp_main__"}:
    run_ui()
