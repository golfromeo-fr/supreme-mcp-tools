"""
Environment Variable Manager for MCP Tools.

Handles reading/writing environment variables across all tools:
- Discovers .env files (project root primary, per-tool fallback)
- Standardized config.json schema with secret/required/description metadata
- Comment-based history when updating values
- Runtime updates via os.environ (immediate for in-process tools)
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Project root: launcher/env_manager.py -> supreme-mcp-tools/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Cache for config.json schemas
_schema_cache: dict[str, dict[str, Any]] = {}


def find_env_file() -> Path:
    """
    Find the primary .env file.

    Search order:
    1. Project root .env
    2. Create at project root if nothing found

    Returns:
        Path to the .env file
    """
    root_env = PROJECT_ROOT / ".env"
    if root_env.exists():
        return root_env

    # Will be created on first write
    return root_env


def find_tool_env_file(tool_name: str) -> Path | None:
    """
    Check for a legacy per-tool .env file.

    Args:
        tool_name: Name of the tool

    Returns:
        Path to tool's .env if it exists, None otherwise
    """
    tool_env = PROJECT_ROOT / "tools" / tool_name / ".env"
    if tool_env.exists():
        return tool_env
    return None


def mask_value(value: str) -> str:
    """
    Mask a value for display, showing only the last 4 characters.

    Args:
        value: The raw value to mask

    Returns:
        Masked string like '****' or '****abcd'
    """
    if not value or len(value) <= 4:
        return "****"
    return f"****{value[-4:]}"


def load_env_schema(tool_name: str) -> dict[str, dict[str, Any]]:
    """
    Load environment variable schema from a tool's config.json.

    Handles both the new object format and legacy list format:
    - New: { "VAR_NAME": { "description": "...", "required": false, ... } }
    - Legacy: { "required": ["VAR1"], "optional": ["VAR2"] }

    Args:
        tool_name: Name of the tool

    Returns:
        Dict mapping variable names to their metadata.
        Returns empty dict if tool has no environment_variables section.
    """
    if tool_name in _schema_cache:
        return _schema_cache[tool_name]

    config_path = PROJECT_ROOT / "tools" / tool_name / "config.json"
    if not config_path.exists():
        logger.debug(f"No config.json found for tool {tool_name}")
        return {}

    try:
        with Path(config_path).open() as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error(f"Failed to read config.json for {tool_name}: {e}")
        return {}

    env_section = config.get("environment_variables", {})
    if not env_section:
        return {}

    # Detect format and normalize
    schema = _normalize_env_schema(env_section)

    _schema_cache[tool_name] = schema
    return schema


def _normalize_env_schema(env_section: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Normalize env section to the standard object-per-variable format.

    Handles legacy list format: { "required": [...], "optional": [...] }
    """
    # If it has "required" or "optional" keys with list values, it's the old format
    if "required" in env_section and isinstance(env_section.get("required"), list):
        return _migrate_list_format(env_section)

    # Already in object format - ensure all fields have defaults
    normalized = {}
    for var_name, var_meta in env_section.items():
        if isinstance(var_meta, dict):
            normalized[var_name] = {
                "description": var_meta.get("description", ""),
                "required": var_meta.get("required", False),
                "secret": var_meta.get("secret", True),
                "default": var_meta.get("default", ""),
                "options": var_meta.get("options", []),
                "type": var_meta.get("type", "string"),
                "minimum": var_meta.get("minimum"),
                "maximum": var_meta.get("maximum"),
            }
        else:
            # Unexpected format, treat as unknown
            normalized[var_name] = {
                "description": "",
                "required": False,
                "secret": True,
                "default": str(var_meta) if var_meta else "",
                "options": [],
                "type": "string",
                "minimum": None,
                "maximum": None,
            }
    return normalized


def _migrate_list_format(env_section: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Convert legacy list format to standard object format.

    Input:  { "required": ["VAR1"], "optional": ["VAR2"] }
    Output: { "VAR1": { "required": true, ... }, "VAR2": { "required": false, ... } }
    """
    normalized = {}

    for var_name in env_section.get("required", []):
        normalized[var_name] = {
            "description": "",
            "required": True,
            "secret": True,
            "default": "",
            "options": [],
        }

    for var_name in env_section.get("optional", []):
        normalized[var_name] = {
            "description": "",
            "required": False,
            "secret": True,
            "default": "",
            "options": [],
        }

    return normalized


def get_env_values(tool_name: str) -> dict[str, dict[str, Any]]:
    """
    Get environment variable values for a tool with metadata.

    Returns masked values for secret variables.

    Args:
        tool_name: Name of the tool

    Returns:
        Dict mapping variable names to their full metadata + current value info:
        {
            "VAR_NAME": {
                "description": "...",
                "required": false,
                "secret": true,
                "value_masked": "****abcd",
                "value_raw": "full_value",  # only for non-secret
                "is_set": true,
                "default": "",
                "options": []
            }
        }
    """
    schema = load_env_schema(tool_name)
    result = {}

    for var_name, meta in schema.items():
        raw_value = os.environ.get(var_name, "")
        is_set = bool(raw_value)
        is_secret = meta.get("secret", True)

        entry = {
            "description": meta.get("description", ""),
            "required": meta.get("required", False),
            "secret": is_secret,
            "value_masked": mask_value(raw_value) if is_secret else raw_value,
            "is_set": is_set,
            "default": meta.get("default", ""),
            "options": meta.get("options", []),
            "type": meta.get("type", "string"),
            "minimum": meta.get("minimum"),
            "maximum": meta.get("maximum"),
        }

        if not is_secret:
            entry["value_raw"] = raw_value

        result[var_name] = entry

    return result


def get_all_env_values() -> dict[str, dict[str, dict[str, Any]]]:
    """
    Get environment variable values for all tools that have config.json.

    Returns:
        Dict mapping tool names to their env var dicts.
    """
    tools_dir = PROJECT_ROOT / "tools"
    if not tools_dir.exists():
        return {}

    result = {}
    for tool_dir in sorted(tools_dir.iterdir()):
        if not tool_dir.is_dir():
            continue
        config_path = tool_dir / "config.json"
        if not config_path.exists():
            continue

        tool_name = tool_dir.name
        values = get_env_values(tool_name)
        if values:
            result[tool_name] = values

    return result


def _find_var_schema(var_name: str) -> dict[str, Any] | None:
    """
    Find the schema for a variable by searching all tool config.json files.

    Args:
        var_name: Name of the environment variable

    Returns:
        Schema dict or None if not found
    """
    tools_dir = PROJECT_ROOT / "tools"
    if not tools_dir.exists():
        return None

    for tool_dir in tools_dir.iterdir():
        if not tool_dir.is_dir():
            continue
        config_path = tool_dir / "config.json"
        if not config_path.exists():
            continue

        try:
            with Path(config_path).open() as f:
                config = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        env_section = config.get("environment_variables", {})
        if var_name in env_section:
            meta = env_section[var_name]
            if isinstance(meta, dict):
                return meta

    return None


def _validate_env_value(var_name: str, value: str, schema: dict[str, Any]) -> None:
    """
    Validate a value against a variable's schema.

    Args:
        var_name: Name of the variable (for error messages)
        value: The value to validate
        schema: The variable's schema from config.json

    Raises:
        ValueError: If validation fails
    """
    var_type = schema.get("type", "string")

    if var_type == "integer":
        try:
            int_val = int(value)
        except ValueError:
            raise ValueError(f"{var_name} must be an integer, got: {value!r}")

        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and int_val < minimum:
            raise ValueError(f"{var_name} must be >= {minimum}, got: {int_val}")
        if maximum is not None and int_val > maximum:
            raise ValueError(f"{var_name} must be <= {maximum}, got: {int_val}")

    elif var_type == "number":
        try:
            float_val = float(value)
        except ValueError:
            raise ValueError(f"{var_name} must be a number, got: {value!r}")

        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and float_val < minimum:
            raise ValueError(f"{var_name} must be >= {minimum}, got: {float_val}")
        if maximum is not None and float_val > maximum:
            raise ValueError(f"{var_name} must be <= {maximum}, got: {float_val}")

    elif var_type == "boolean":
        if value.lower() not in ("true", "false"):
            raise ValueError(f"{var_name} must be 'true' or 'false', got: {value!r}")


def _reject_newlines(var_name: str, value: str) -> None:
    """F43 (review 2026-12-03): a CR/LF in the value (or name) would inject
    arbitrary extra lines into .env, parsed by dotenv at the next boot.
    Rejected rather than written."""
    if any(ch in var_name for ch in "\r\n") or any(ch in value for ch in "\r\n"):
        raise ValueError("env variable name/value must not contain newline characters")


def set_env_value(var_name: str, value: str, persist: bool = True) -> bool:
    """
    Set an environment variable both in memory and optionally in .env file.

    Args:
        var_name: Environment variable name
        value: New value
        persist: Whether to also write to .env file

    Returns:
        True when the change is fully propagated — including non-db mode,
        where there is no shared state plane to update. False = db mode and
        the shared doc did not take the change (other nodes won't adopt it).

    Raises:
        ValueError: If value doesn't match the variable's type/constraints
    """
    # Validate value against schema if we can find it
    schema = _find_var_schema(var_name)
    if schema:
        _validate_env_value(var_name, value, schema)
    # Before the FIRST side effect: the runtime env and the cluster mirror
    # are written below, so a rejection raised in _update_env_file came too
    # late — the API answered 400 while the value was already live here and
    # mirrored to every node.
    _reject_newlines(var_name, value)

    # Update runtime environment immediately
    os.environ[var_name] = value
    logger.info(f"Set env var {var_name} (persist={persist})")

    # M4: mirror to the shared state — every node adopts at boot
    from tools.shared import cluster
    shared_state_updated = True  # non-db mode: nothing shared pending
    if cluster.is_db_mode():
        try:
            shared_state_updated = cluster.mirror_env(var_name, value)
        except Exception as e:
            logger.warning(f"[M4] env mirror failed for {var_name}: {e}")
            shared_state_updated = False

    if persist:
        env_path = find_env_file()
        try:
            _update_env_file(var_name, value, env_path)
        except OSError as e:
            # containers mount .env read-only — in db mode the shared doc
            # is authoritative and boot adoption re-applies the value
            if cluster.is_db_mode():
                logger.warning(
                    f"[M4] .env not writable ({e}); shared state doc is "
                    f"authoritative for {var_name} — adopted at next boot")
            else:
                raise

    # Invalidate schema cache if this var's tool schema might be affected
    # (schemas don't change, but this is a good practice)

    return shared_state_updated


def delete_env_value(var_name: str, persist: bool = True) -> bool:
    """
    Remove an environment variable from memory and optionally from .env file.

    Args:
        var_name: Environment variable name
        persist: Whether to also comment out in .env file

    Returns:
        True when the deletion is fully propagated — including non-db mode.
        False = db mode and the shared doc did not record the tombstone.
    """
    # Remove from runtime environment
    if var_name in os.environ:
        del os.environ[var_name]
        logger.info(f"Removed env var {var_name}")

    # M4: mirror the deletion to the shared state
    from tools.shared import cluster
    shared_state_updated = True  # non-db mode: nothing shared pending
    if cluster.is_db_mode():
        try:
            shared_state_updated = cluster.mirror_env(var_name, None)
        except Exception as e:
            logger.warning(f"[M4] env mirror failed for {var_name}: {e}")
            shared_state_updated = False

    if persist:
        env_path = find_env_file()
        try:
            _comment_out_env_line(var_name, env_path)
        except OSError as e:
            if cluster.is_db_mode():
                logger.warning(
                    f"[M4] .env not writable ({e}); shared state doc is "
                    f"authoritative for {var_name} deletion")
            else:
                raise

    return shared_state_updated


def _update_env_file(var_name: str, value: str, env_path: Path) -> None:
    """
    Update a variable in the .env file with comment-based history.

    On update:
    1. Comment out the existing active line for this var (with date)
    2. Append the new value at the end of the file (or after last comment for this var)

    Args:
        var_name: Variable name
        value: New value
        env_path: Path to .env file
    """
    # F43 (review 2026-12-03): a CR/LF in the value (or name) would inject
    # arbitrary extra lines into .env, parsed by dotenv at the next boot. Reject
    # newline characters rather than writing a multi-line injection.
    _reject_newlines(var_name, value)
    # Create file if it doesn't exist
    if not env_path.exists():
        env_path.parent.mkdir(parents=True, exist_ok=True)
        # R14 (review 2026-11-11): create with 0o640 like the update path —
        # the old plain open() gave a fresh .env 0644 (secrets world-readable).
        fd = os.open(str(env_path), os.O_WRONLY | os.O_CREAT, 0o640)
        with os.fdopen(fd, "w") as f:
            f.write(f"{var_name}={value}\n")
        logger.info(f"Created .env file at {env_path} with {var_name}")
        return

    try:
        import fcntl
        # L3 (review 2026-10-24): 0o640 not 0o644 — .env carries secrets and
        # is written here; the create-perm is the only mode a fresh file gets.
        fd = os.open(str(env_path), os.O_RDWR | os.O_CREAT, 0o640)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            content = os.read(fd, os.path.getsize(env_path) if env_path.exists() else 0).decode()
            lines = content.splitlines(True)

            active_indices = [i for i, line in enumerate(lines) if line.strip().startswith(f"{var_name}=")]

            now = datetime.now().strftime("%Y-%m-%d")
            new_line = f"{var_name}={value}\n"

            if active_indices:
                for idx in reversed(active_indices):
                    old_line = lines[idx].rstrip("\n")
                    lines[idx] = f"# {old_line}  # updated {now}\n"
                insert_at = active_indices[-1] + 1
                lines.insert(insert_at, new_line)
                logger.info(f"Updated {var_name} in .env ({len(active_indices)} old value(s) commented out)")
            else:
                if lines and not lines[-1].endswith("\n"):
                    lines.append("\n")
                elif lines and lines[-1].strip():
                    lines.append("\n")
                lines.append(new_line)
                logger.info(f"Added {var_name} to .env")

            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, "".join(lines).encode())
        finally:
            os.close(fd)
    except ImportError:
        with Path(env_path).open("r") as f:
            lines = f.readlines()

        active_indices = [i for i, line in enumerate(lines) if line.strip().startswith(f"{var_name}=")]

        now = datetime.now().strftime("%Y-%m-%d")
        new_line = f"{var_name}={value}\n"

        if active_indices:
            for idx in reversed(active_indices):
                old_line = lines[idx].rstrip("\n")
                lines[idx] = f"# {old_line}  # updated {now}\n"
            insert_at = active_indices[-1] + 1
            lines.insert(insert_at, new_line)
            logger.info(f"Updated {var_name} in .env ({len(active_indices)} old value(s) commented out)")
        else:
            if lines and not lines[-1].endswith("\n"):
                lines.append("\n")
            elif lines and lines[-1].strip():
                lines.append("\n")
            lines.append(new_line)
            logger.info(f"Added {var_name} to .env")

        with Path(env_path).open("w") as f:
            f.writelines(lines)


def _comment_out_env_line(var_name: str, env_path: Path) -> None:
    """
    Comment out (but keep) all active lines for a variable in the .env file.

    Args:
        var_name: Variable name
        env_path: Path to .env file
    """
    if not env_path.exists():
        return

    with Path(env_path).open("r") as f:
        lines = f.readlines()

    now = datetime.now().strftime("%Y-%m-%d")
    modified = False

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(f"{var_name}="):
            lines[i] = f"# {stripped}  # removed {now}\n"
            modified = True

    if modified:
        with Path(env_path).open("w") as f:
            f.writelines(lines)
        logger.info(f"Commented out {var_name} in .env")


def clear_schema_cache() -> None:
    """Clear the config.json schema cache. Useful after config changes."""
    _schema_cache.clear()


def get_tool_names() -> list[str]:
    """
    Get list of tool names that have config.json files.

    Returns:
        List of tool names
    """
    tools_dir = PROJECT_ROOT / "tools"
    if not tools_dir.exists():
        return []

    return sorted(
        d.name
        for d in tools_dir.iterdir()
        if d.is_dir() and (d / "config.json").exists()
    )


def load_auth_config(tool_name: str) -> dict[str, Any]:
    """
    Load auth config from tool's config.json.

    Args:
        tool_name: Name of the tool

    Returns:
        Dict with auth config, e.g. {"api_key": "secret"} or {} if not configured
    """
    config_path = PROJECT_ROOT / "tools" / tool_name / "config.json"
    if not config_path.exists():
        logger.debug(f"No config.json found for tool {tool_name}")
        return {}

    try:
        with Path(config_path).open() as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error(f"Failed to read config.json for {tool_name}: {e}")
        return {}

    return config.get("auth", {})


def resolve_tool_api_key(tool_name: str, config_key: str | None) -> str | None:
    """Env-first tool key resolution (audit 2026-10-01 P2-1).

    Same precedence as tools/shared/server_factory._resolve_api_key (which
    builds the MCP port's verifier): <NAME>_API_KEY > MCP_API_KEY >
    config.json value. Lets the 81xx management server accept the same key
    the MCP port accepts. Returns None when nothing is configured."""
    env_key = f"{tool_name.upper().replace('-', '_')}_API_KEY"
    return os.environ.get(env_key) or os.environ.get("MCP_API_KEY") or config_key


# ============================================================================
# M4/H2b — cluster snapshot (MIRROR-ONLY)
# ============================================================================
# Snapshots of env + auth values travel to the shared backend so a SECOND
# node can bootstrap. Contract:
#   - this code NEVER writes .env on the snapshot path (read-only mirror);
#   - restore is ADDITIVE: only variables missing from the node's .env are
#     appended (existing lines — and the history comments around them — are
#     never touched);
#   - raw secrets travel in the snapshot: same trust domain as users_store
#     (plaintext mcp_keys). Network backend only, never a public store.


def adopt_cluster_overrides() -> dict[str, list[str]]:
    """M4 boot hook: apply env + auth overrides mirrored by any node's
    central API. Called by the launcher BEFORE tool discovery so verifiers
    and tool imports see the cluster-authoritative values. Best-effort;
    json mode is a no-op."""
    from tools.shared import cluster
    if not cluster.is_db_mode():
        return {"env": [], "auth": []}

    return cluster.adopt_all()


def _schema_tools() -> list[str]:
    """Tool names that have a config.json (schema source)."""
    tools_dir = PROJECT_ROOT / "tools"
    if not tools_dir.exists():
        return []
    return sorted(d.name for d in tools_dir.iterdir()
                  if d.is_dir() and (d / "config.json").exists())


def snapshot_env_auth() -> dict:
    """Raw env values for all schema-known variables + per-tool auth sections.

    The mirror a second node bootstraps from. Secrets are raw (see contract)."""
    snapshot: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "node": os.uname().nodename,
        "env": {},
        "auth": {},
    }
    for tool_name in _schema_tools():
        schema = load_env_schema(tool_name)
        for var_name in schema:
            raw = os.environ.get(var_name, "")
            if raw:
                snapshot["env"].setdefault(var_name, raw)
        auth = load_auth_config(tool_name)
        if auth:
            snapshot["auth"][tool_name] = auth
    return snapshot


def save_env_auth_snapshot(snapshot: dict | None = None) -> bool:
    """Mirror the snapshot to the shared backend (db mode). True = stored."""
    from tools.shared import state_docs

    return state_docs.save_doc(
        state_docs.DOC_ENV_AUTH_SNAPSHOT, snapshot or snapshot_env_auth())


def load_env_auth_snapshot() -> dict | None:
    """Latest shared snapshot; None = none stored / backend unavailable."""
    from tools.shared import state_docs

    return state_docs.load_doc(state_docs.DOC_ENV_AUTH_SNAPSHOT)


def restore_missing_env_vars(snapshot: dict, env_path: Path | None = None,
                             apply: bool = True) -> dict:
    """ADDITIVE bootstrap: append snapshot variables missing from this
    node's .env. Existing variables (set in the file OR the environment)
    are never modified — this node keeps its own identity/bootstrap values.

    Returns a report {added: [...], kept: [...], skipped_present_env: [...],
    rejected: [...]}.
    apply=False dry-runs (report only)."""
    path = env_path or find_env_file()
    report: dict[str, list[str]] = {"added": [], "kept": [], "skipped_present_env": [],
                                    "rejected": []}

    for var_name, value in sorted((snapshot.get("env") or {}).items()):
        if os.environ.get(var_name):
            report["skipped_present_env"].append(var_name)
            continue
        if path is not None and path.exists():
            content = path.read_text(encoding="utf-8", errors="replace")
            if any(line.strip().startswith(f"{var_name}=")
                   for line in content.splitlines()):
                report["kept"].append(var_name)
                continue
        if apply:
            # (find_env_file() always returns a Path — the `or Path(".env")`
            # branch was dead; L3 review 2026-10-24.)
            try:
                _update_env_file(var_name, value,
                                 path if path is not None else find_env_file())
            except ValueError as e:
                # one malformed snapshot entry must not abort the variables
                # after it, nor be reported as added
                logger.warning(f"snapshot env {var_name} rejected: {e}")
                report["rejected"].append(var_name)
                continue
        report["added"].append(var_name)

    report["auth_note"] = (
        "Auth sections in the snapshot are per-tool config.json bootstrap "
        "data — apply manually per node (tools/<name>/config.json).")
    return report
