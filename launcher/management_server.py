"""
Management Server

The main management server that provides a unified API for managing all MCP tools.
This server acts as the central hub for the Flexible Extensibility Framework V3.
"""

import asyncio
import hmac
import logging
import os
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import uvicorn

from .service_registry import ServiceRegistry
from .distributed_registry import DistributedExtensionRegistry
from .config_types import DEFAULT_HOST
from .tools_config import (
    get_all_disabled_tools,
    get_disabled_tools,
    set_disabled_tools,
    enable_tool,
    disable_tool,
)
from tools.shared import cluster, users_store
from tools.shared.function_masks import MaskRequest
from .env_manager import (
    get_env_values,
    get_all_env_values,
    set_env_value,
    delete_env_value,
    load_env_schema,
    get_tool_names,
    load_auth_config,
    mask_value,
)

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)


async def _push_runtime_mask(req: MaskRequest, fanout: bool = True) -> dict:
    """E1: push a just-persisted mask to the RUNNING server (same process —
    the per-tool registry holds its FastMCP instance). File-first already
    happened; a failed push still converges at the tool's next restart.

    M4: masks persist to the SHARED state (db mode) — after the local
    apply, fan out to every other registered cluster node so the whole
    cluster converges immediately, not at their next boot."""
    from .tool_extensions.registry import get_registry_for_tool
    from tools.shared.function_masks import apply_mask_at_runtime

    registry = await get_registry_for_tool(req.server_name)
    mcp = getattr(registry, "mcp_instance", None) if registry else None
    result = apply_mask_at_runtime(mcp, req.server_name, req.tool_name, req.masked)

    if fanout:
        _schedule_mask_fanout(req)

    return {"runtime_applied": result["applied"], "runtime_note": result["reason"]}


# Strong references to in-flight background tasks — the event loop holds
# only weak ones, so an unreferenced task can be garbage-collected mid-flight.
_mask_fanout_tasks: set = set()


def _fanout_failure_is_connection_error(exc: BaseException) -> bool:
    """True for connection-level fan-out failures (DNS/connect/timeout/OS
    socket) — the sibling is genuinely DOWN. An HTTP refusal (401/403/404/
    5xx) is NOT: the node answered, so it stays in the fan-out set and
    converges via its next boot adoption instead."""
    import httpx

    return isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, OSError))


def _schedule_mask_fanout(req: MaskRequest) -> None:
    """Fire-and-forget fan-out to sibling cluster nodes (never blocks the
    API response; failures only log — boot-time adoption converges)."""
    if not cluster.is_db_mode():
        return
    node_name = os.environ.get("MCP_NODE_NAME")
    if not node_name:
        return  # single-node / mono deployment

    async def _fanout():
        try:
            import httpx

            siblings = cluster.sibling_nodes(node_name)
            if not siblings:
                return
            key = os.environ.get("MCP_MANAGEMENT_API_KEY")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            body = {"server_name": req.server_name, "tool_name": req.tool_name,
                    "masked": req.masked, "fanout": True}
            applied, failed, refused = [], [], []
            async with httpx.AsyncClient(timeout=5.0) as client:
                for peer, url in siblings.items():
                    try:
                        r = await client.post(
                            f"{url.rstrip('/')}/api/internal/mask-push",
                            json=body, headers=headers)
                        if r.status_code == 200:
                            applied.append(peer)
                        else:
                            refused.append((peer, r.status_code))
                    except Exception as e:
                        if _fanout_failure_is_connection_error(e):
                            failed.append(peer)
                        else:
                            refused.append((peer, type(e).__name__))
            # M4: only connection-level failures mark a peer unreachable
            # (dropped from future fan-outs until its next boot re-registers
            # it). An HTTP refusal means the node is REACHABLE — marking it
            # would silently drop a healthy sibling until reboot.
            for peer, status in refused:
                logging.getLogger(__name__).warning(
                    f"[M4] mask fan-out to {peer} refused ({status}) - node "
                    "is reachable, NOT marked unreachable")
            for peer in failed:
                try:
                    cluster.mark_unreachable(peer)
                except Exception:
                    pass
            if applied or failed or refused:
                logging.getLogger(__name__).info(
                    f"[M4] mask fan-out {req.tool_name}({'masked' if req.masked else 'enabled'}) "
                    f"-> applied: {applied or '[]'} failed: {failed or '[]'}"
                    + (" (marked unreachable)" if failed else "")
                    + (f" refused: {[f'{p} ({s})' for p, s in refused] or '[]'}"
                       if refused else ""))
        except Exception as e:
            logging.getLogger(__name__).warning(
                f"[M4] mask fan-out crashed before reaching any sibling "
                f"(they keep their previous masks until boot adoption): {e}")

    try:
        task = asyncio.get_running_loop().create_task(_fanout())
    except RuntimeError:
        # Only reachable from a sync caller outside the event loop — say so
        # instead of silently dropping the fan-out.
        logging.getLogger(__name__).warning(
            "[M4] mask fan-out skipped: no running event loop")
        return
    _mask_fanout_tasks.add(task)
    task.add_done_callback(_mask_fanout_tasks.discard)


# Request/Response Models
class QueryRequest(BaseModel):
    """Request model for querying data sources."""
    params: dict[str, Any] | None = None


class MutateRequest(BaseModel):
    """Request model for mutating configuration."""
    params: dict[str, Any]


class UserRoleRequest(BaseModel):
    """Role change (user|admin); refuses to demote the last admin."""
    role: str


class MaskPushRequest(BaseModel):
    """M4: sibling mask fan-out."""
    server_name: str
    tool_name: str
    masked: bool
    fanout: bool = False


class UserCreateRequest(BaseModel):
    """E3/M2: create a user (mcp_key returned once)."""
    username: str
    password: str
    role: str = "user"
    servers: list[str] = []
    # None → the store applies DEFAULT_USER_MASKS for role=user ({} would
    # silently skip the protective profile — UI/API-created users must get
    # the same default denial posture as store-created ones)
    masked_functions: dict[str, list[str]] | None = None


class UserPasswordRequest(BaseModel):
    password: str


class UserServersRequest(BaseModel):
    servers: list[str]


class UserMaskedRequest(BaseModel):
    masked_functions: dict[str, list[str]]


class UserEnabledRequest(BaseModel):
    enabled: bool


class UserPresetsRequest(BaseModel):
    presets: list[str]


class UserCollectionsRequest(BaseModel):
    collections: list[str]


class ExecuteRequest(BaseModel):
    """Request model for executing actions."""
    params: dict[str, Any] | None = None


class EnvVarUpdate(BaseModel):
    """Request model for updating environment variables."""
    variables: dict[str, str]


class AuthUpdate(BaseModel):
    """Request model for updating tool auth configuration."""
    # R16 (review 2026-11-11): a non-empty constraint — an empty key locks
    # every client out on next boot (put_tool_config already guarded this).
    api_key: str = Field(..., min_length=1)


def _get_default_management_port() -> int:
    """Get the default management port from ports.json."""
    try:
        from launcher.launcher_config import load_ports_config
        ports_config = load_ports_config()
        return ports_config.get("reserved", {}).get("central_management")
    except Exception as e:
        logger.debug(f"Could not load ports.json: {e}")
        return None


def _load_ui_ports() -> set[int]:
    """reserved management_ui / pod_management_ui ports from ports.json.

    R19 (review 2026-11-11): the CORS allow-lists used the central-management
    port (8200) — a port no browser UI calls; the real browser origins are
    these UI ports. Fallback matches the hardcoded defaults (8400/8401).
    """
    try:
        from launcher.launcher_config import load_ports_config
        reserved = load_ports_config().get("reserved", {})
        return {
            int(reserved[k]) for k in ("management_ui", "pod_management_ui")
            if reserved.get(k)
        }
    except Exception as e:
        logger.debug(f"Could not load UI ports from ports.json: {e}")
        return {8400, 8401}


class ManagementServer:
    """
    Main management server for the Flexible Extensibility Framework V3.
    
    Provides a unified REST API and WebSocket interface for:
    - Tool discovery and listing
    - Extension management across all tools
    - Querying data sources
    - Mutating configurations
    - Executing actions
    - Real-time event streaming
    """
    
    def __init__(
        self,
        service_registry: ServiceRegistry,
        port: int = None,
        host: str = DEFAULT_HOST,
        api_key: str | None = None,
        port_manager: Any | None = None
    ):
        """
        Initialize the management server.
        
        Args:
            service_registry: Service registry for tool discovery
            port: Port to listen on (default: from ports.json reserved.central_management)
            host: Host to bind to
            api_key: Optional API key for authentication
            port_manager: Optional PortManager for port reservation
        """
        self.service_registry = service_registry
        self.registry = DistributedExtensionRegistry(service_registry)
        
        # Get port from ports.json if not specified
        if port is None:
            port = _get_default_management_port()
            if port is None:
                raise ValueError(
                    "Management port not specified and ports.json not found. "
                    "Please create config/ports.json with reserved.central_management port."
                )
        
        # Try to reserve port with PortManager, fall back to specified port
        if port_manager:
            reserved = port_manager.reserve_system_port("central_management", port)
            if not reserved:
                # Port already in use or couldn't reserve, try to get an available one
                actual_port = port_manager.allocate_port("central_management", port_type="system")
                if actual_port != port:
                    logger.warning(
                        f"Requested port {port} unavailable, using {actual_port} instead. "
                        f"Update ports.json reserved.central_management to match."
                    )
                port = actual_port
        
        self.port = port
        self.host = host
        self.api_key = api_key
        if api_key is None:
            logger.warning(
                "MCP_MANAGEMENT_API_KEY is NOT set — the central management "
                "API on %s:%s runs OPEN (no auth): user/role/env mutation is "
                "open to ANY caller. Set MCP_MANAGEMENT_API_KEY to require "
                "auth.", host, port)
        
        self.app = FastAPI(
            title="Supreme MCP Tools Management API",
            description="Central management API for all MCP tools",
            version="1.0.0"
        )

        # Audit P2-2: fail closed for MUTATIONS when no key is configured.
        # Reads stay open (matching the historical keyless behavior and the
        # loud init warning); with a key configured — the documented and
        # deployed state — every route behaves exactly as before.
        if self.api_key is None:
            _MUTATIONS = {"POST", "PUT", "DELETE", "PATCH"}

            @self.app.middleware("http")
            async def _refuse_mutations_without_key(request: Request, call_next):
                if request.method in _MUTATIONS:
                    from fastapi.responses import JSONResponse
                    return JSONResponse(status_code=403, content={
                        "error": "MCP_MANAGEMENT_API_KEY is not configured — "
                                 "mutation routes are disabled. Set the key to "
                                 "enable them."})
                return await call_next(request)

        # Add CORS middleware
        _mgmt_port = _get_default_management_port() or 8400
        # R19 (review 2026-11-11): the origin list pointed only at the
        # central-management port, which no browser client calls — add the
        # actual UI origins (ports.json reserved management_ui /
        # pod_management_ui; 8400/8401 fallback).
        _allowed_origins = []
        for _p in sorted({_mgmt_port} | _load_ui_ports()):
            _allowed_origins += [
                f"http://localhost:{_p}",
                f"http://127.0.0.1:{_p}",
            ]
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=_allowed_origins,
            allow_credentials=False,  # Not using cookies; header-based auth only
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task | None = None
        
        self._register_routes()
    
    def _verify_api_key(
        self,
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(security)
    ) -> str:
        """Central auth (E3 multi-admin): the env break-glass key
        (attributed "system") OR an enabled admin's user key (attributed to
        that admin, revocable via rotate/disable). Non-admin user keys are
        rejected. Returns the acting identity; every authenticated call is
        audit-logged."""
        if self.api_key is None:
            return "open"
        
        if credentials is None:
            raise HTTPException(status_code=401, detail="Missing API key")

        token = credentials.credentials
        if hmac.compare_digest(token, self.api_key):
            self._audit_access(request, "system")
            return "system"

        from tools.shared import users_store
        for key, entry in users_store.central_tokens().items():
            if hmac.compare_digest(token, key):
                self._audit_access(request, entry["client_id"])
                return entry["client_id"]

        raise HTTPException(status_code=401, detail="Invalid API key")

    # polled reads (the UI's status poller / Logs auto-refresh) audit at DEBUG:
    # at INFO they would out-shout everything else in the launcher log — the
    # Logs tab's own 5s polling was ~720 lines/hour of its own access lines.
    # Everything else (users, masks, config, env, every mutation) stays INFO.
    _POLLED_READS = {("GET", "/api/logs"), ("GET", "/api/tools")}

    @classmethod
    def _audit_level(cls, request: Request) -> int:
        return (logging.DEBUG
                if (request.method, request.url.path) in cls._POLLED_READS
                else logging.INFO)

    @classmethod
    def _audit_access(cls, request: Request, who: str) -> None:
        logger.log(cls._audit_level(request),
                   f"central.access user={who} {request.method} {request.url.path}")

    @staticmethod
    def _launcher_log_path() -> Path | None:
        """Active launcher log: the root logger's FileHandler target when one
        is configured (works wherever the launcher runs — repo cwd or /app in
        the node image), else logs/launcher.log if it exists, else None."""
        for h in logging.getLogger().handlers:
            if isinstance(h, logging.FileHandler):
                return Path(h.baseFilename)
        p = Path("logs/launcher.log")
        return p if p.exists() else None

    def _register_routes(self) -> None:
        """Register all API routes."""
        
        @self.app.get("/health")
        async def health_check():
            """Health check endpoint (unauthenticated — probers only).

            F35 (review 2026-12-03): status + count only. The full tool
            enumeration (names, MCP ports, mgmt URLs) was info disclosure on an
            open route; the detailed list lives behind auth at GET /api/tools."""
            tools = await self.service_registry.list_tools()
            return {
                "status": "healthy",
                "tools_count": len(tools),
            }

        @self.app.get("/api/logs")
        async def get_logs(
            tail: int = 200,
            grep: str | None = None,
            _: bool = Depends(self._verify_api_key),
        ):
            """Tail the launcher log (admin key). Reads the active root-logger
            FileHandler's file, so this works wherever the launcher runs —
            host repo or /app inside the node image. grep filters case-
            insensitively BEFORE the tail (filter-then-tail, one pass)."""
            tail = max(1, min(tail, 20000))
            path = self._launcher_log_path()
            if path is None:
                return {"file": None, "lines": [], "total_lines": 0,
                        "tail": tail, "grep": grep}
            shown: deque[str] = deque(maxlen=tail)
            total = 0
            needle = grep.lower() if grep else None
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for raw in f:
                    total += 1
                    if needle is not None and needle not in raw.lower():
                        continue
                    shown.append(raw.rstrip("\n"))
            return {"file": str(path), "lines": list(shown),
                    "total_lines": total, "tail": tail, "grep": grep}
        
        @self.app.get("/api/tools")
        async def list_tools(_: bool = Depends(self._verify_api_key)):
            """List all available tools with their status."""
            services = await self.service_registry.get_all_services()
            
            tools = []
            for name, service in services.items():
                tools.append({
                    "name": name,
                    "status": service.status,
                    "management_url": service.management_url,
                    "mcp_port": service.mcp_port,
                    "capabilities": service.capabilities,
                    "last_check": service.last_check
                })
            
            return {"tools": tools}
        
        @self.app.get("/api/tools/{tool_name}")
        async def get_tool(
            tool_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Get details of a specific tool."""
            service = await self.service_registry.get_endpoint(tool_name)
            if service is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Tool '{tool_name}' not found"
                )
            
            return {
                "name": service.name,
                "status": service.status,
                "management_url": service.management_url,
                "mcp_port": service.mcp_port,
                "capabilities": service.capabilities,
                "last_check": service.last_check,
                "registered_at": service.registered_at
            }
        
        @self.app.get("/api/tools/{tool_name}/extensions")
        async def list_tool_extensions(
            tool_name: str,
            ext_type: str | None = None,
            _: bool = Depends(self._verify_api_key)
        ):
            """List extensions for a specific tool."""
            try:
                extensions = await self.registry.list_extensions(tool_name, ext_type)
                return {"extensions": extensions.get(tool_name, [])}
            except ValueError as e:
                raise HTTPException(status_code=404, detail=str(e))
        
        @self.app.get("/api/extensions")
        async def list_all_extensions(
            ext_type: str | None = None,
            _: bool = Depends(self._verify_api_key)
        ):
            """List all extensions across all tools."""
            extensions = await self.registry.list_extensions(ext_type=ext_type)
            return {"extensions": extensions}
        
        @self.app.post("/api/tools/{tool_name}/extensions/{extension_name}/query")
        async def query_extension(
            tool_name: str,
            extension_name: str,
            request: QueryRequest,
            _: bool = Depends(self._verify_api_key)
        ):
            """Query a data source extension."""
            try:
                result = await self.registry.query(
                    tool_name,
                    extension_name,
                    request.params
                )
                return {"data": result}
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                logger.error(f"Error querying extension: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @self.app.post("/api/tools/{tool_name}/extensions/{extension_name}/mutate")
        async def mutate_extension(
            tool_name: str,
            extension_name: str,
            request: MutateRequest,
            _: bool = Depends(self._verify_api_key)
        ):
            """Mutate configuration via extension."""
            try:
                result = await self.registry.mutate(
                    tool_name,
                    extension_name,
                    request.params
                )
                return {"result": result}
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                logger.error(f"Error mutating extension: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @self.app.post("/api/tools/{tool_name}/extensions/{extension_name}/execute")
        async def execute_extension(
            tool_name: str,
            extension_name: str,
            request: ExecuteRequest,
            _: bool = Depends(self._verify_api_key)
        ):
            """Execute an action extension."""
            try:
                result = await self.registry.execute(
                    tool_name,
                    extension_name,
                    request.params
                )
                return {"result": result}
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                logger.error(f"Error executing extension: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @self.app.websocket("/api/tools/{tool_name}/extensions/{extension_name}/events")
        async def websocket_events(
            websocket: WebSocket,
            tool_name: str,
            extension_name: str
        ):
            """WebSocket endpoint for real-time event streaming."""
            if self.api_key is not None:
                # Header-only auth (audit P2-6): a query-string token used to
                # be accepted as a fallback, and uvicorn's access log then
                # wrote `?token=<key>` to disk where /api/logs serves it.
                auth = websocket.headers.get("authorization", "")
                if auth.lower().startswith("bearer "):
                    auth = auth[7:]
                elif auth.startswith("X-API-Key: "):
                    auth = auth[10:]
                else:
                    auth = ""
                if not auth or not hmac.compare_digest(auth, self.api_key):
                    await websocket.close(code=4001, reason="Unauthorized")
                    return
            
            await websocket.accept()
            
            # Verify tool exists
            service = await self.service_registry.get_endpoint(tool_name)
            if service is None:
                await websocket.close(code=4004, reason=f"Tool '{tool_name}' not found")
                return
            
            # Subscribe to events
            queue = await self.event_aggregator.subscribe(tool_name)
            
            try:
                while True:
                    # Wait for events and send to client
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=30.0)
                        # Filter by extension if specified
                        if event.get("data", {}).get("extension") == extension_name:
                            await websocket.send_json(event)
                    except asyncio.TimeoutError:
                        # Send ping to keep connection alive
                        await websocket.send_json({"type": "ping"})
            except WebSocketDisconnect:
                logger.info(f"WebSocket disconnected for {tool_name}/{extension_name}")
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
            finally:
                await self.event_aggregator.unsubscribe(tool_name, queue)
        
        @self.app.get("/api/config/{tool_name}")
        async def get_tool_config(
            tool_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Get persisted configuration for a tool."""
            config = self.registry.config_persistence.load(tool_name)
            return {"config": config}

        # === Disabled Tools Configuration ===

        @self.app.get("/api/disabled-tools")
        async def get_all_disabled_tools_endpoint(
            _: bool = Depends(self._verify_api_key)
        ):
            """Get all disabled tools configuration."""
            return {"disabled_tools": get_all_disabled_tools()}

        @self.app.get("/api/disabled-tools/{server_name}")
        async def get_disabled_tools_endpoint(
            server_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Get disabled tools for a specific server."""
            return {"server": server_name, "disabled": get_disabled_tools(server_name)}

        @self.app.put("/api/disabled-tools/{server_name}")
        async def set_disabled_tools_endpoint(
            server_name: str,
            disabled_list: list[str],
            _: bool = Depends(self._verify_api_key)
        ):
            """Set disabled tools for a server (persist, then push the DIFF to
            the running server — E1 runtime masks)."""
            before = set(get_disabled_tools(server_name))
            set_disabled_tools(server_name, disabled_list)
            after = set(disabled_list)
            runtime_results = {}
            for tool_name in sorted(after - before):
                runtime_results[tool_name] = await _push_runtime_mask(
                    MaskRequest(server_name, tool_name, True))
            for tool_name in sorted(before - after):
                runtime_results[tool_name] = await _push_runtime_mask(
                    MaskRequest(server_name, tool_name, False))
            return {
                "server": server_name,
                "disabled": disabled_list,
                "runtime": runtime_results,
            }

        @self.app.post("/api/internal/mask-push")
        async def internal_mask_push(
            request: MaskPushRequest,
            _: bool = Depends(self._verify_api_key)
        ):
            """M4: receive a fan-out mask push from a sibling node. Applies
            LOCALLY only (fanout=False) — no re-propagation, no loop."""
            result = await _push_runtime_mask(
                MaskRequest(request.server_name, request.tool_name,
                            request.masked),
                fanout=False)
            return {"node": os.environ.get("MCP_NODE_NAME", "unknown"),
                    **result}

        @self.app.post("/api/disabled-tools/{server_name}/{tool_name}/disable")
        async def disable_tool_endpoint(
            server_name: str,
            tool_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Disable a specific tool for a server (persist + push to the
            running server — E1 runtime masks)."""
            disable_tool(tool_name, server_name)
            runtime = await _push_runtime_mask(MaskRequest(server_name, tool_name, True))
            return {"server": server_name, "tool": tool_name, "disabled": True, **runtime}

        # === E3/M2: user management (admin; guard hardens in M3) ===

        @self.app.get("/api/users")
        async def list_users_endpoint(_: bool = Depends(self._verify_api_key)):
            """List users — never returns mcp_key or password_hash."""
            return {"users": users_store.list_users()}

        @self.app.post("/api/users")
        async def create_user_endpoint(request: UserCreateRequest,
                                       _: bool = Depends(self._verify_api_key)):
            """Create a user; the mcp_key is returned ONCE."""
            try:
                created = users_store.create_user(
                    request.username, request.password, role=request.role,
                    servers=request.servers, masked_functions=request.masked_functions,
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"user": users_store._public_view(
                users_store.get_user_record(created["username"])), "mcp_key": created["mcp_key"]}

        @self.app.delete("/api/users/{username}")
        async def delete_user_endpoint(username: str,
                                       _: bool = Depends(self._verify_api_key)):
            try:
                users_store.delete_user(username)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"deleted": True}

        @self.app.post("/api/users/{username}/rotate-key")
        async def rotate_user_key_endpoint(username: str,
                                           _: bool = Depends(self._verify_api_key)):
            try:
                return users_store.rotate_key(username)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

        @self.app.put("/api/users/{username}/password")
        async def set_user_password_endpoint(username: str,
                                             request: UserPasswordRequest,
                                             _: bool = Depends(self._verify_api_key)):
            try:
                users_store.set_password(username, request.password)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True}

        @self.app.put("/api/users/{username}/role")
        async def set_user_role_endpoint(username: str,
                                         request: UserRoleRequest,
                                         _: bool = Depends(self._verify_api_key)):
            try:
                users_store.set_role(username, request.role)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True}

        @self.app.put("/api/users/{username}/servers")
        async def set_user_servers_endpoint(username: str,
                                            request: UserServersRequest,
                                            _: bool = Depends(self._verify_api_key)):
            try:
                users_store.set_servers(username, request.servers)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True}

        @self.app.put("/api/users/{username}/masked-functions")
        async def set_user_masked_endpoint(username: str,
                                           request: UserMaskedRequest,
                                           _: bool = Depends(self._verify_api_key)):
            try:
                users_store.set_masked_functions(username, request.masked_functions)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True}

        @self.app.post("/api/users/{username}/enabled")
        async def set_user_enabled_endpoint(username: str,
                                            request: UserEnabledRequest,
                                            _: bool = Depends(self._verify_api_key)):
            try:
                users_store.set_enabled(username, request.enabled)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True}

        @self.app.put("/api/users/{username}/db-presets")
        async def set_user_db_presets_endpoint(username: str,
                                               request: UserPresetsRequest,
                                               _: bool = Depends(self._verify_api_key)):
            """E3.5: set the databasemcp presets granted to a user."""
            # F37 (review 2026-12-03): unknown user raises ValueError — map to
            # 400 like the sibling user routes, not an unhandled 500.
            try:
                users_store.set_db_presets(username, request.presets)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True, "username": username, "db_presets": request.presets}

        @self.app.put("/api/users/{username}/rag-collections")
        async def set_user_rag_collections_endpoint(username: str,
                                                    request: UserCollectionsRequest,
                                                    _: bool = Depends(self._verify_api_key)):
            """E3.5: set the ragmcp collections granted to a user."""
            # F37: unknown user raises ValueError — map to 400, not 500.
            try:
                users_store.set_rag_collections(username, request.collections)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"ok": True, "username": username, "rag_collections": request.collections}

        @self.app.post("/api/disabled-tools/{server_name}/{tool_name}/enable")
        async def enable_tool_endpoint(
            server_name: str,
            tool_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Enable a specific tool for a server (persist + push to the
            running server — E1 runtime masks)."""
            enable_tool(tool_name, server_name)
            runtime = await _push_runtime_mask(MaskRequest(server_name, tool_name, False))
            return {"server": server_name, "tool": tool_name, "disabled": False, **runtime}

        # === Environment Variable Management ===

        @self.app.get("/api/tools/{tool_name}/env")
        async def get_tool_env(
            tool_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Get environment variables for a specific tool."""
            schema = load_env_schema(tool_name)
            if not schema:
                # Check if tool exists at all
                if tool_name not in get_tool_names():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Tool '{tool_name}' not found"
                    )
                return {"tool_name": tool_name, "variables": {}}

            values = get_env_values(tool_name)
            return {"tool_name": tool_name, "variables": values}

        @self.app.put("/api/tools/{tool_name}/env")
        async def update_tool_env(
            tool_name: str,
            request: EnvVarUpdate,
            _: bool = Depends(self._verify_api_key)
        ):
            """Update environment variables for a specific tool."""
            schema = load_env_schema(tool_name)
            if not schema:
                if tool_name not in get_tool_names():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Tool '{tool_name}' not found"
                    )
                raise HTTPException(
                    status_code=400,
                    detail=f"Tool '{tool_name}' has no environment variables configured"
                )

            # Validate that all requested variables are declared in the schema
            unknown_vars = set(request.variables.keys()) - set(schema.keys())
            if unknown_vars:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown environment variables: {', '.join(unknown_vars)}"
                )

            # Set each variable (validate + update). set_env_value returns
            # False only in db mode when the shared state doc did not take
            # the change (non-db mode is always fully propagated).
            shared_state_updated = True
            for var_name, value in request.variables.items():
                try:
                    if set_env_value(var_name, value, persist=True) is False:
                        shared_state_updated = False
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=str(e))

            # Return updated masked values
            updated = get_env_values(tool_name)
            return {
                "tool_name": tool_name,
                "variables": updated,
                "updated_count": len(request.variables),
                # M4: False = the change is local-only (shared state backend
                # down / write races lost) — other nodes won't adopt it.
                "shared_state_updated": shared_state_updated,
            }

        @self.app.delete("/api/tools/{tool_name}/env/{var_name}")
        async def delete_tool_env(
            tool_name: str,
            var_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Remove an environment variable for a specific tool."""
            schema = load_env_schema(tool_name)
            if var_name not in schema:
                raise HTTPException(
                    status_code=404,
                    detail=f"Variable '{var_name}' not found in tool '{tool_name}'"
                )

            shared_state_updated = delete_env_value(var_name, persist=True)
            return {
                "tool_name": tool_name,
                "variable": var_name,
                "deleted": True,
                # M4: False = tombstone is local-only (shared state backend
                # down) — other nodes won't remove the variable.
                "shared_state_updated": shared_state_updated,
            }

        @self.app.get("/api/env")
        async def get_all_env(
            _: bool = Depends(self._verify_api_key)
        ):
            """Get environment variables for all tools."""
            return {"tools": get_all_env_values()}

        # === Per-Tool Auth Management ===

        @self.app.put("/api/tools/{tool_name}/config")
        async def put_tool_config(
            tool_name: str,
            request: Request,
            _: bool = Depends(self._verify_api_key)
        ):
            """Full config write for a tool — the ONLY sanctioned writer of
            tools/<name>/config.json (pod-UI central persistence, audit (d)
            design P1). Validates, writes atomically, refuses read-only
            mounts with a actionable 409, mirrors a redacted copy to the
            shared state in db mode, and logs which top-level keys changed
            (never values)."""
            import json as json_mod
            from pathlib import Path

            if ".." in tool_name or "/" in tool_name or "\\" in tool_name:
                raise HTTPException(status_code=400, detail="Invalid tool name")
            config_path = Path(__file__).parent.parent / "tools" / tool_name / "config.json"
            if not config_path.resolve().parent.parent.name == "tools":
                raise HTTPException(status_code=400, detail="Invalid tool name")
            if not config_path.exists():
                raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")

            try:
                new_config = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Body must be a JSON object")
            if not isinstance(new_config, dict):
                raise HTTPException(status_code=400, detail="Body must be a JSON object")
            # lock-out guard: a config without a usable system key would lock
            # every client out of the tool on next boot
            auth_block = new_config.get("auth")
            if not isinstance(auth_block, dict) or not isinstance(auth_block.get("api_key"), str) \
                    or not auth_block["api_key"]:
                raise HTTPException(
                    status_code=400,
                    detail="config.auth.api_key must be a non-empty string")

            try:
                with config_path.open() as f:
                    old_config = json_mod.load(f)
            except Exception:
                old_config = {}

            from tools.shared.atomic_io import atomic_write_json
            try:
                atomic_write_json(config_path, new_config)
            except OSError as e:
                raise HTTPException(
                    status_code=409,
                    detail=(f"config path is not writable ({e.strerror}) — edit the "
                            "bundle and re-run startcluster, or remount the "
                            "config read-write"))

            # M4: mirror a redacted copy to the shared state (db mode) so a
            # second node adopts the shape at boot; the raw file is the truth.
            shared_state_updated = False
            if cluster.is_db_mode():
                try:
                    import copy

                    from tools.shared import state_docs
                    redacted = copy.deepcopy(new_config)
                    if isinstance(redacted.get("auth"), dict) and redacted["auth"].get("api_key"):
                        redacted["auth"]["api_key"] = "***"
                    shared_state_updated = state_docs.save_doc(
                        f"tools_config_{tool_name}", redacted)
                except Exception as e:
                    logger.warning(f"tools_config_{tool_name} state mirror failed: {e}")

            changed = sorted(
                {k for k in set(old_config) | set(new_config)
                 if old_config.get(k) != new_config.get(k)})
            logger.info(
                f"[central.access] PUT /api/tools/{tool_name}/config — "
                f"keys changed: {changed or 'none'}")

            return {
                "success": True,
                "tool": tool_name,
                "changed_keys": changed,
                "shared_state_updated": shared_state_updated,
            }

        @self.app.get("/api/tools/{tool_name}/auth")
        async def get_tool_auth(
            tool_name: str,
            _: bool = Depends(self._verify_api_key)
        ):
            """Get auth config for a tool (masked key)."""
            auth_config = load_auth_config(tool_name)
            api_key = auth_config.get("api_key", "")
            return {
                "api_key": {
                    "is_set": bool(api_key),
                    "value_masked": mask_value(api_key) if api_key else None
                }
            }

        @self.app.put("/api/tools/{tool_name}/auth")
        async def update_tool_auth(
            tool_name: str,
            request: AuthUpdate,
            _: bool = Depends(self._verify_api_key)
        ):
            """Update auth config for a tool."""
            import json
            from pathlib import Path

            config_path = Path(__file__).parent.parent / "tools" / tool_name / "config.json"
            if ".." in tool_name or "/" in tool_name or "\\" in tool_name:
                raise HTTPException(status_code=400, detail="Invalid tool name")
            if not config_path.resolve().parent.parent.name == "tools":
                raise HTTPException(status_code=400, detail="Invalid tool name")
            if not config_path.exists():
                raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")

            try:
                with config_path.open() as f:
                    config = json.load(f)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid config.json")

            config.setdefault("auth", {})["api_key"] = request.api_key

            from tools.shared.atomic_io import atomic_write_json

            # F38 (review 2026-12-03): a read-only bundle mount makes the write
            # raise OSError — map to 409 like put_tool_config, not an unhandled
            # 500.
            try:
                atomic_write_json(config_path, config)
            except OSError as e:
                raise HTTPException(
                    status_code=409,
                    detail=(f"config path is not writable ({e.strerror}) — edit the "
                            "bundle and re-run startcluster, or remount the "
                            "config read-write"))

            # M4: mirror to the shared state — every node adopts at boot
            shared_state_updated = True  # non-db mode: nothing shared pending
            if cluster.is_db_mode():
                try:
                    shared_state_updated = cluster.mirror_auth(
                        tool_name, request.api_key)
                except Exception as e:
                    logger.warning(
                        f"[M4] auth mirror failed for {tool_name}: {e}")
                    shared_state_updated = False

            return {"success": True,
                    "shared_state_updated": shared_state_updated}

    @property
    def event_aggregator(self):
        """Get the event aggregator from the distributed registry."""
        return self.registry.event_aggregator
    
    async def start(self) -> None:
        """Start the management server."""
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info",
            access_log=os.environ.get("MCP_HEALTH_CHECK_LOGS", "enable") != "disable",
            # C7 (review 2026-10-24 L1): central mgmt gets the same drain
            # deadline the tool servers have.
            timeout_graceful_shutdown=5,
        )
        self._server = uvicorn.Server(config)
        
        logger.info(f"Starting management server on port {self.port}")
        
        self._task = asyncio.create_task(self._server.serve())
        
        # Wait for server to start
        await asyncio.sleep(0.5)
        
        # R7 (review 2026-11-11): the fixed sleep never verified the bind — a
        # port grabbed between the availability probe and the bind let the
        # serve task die silently while startup declared success. Fail loudly.
        if self._task.done():
            exc = self._task.exception()
            if exc is not None:
                raise RuntimeError(
                    f"central management serve task failed during startup: {exc}"
                ) from exc
            raise RuntimeError("central management serve task exited during startup")

        logger.info(f"Management server started on port {self.port}")
    
    async def stop(self) -> None:
        """Stop the management server (bounded — C7 / review 2026-10-24 L1)."""
        if self._server:
            self._server.should_exit = True
            if self._task:
                try:
                    await asyncio.wait_for(self._task, timeout=5.0)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Management server ignored stop for 5s — abandoned "
                        "(port frees on process exit)")
            await self.registry.close()
            logger.info("Management server stopped")
    
    def get_app(self) -> FastAPI:
        """Get the FastAPI application."""
        return self.app
