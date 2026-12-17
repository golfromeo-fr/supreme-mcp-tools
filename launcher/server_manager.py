"""
Server lifecycle manager for the MCP launcher system.

This module provides functionality to manage the lifecycle of multiple
Uvicorn servers running MCP tools concurrently.

Supports the Flexible Extensibility Framework V3 with management servers.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import uvicorn

from .errors import ServerStartupError, ServerRuntimeError
from .tool_discovery import ToolMetadata
from .config_types import DEFAULT_HOST
from .service_registry import ServiceRegistry
from .tool_extensions import ExtensionRegistry, ExtensionHTTPServer
from .env_manager import load_auth_config


logger = logging.getLogger(__name__)

# C7 (restart race): uvicorn's default graceful shutdown waits forever for open
# connections (e.g. live SSE streams). One hung connection then holds every tool
# port past the next launcher's 20s port-retry window → half the tools fail to
# come back. Every shutdown await below is bounded by these deadlines.
GRACEFUL_SHUTDOWN_TIMEOUT = 5  # per-server connection drain (uvicorn) / shutdown await
TASK_CANCEL_TIMEOUT = 3  # wait for cancelled server tasks before forcing shutdown


def _wire_mcp_instance(registry: ExtensionRegistry, tool_module: Any) -> None:
    """E1 (runtime masks): give the per-tool mgmt registry a handle on the
    tool's FastMCP instance so /admin/function-masks can toggle masks on the
    LIVE server without a restart. Tolerant: modules without `mcp` stay None."""
    registry.mcp_instance = getattr(tool_module, "mcp", None)


@dataclass
class ServerInstance:
    """Instance of a running MCP tool server."""
    tool_name: str
    port: int
    app: Any
    server_config: uvicorn.Config
    server: uvicorn.Server
    status: str = "stopped"  # stopped, starting, running, error
    start_time: datetime | None = None
    error: Exception | None = None
    # FEF V3 fields
    mgmt_port: int | None = None
    mgmt_server: ExtensionHTTPServer | None = None
    extension_registry: ExtensionRegistry | None = None
    
    def __repr__(self) -> str:
        return f"ServerInstance(tool={self.tool_name}, port={self.port}, status={self.status})"


class ServerManager:
    """Manage lifecycle of multiple Uvicorn servers with FEF V3 support."""
    
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        log_level: str = "info",
        service_registry: ServiceRegistry | None = None,
        enable_management: bool = True
    ):
        """
        Initialize the server manager.
        
        Args:
            host: Host address for servers
            log_level: Log level for servers
            service_registry: Optional service registry for FEF V3
            enable_management: Whether to enable management servers for tools
        """
        self.host = host
        self.log_level = log_level
        self.service_registry = service_registry
        self.enable_management = enable_management
        
        self.servers: dict[str, ServerInstance] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.running = False
    
    async def start_server(
        self,
        tool_metadata: ToolMetadata,
        port: int,
        mgmt_port: int | None = None
    ) -> ServerInstance:
        """
        Start a single MCP tool server with optional management server.
        
        Args:
            tool_metadata: Tool metadata object
            port: Port number to use for MCP server
            mgmt_port: Optional port for management server (FEF V3)
            
        Returns:
            ServerInstance for the started server
            
        Raises:
            ServerStartupError: If server fails to start
        """
        tool_name = tool_metadata.name
        app = tool_metadata.exports["app"]

        logger.info(f"Starting server for {tool_name} on port {port}")

        try:
            auth_config = load_auth_config(tool_name)
            # Audit P2-1: resolve with the env-first precedence the MCP port's
            # verifier used, so the 81xx management server accepts the SAME
            # key. Config-only setups are unchanged; with an env key set, both
            # ports now agree instead of 81xx staying config-only.
            from .env_manager import resolve_tool_api_key
            api_key = resolve_tool_api_key(tool_name, auth_config.get("api_key"))

            # Auth is handled by FastMCP 3's built-in DualHeaderVerifier
            # (configured in tools/shared/server_factory.py at server creation).
            # No launcher-level auth middleware needed — C-1 fix.

            # Create Uvicorn config
            config = uvicorn.Config(
                app=app,
                host=self.host,
                port=port,
                log_level=self.log_level,
                access_log=os.environ.get("MCP_HEALTH_CHECK_LOGS", "enable") != "disable",
                timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT,
            )

            # Create Uvicorn server
            server = uvicorn.Server(config)

            # Create extension registry for FEF V3
            extension_registry = None
            mgmt_server = None

            if self.enable_management and mgmt_port:
                os.environ[f"MCP_MGMT_PORT_{tool_name}"] = str(mgmt_port)
                # Note: global MCP_MGMT_PORT intentionally NOT set — concurrent tool
                # startup races if multiple tools overwrite it. Tool-specific var above
                # is the correct mechanism. Keep only the per-tool var.
                logger.info(f"Set MCP_MGMT_PORT_{tool_name}={mgmt_port} for {tool_name}")

                # Create registry with tool_name for global tracking
                # This allows the tool to find this registry when it starts
                extension_registry = ExtensionRegistry(tool_name=tool_name)

                mgmt_server = ExtensionHTTPServer(
                    tool_name=tool_name,
                    registry=extension_registry,
                    port=mgmt_port,
                    host=self.host,
                    api_key=api_key
                )
                
                # Call tool's setup_extensions() if available to register extensions
                # This must be done AFTER module load but BEFORE server starts
                tool_module = tool_metadata.exports.get("_module")
                if tool_module and hasattr(tool_module, "setup_extensions"):
                    try:
                        logger.info(f"Calling {tool_name}.setup_extensions() with launcher's registry")
                        tool_module.setup_extensions(registry=extension_registry)
                    except Exception as e:
                        logger.warning(f"Failed to call {tool_name}.setup_extensions(): {e}")
                _wire_mcp_instance(extension_registry, tool_module)
            
            # Create server instance
            instance = ServerInstance(
                tool_name=tool_name,
                port=port,
                app=app,
                server_config=config,
                server=server,
                status="starting",
                start_time=datetime.now(),
                mgmt_port=mgmt_port,
                mgmt_server=mgmt_server,
                extension_registry=extension_registry
            )
            
            # Start the MCP server in a task
            task = asyncio.create_task(self._run_server(instance))
            
            # Start management server if enabled
            if mgmt_server:
                # R5 (review 2026-11-11): the MCP task is LIVE from the
                # moment it is created. If the mgmt start or the registry
                # registration fails — or the 30s startup timeout CANCELS
                # this coroutine at that await (CancelledError passes through
                # `except Exception` below) — the task must be cancelled
                # HERE. The old cleanup only knew tasks already registered
                # in self.tasks, so a failed start left an untracked uvicorn
                # serving the MCP port while the tool was reported FAILED
                # and its port reservation was released for re-allocation.
                try:
                    await mgmt_server.start()

                    # Register with service registry
                    # NOTE: 127.0.0.1 below, not localhost (repo convention —
                    # avoids IPv6 ::1 resolution pitfalls) and not the bind
                    # host (a 0.0.0.0 bind address is not connectable).
                    if self.service_registry:
                        await self.service_registry.register(
                            name=tool_name,
                            management_url=f"http://127.0.0.1:{mgmt_port}",
                            mcp_port=port
                        )
                except BaseException:
                    task.cancel()
                    # U01 (review 2026-12-03): stop the already-serving mgmt
                    # server too. Cancelling only the MCP task left the 81xx
                    # socket bound for the process lifetime on a failed start.
                    try:
                        await mgmt_server.stop()
                    except Exception:
                        pass
                    raise
            
            # Assign to dicts only after successful startup to avoid
            # zombie state if mgmt_server.start() raises.
            self.servers[tool_name] = instance
            self.tasks[tool_name] = task

            # F26 (review 2026-12-03): detect an MCP bind failure that raced past
            # the port probe. _run_server raises into the task; without this check
            # start_server reported success while the tool port was actually dead
            # (the exception was never retrieved). Give the task a moment to bind,
            # then surface a startup failure if it already died.
            await asyncio.sleep(0.05)
            if task.done() and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    raise ServerStartupError(
                        f"MCP server for {tool_name} failed to start on port {port}",
                        tool_name=tool_name,
                        port=port,
                    ) from exc

            logger.info(f"Server for {tool_name} starting on port {port}")
            return instance
        
        except Exception as e:
            # Clean up partial state from failed startup
            if tool_name in self.tasks:
                task = self.tasks.pop(tool_name)
                if not task.done():
                    task.cancel()
            if tool_name in self.servers:
                del self.servers[tool_name]
            raise ServerStartupError(
                f"Failed to start server for {tool_name}",
                tool_name=tool_name,
                port=port
            ) from e

    # (start_all_servers was deleted 2026-10-25, review 2026-10-24 L3 —
    # a pass-body stub since inception; the launcher's concurrent start path
    # is launchmcp.py:start_servers / __main__.py:Launcher.start.)

    async def _run_server(self, instance: ServerInstance) -> None:
        """
        Run a single Uvicorn server.
        
        Args:
            instance: Server instance to run
        """
        tool_name = instance.tool_name
        
        try:
            logger.info(f"Running server for {tool_name} on port {instance.port}")
            instance.status = "running"
            await instance.server.serve()
            instance.status = "stopped"
            logger.info(f"Server for {tool_name} stopped on port {instance.port}")
        
        except asyncio.CancelledError:
            logger.info(f"Server for {tool_name} was cancelled")
            instance.status = "stopped"
        
        except Exception as e:
            instance.status = "error"
            instance.error = e
            logger.error(f"Server for {tool_name} encountered error: {e}")
            raise ServerRuntimeError(
                f"Server runtime error for {tool_name}",
                tool_name=tool_name,
                port=instance.port
            ) from e
    
    async def stop_server(self, tool_name: str) -> bool:
        """
        Stop a specific server and its management server.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            True if server was stopped, False if not found
        """
        if tool_name not in self.servers:
            logger.warning(f"No server found for {tool_name}")
            return False
        
        instance = self.servers[tool_name]
        
        logger.info(f"Stopping server for {tool_name}")
        
        try:
            # Stop management server first (FEF V3) — bounded (C7 / review
            # 2026-10-24 L1): a pinned-open 81xx websocket must not hang a
            # single-tool stop.
            if instance.mgmt_server:
                try:
                    await asyncio.wait_for(
                        instance.mgmt_server.stop(), GRACEFUL_SHUTDOWN_TIMEOUT)
                except asyncio.TimeoutError:
                    logger.warning(
                        f"mgmt server for {tool_name} did not stop within "
                        f"{GRACEFUL_SHUTDOWN_TIMEOUT}s — abandoned")
            
            # Unregister from service registry
            if self.service_registry:
                await self.service_registry.unregister(tool_name)
            
            # Cancel the task if running
            if tool_name in self.tasks:
                task = self.tasks[tool_name]
                if not task.done():
                    instance.server.should_exit = True
                    task.cancel()
                    try:
                        await asyncio.wait_for(task, timeout=TASK_CANCEL_TIMEOUT)
                    except asyncio.CancelledError:
                        pass
                    except asyncio.TimeoutError:
                        logger.warning(
                            f"Task for {tool_name} ignored cancellation for "
                            f"{TASK_CANCEL_TIMEOUT}s — forcing shutdown"
                        )
                del self.tasks[tool_name]

            # Shutdown the server only if no task was managing it
            if instance.server.started and tool_name not in self.tasks:
                try:
                    await asyncio.wait_for(
                        instance.server.shutdown(), timeout=GRACEFUL_SHUTDOWN_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Server for {tool_name} did not shut down within "
                        f"{GRACEFUL_SHUTDOWN_TIMEOUT}s — abandoned (port frees on exit)"
                    )
            
            instance.status = "stopped"
            logger.info(f"Server for {tool_name} stopped")
            return True
        
        except Exception as e:
            logger.error(f"Error stopping server for {tool_name}: {e}")
            instance.status = "error"
            instance.error = e
            return False
    
    async def stop_all_servers(self) -> None:
        """Stop all running servers.

        Every await is deadline-bounded (C7): a single stuck server — e.g. a
        uvicorn instance pinned by a live SSE stream — must not hold the other
        tools' ports past the next launcher's port-retry window.
        """
        logger.info("Stopping all servers")

        # Cancel all tasks
        tasks = [t for t in self.tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()

        # Wait for all tasks to complete (bounded)
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=TASK_CANCEL_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"{len(tasks)} server tasks ignored cancellation for "
                    f"{TASK_CANCEL_TIMEOUT}s — proceeding to force shutdown"
                )

        # Shut down all servers concurrently, each with a hard deadline.
        shut_down = await asyncio.gather(
            *(
                self._force_shutdown(instance)
                for instance in self.servers.values()
                if instance.server.started
            ),
            return_exceptions=True,
        )
        for result in shut_down:
            if isinstance(result, Exception):
                logger.error(f"Error shutting down server: {result}")

        # Stop management servers (FEF V3) — bounded, concurrent, never fatal
        mgmt_results = await asyncio.gather(
            *(
                asyncio.wait_for(instance.mgmt_server.stop(), GRACEFUL_SHUTDOWN_TIMEOUT)
                for instance in self.servers.values()
                if instance.mgmt_server is not None
            ),
            return_exceptions=True,
        )
        for result in mgmt_results:
            if isinstance(result, Exception) and not isinstance(result, asyncio.CancelledError):
                logger.error(f"Error stopping management server: {result}")

        # Clear all
        self.tasks.clear()
        for instance in self.servers.values():
            instance.status = "stopped"

        logger.info("All servers stopped")

    async def _force_shutdown(self, instance: ServerInstance) -> None:
        """Shut down one uvicorn server with a hard deadline (C7)."""
        try:
            await asyncio.wait_for(
                instance.server.shutdown(), timeout=GRACEFUL_SHUTDOWN_TIMEOUT
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Server for {instance.tool_name} did not shut down within "
                f"{GRACEFUL_SHUTDOWN_TIMEOUT}s — abandoned (port frees on process exit)"
            )
            raise
    
    def get_server_status(self, tool_name: str) -> str | None:
        """
        Get status of a specific server.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            Server status or None if not found
        """
        instance = self.servers.get(tool_name)
        return instance.status if instance else None
    
    def get_all_statuses(self) -> dict[str, str]:
        """
        Get status of all servers.
        
        Returns:
            Dictionary of tool name -> status
        """
        return {
            name: instance.status
            for name, instance in self.servers.items()
        }
    
    def get_server_instance(self, tool_name: str) -> ServerInstance | None:
        """
        Get a server instance by name.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            ServerInstance or None if not found
        """
        return self.servers.get(tool_name)
    
    def get_all_instances(self) -> dict[str, ServerInstance]:
        """
        Get all server instances.
        
        Returns:
            Dictionary of tool name -> ServerInstance
        """
        return self.servers.copy()
    
    def is_server_running(self, tool_name: str) -> bool:
        """
        Check if a server is currently running.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            True if server is running, False otherwise
        """
        status = self.get_server_status(tool_name)
        return status == "running"
    
    def get_running_servers(self) -> list[str]:
        """
        Get list of running server names.
        
        Returns:
            List of tool names with running servers
        """
        return [
            name
            for name, status in self.get_all_statuses().items()
            if status == "running"
        ]
    
    def get_error_servers(self) -> list[str]:
        """
        Get list of servers with errors.
        
        Returns:
            List of tool names with error status
        """
        return [
            name
            for name, status in self.get_all_statuses().items()
            if status == "error"
        ]
    
    def get_summary(self) -> dict[str, any]:
        """
        Get summary of all servers.
        
        Returns:
            Dictionary with server summary information
        """
        statuses = self.get_all_statuses()
        running = sum(1 for s in statuses.values() if s == "running")
        errors = sum(1 for s in statuses.values() if s == "error")
        stopped = sum(1 for s in statuses.values() if s == "stopped")
        starting = sum(1 for s in statuses.values() if s == "starting")
        
        return {
            "total_servers": len(self.servers),
            "running": running,
            "starting": starting,
            "stopped": stopped,
            "errors": errors,
            "servers": {
                name: {
                    "port": instance.port,
                    "status": instance.status,
                    "start_time": instance.start_time.isoformat() if instance.start_time else None,
                    "error": str(instance.error) if instance.error else None
                }
                for name, instance in self.servers.items()
            }
        }


async def run_servers_concurrently(
    tools_metadata: list[ToolMetadata],
    ports: dict[str, int],
    host: str = DEFAULT_HOST,
    log_level: str = "info"
) -> dict[str, ServerInstance]:
    """
    Run multiple Uvicorn servers concurrently.
    
    Args:
        tools_metadata: List of tool metadata objects
        ports: Dictionary of tool name -> port
        host: Host address for servers
        log_level: Log level for servers
        
    Returns:
        Dictionary of tool name -> ServerInstance
    """
    manager = ServerManager(host=host, log_level=log_level)
    instances = {}
    
    async def start_and_run(tool_metadata: ToolMetadata) -> ServerInstance | None:
        """Start and run a single server."""
        tool_name = tool_metadata.name
        port = ports.get(tool_name)
        
        if port is None:
            logger.error(f"No port allocated for {tool_name}")
            return None
        
        try:
            instance = await manager.start_server(tool_metadata, port)
            return instance
        except Exception as e:
            logger.error(f"Failed to start server for {tool_name}: {e}")
            return None
    
    # Start all servers
    start_tasks = [
        start_and_run(tool_metadata)
        for tool_metadata in tools_metadata
    ]
    
    results = await asyncio.gather(*start_tasks, return_exceptions=True)
    
    # Collect successful instances
    for result in results:
        if isinstance(result, ServerInstance):
            instances[result.tool_name] = result
        elif isinstance(result, Exception):
            logger.error(f"Server startup error: {result}")
    
    return instances
