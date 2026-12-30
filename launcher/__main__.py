#!/usr/bin/env python3
"""
MCP Launcher CLI

Command-line interface for the MCP Launcher with FEF V3 support.

Usage:
    python -m launcher [OPTIONS]

Examples:
    # Start management server only
    python -m launcher --management-port 8200

    # Start with specific tools
    python -m launcher --tools seekmcp,simplemcp

    # Start with custom config
    python -m launcher --config /path/to/config.json

    # Start with debug logging
    python -m launcher --debug
"""

import argparse
import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env at startup so env vars are available to all tools
_root_env = Path(__file__).resolve().parent.parent / ".env"
if _root_env.exists():
    load_dotenv(_root_env, encoding="utf-8-sig")

# M4: adopt cluster env/auth overrides BEFORE any launcher/tool import — in
# db mode the shared state is authoritative for centrally-mutated values
# (best-effort: if the state backend is unreachable, local values are used).
# Same point in the startup sequence as the legacy launchmcp.py entry point;
# without it `python -m launcher` bypasses the M4 state plane entirely.
try:
    from tools.shared.cluster import is_db_mode
    if is_db_mode():
        from launcher.env_manager import adopt_cluster_overrides
        _adopted = adopt_cluster_overrides()
        if any(_adopted.values()):
            print(f"[M4] adopted cluster overrides: {_adopted}", flush=True)
except Exception as _e:
    print(f"[M4] cluster override adoption failed: {_e}", flush=True)

from .launcher_config import Config
from .config_types import DEFAULT_HOST
from .server_manager import ServerManager
from .service_registry import ServiceRegistry
from .management_server import ManagementServer
from .port_manager import PortManager, PortType
from .tool_discovery import ToolDiscovery


logger = logging.getLogger(__name__)


def _resolve_management_api_key(cli_key: str | None) -> str | None:
    """Central API key for the management server: the --api-key CLI override
    wins over the MCP_MANAGEMENT_API_KEY env fallback (usually loaded from
    .env). Without either, ManagementServer serves OPEN and warns."""
    return cli_key or os.environ.get("MCP_MANAGEMENT_API_KEY")


def setup_logging(debug: bool = False, config_path: str | None = None,
                  level: str | None = None) -> None:
    """Configure logging — console + rotating file handler.

    The file handler is built from config/launcher_config.json logging block
    (default: logs/launcher.log, rotated monthly). This keeps the new
    `python -m launcher` entry point consistent with the legacy launchmcp.py,
    which already used the same make_file_handler helper.

    ``level`` honors --log-level (R21, review 2026-11-11: the flag was parsed
    but never applied before); ``debug`` still wins over it.
    """
    if debug:
        log_level = logging.DEBUG
    # argparse choices already validated the value
    elif level:
        log_level = getattr(logging, level, logging.INFO)
    else:
        log_level = logging.INFO
    fmt = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    # Rotating file handler from config (monthly rotation by default).
    try:
        from launcher.launcher_config import Config
        from launcher.config_types import make_file_handler
        # Same file the legacy entry point defaults to (launchmcp.py) —
        # Config() with no path loads built-in defaults whose logging.file
        # is None, which would silently skip the file handler.
        resolved = config_path or str(
            Path(__file__).resolve().parent.parent / "config" / "launcher_config.json"
        )
        cfg = Config(resolved).logging_config
        fh = make_file_handler(cfg)
        if fh is not None:
            fh.setFormatter(fmt)
            root.addHandler(fh)
    except Exception as e:
        # Logging setup must never crash startup.
        logging.getLogger(__name__).warning(f"Could not configure file logging: {e}")


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MCP Launcher - Start and manage MCP tools with FEF V3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --management-port 8200
  %(prog)s --tools seekmcp,simplemcp
  %(prog)s --config /path/to/config.json
  %(prog)s --debug
        """
    )
    
    parser.add_argument(
        "--management-port",
        type=int,
        default=None,
        help="Port for the management server (default: from ports.json)"
    )
    
    parser.add_argument(
        "--management-host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Host for the management server (default: {DEFAULT_HOST})"
    )
    
    parser.add_argument(
        "--tools",
        type=str,
        help="Comma-separated list of tools to start (default: all discovered)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--tools-dir",
        type=str,
        default="tools",
        help="Directory containing tool modules (default: tools)"
    )
    
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Host for tool servers (default: {DEFAULT_HOST})"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level (default: INFO)"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    
    parser.add_argument(
        "--no-management",
        action="store_true",
        help="Disable management server"
    )
    
    parser.add_argument(
        "--api-key",
        type=str,
        help="API key for management server authentication"
    )

    parser.add_argument(
        "--transport",
        type=str,
        choices=["multi", "streamable-http", "streamable-stateless", "sse"],
        default=None,
        help="Transport protocol for all tools (default: multi — every dialect "
             "at once; sse is legacy compatibility for outdated harnesses)"
    )
    
    return parser.parse_args(args)


class Launcher:
    """Main launcher class."""
    
    def __init__(self, args: argparse.Namespace):
        """
        Initialize the launcher.
        
        Args:
            args: Parsed command-line arguments
        """
        self.args = args
        self.running = False
        
        # Set transport protocol before tool modules are imported. Default is
        # unset -> tools build the versatile multi-transport app (/mcp,
        # /mcp-stateless, /sse). An explicit value pins ALL tools to one mode.
        transport = args.transport or os.environ.get("MCP_TRANSPORT")
        if transport:
            if transport not in ("multi", "streamable-http", "streamable-stateless", "sse"):
                raise ValueError(
                    f"Unsupported transport {transport!r}: 'multi' (default), "
                    "'streamable-http', 'streamable-stateless' or 'sse'"
                )
            os.environ["MCP_TRANSPORT"] = transport
            logger.info(f"Transport protocol: {transport}")
        else:
            logger.info("Transport: multi (default — /mcp stateful+stateless, /sse)")

        # Fail fast if another launcher instance is already running
        from launcher.port_manager import management_endpoint_occupied
        if management_endpoint_occupied():
            raise RuntimeError(
                "Another launcher instance appears to be already running "
                "(management API port 8200 is responding). Stop it first: "
                "pkill -INT -f launchmcp.py — wait for shutdown — then start again."
            )
        
        # Load configuration
        if args.config:
            self.config = Config(config_path=args.config)
        else:
            self.config = Config()
        
        # Initialize components
        self.service_registry = ServiceRegistry()
        
        # Build ports_config from self.config (following the pattern in launchmcp.py)
        port_config = self.config.port_config
        ports_config = {
            "ranges": port_config.ranges,
            "reserved": port_config.reserved_ports,
            "assignments": port_config.manual_ports
        }

        self.port_manager = PortManager(
            ports_config=ports_config,
            mode=port_config.mode,
            base_port=port_config.base_port,
        )
        self.server_manager = ServerManager(
            host=args.host,
            service_registry=self.service_registry,
            enable_management=not args.no_management
        )
        
        # Management server
        self.management_server: ManagementServer | None = None
        
        # Tool discovery
        self.tool_discovery = ToolDiscovery(
            search_paths=[str(Path(args.tools_dir).resolve())]
        )
        
        # Shutdown event
        self._shutdown_event = asyncio.Event()
    
    async def start(self) -> None:
        """Start the launcher."""
        logger.info("Starting MCP Launcher with FEF V3")
        
        # Start service registry
        await self.service_registry.start()
        logger.info("Service registry started")
        
        # Start management server
        if not self.args.no_management:
            # Get port from CLI arg, config, or ports.json
            mgmt_port = self.args.management_port
            if mgmt_port is None:
                try:
                    mgmt_port = self.config.port_config.reserved_ports.get("central_management")
                    if mgmt_port is None:
                        raise ValueError("central_management port not found in ports.json")
                except Exception as e:
                    logger.error(f"Could not get management port: {e}")
                    raise
            
            self.management_server = ManagementServer(
                service_registry=self.service_registry,
                port=mgmt_port,
                host=self.args.management_host,
                api_key=_resolve_management_api_key(self.args.api_key),
            )

            # M4: register this node in the cluster registry (runtime mask
            # fan-out targets). No-op outside db mode / without node identity.
            # Same position relative to server start as the legacy entry point.
            try:
                from tools.shared import cluster
                if (cluster.is_db_mode()
                        and os.environ.get("MCP_NODE_NAME")
                        and os.environ.get("MCP_NODE_CENTRAL_URL")):
                    cluster.register_node(
                        os.environ["MCP_NODE_NAME"],
                        os.environ["MCP_NODE_CENTRAL_URL"])
                    logger.info(
                        f"[M4] node '{os.environ['MCP_NODE_NAME']}' registered "
                        "in the cluster registry")
            except Exception as e:
                logger.warning(f"[M4] node registration failed: {e}")

            await self.management_server.start()
            logger.info(
                f"Management server started on "
                f"{self.args.management_host}:{mgmt_port}"
            )
        
        # Discover tools
        tools = self.tool_discovery.discover()
        logger.info(f"Discovered {len(tools)} tools")
        
        # Filter tools if specified
        if self.args.tools:
            tool_names = [t.strip() for t in self.args.tools.split(",")]
            tools = {name: meta for name, meta in tools.items() if name in tool_names}
            logger.info(f"Filtered to {len(tools)} tools: {list(tools.keys())}")
        
        # Start tools — wait out busy manual ports together first (restart race):
        # one parallel window for all tools instead of a serial wait per tool.
        manual_map = {name: self.port_manager.get_manual_port(name) for name in tools}
        still_busy = self.port_manager.wait_for_busy_ports(
            {n: p for n, p in manual_map.items() if p is not None})
        for tool_name, tool_metadata in tools.items():
            if tool_name in still_busy:
                logger.error(f"Skipping {tool_name}: manual port still busy after retry window")
                continue
            try:
                # Allocate ports
                mcp_port = self.port_manager.allocate_port(tool_name, port_type=PortType.MCP)
                mgmt_port = self.port_manager.allocate_port(f"{tool_name}_mgmt", port_type=PortType.MANAGEMENT) if not self.args.no_management else None
                
                # Start server
                await self.server_manager.start_server(
                    tool_metadata=tool_metadata,
                    port=mcp_port,
                    mgmt_port=mgmt_port
                )
                
                logger.info(
                    f"Started {tool_name}: MCP={mcp_port}, "
                    f"Management={mgmt_port or 'disabled'}"
                )
            except Exception as e:
                # R5 already cancels the half-started MCP task inside
                # start_server; release the port reservations too, so a
                # retry in this process doesn't see phantom allocations.
                logger.error(f"Failed to start {tool_name}: {e}")
                self.port_manager.release_port(tool_name)
                self.port_manager.release_port(f"{tool_name}_mgmt")
        
        self.running = True
        logger.info("Launcher started successfully")
        
        # Print summary
        self._print_summary()
    
    async def stop(self) -> None:
        """Stop the launcher. Every await is deadline-bounded (C7 / review
        2026-10-24 L2) — a dying launcher must never hold tool ports past the
        next launcher's 20s retry window. This mirrors launchmcp.py's
        shutdown, which always had these bounds."""
        logger.info("Stopping MCP Launcher")

        self.running = False

        # Stop all tool servers (hard deadline like launchmcp.py:993-999)
        try:
            await asyncio.wait_for(self.server_manager.stop_all_servers(), timeout=15)
        except asyncio.TimeoutError:
            logger.error(
                "Graceful shutdown exceeded 15s — forcing exit so the OS "
                "reclaims all tool ports immediately")
            os._exit(1)
        logger.info("All tool servers stopped")

        # Stop management server
        if self.management_server:
            await self.management_server.stop()
            logger.info("Management server stopped")

        # Stop service registry
        await self.service_registry.stop()
        logger.info("Service registry stopped")

        logger.info("Launcher stopped")
    
    async def run(self) -> None:
        """Run the launcher until shutdown."""
        await self.start()
        
        # Wait for shutdown signal
        await self._shutdown_event.wait()
        
        await self.stop()
    
    def shutdown(self) -> None:
        """Trigger shutdown."""
        self._shutdown_event.set()
    
    def _print_summary(self) -> None:
        """Print startup summary."""
        print("\n" + "=" * 60)
        print("MCP Launcher with FEF V3")
        print("=" * 60)
        
        if not self.args.no_management:
            print(f"\nManagement Server: http://{self.args.management_host}:{self.management_server.port}")
            print(f"  Health: http://{self.args.management_host}:{self.management_server.port}/health")
            print(f"  Tools:  http://{self.args.management_host}:{self.management_server.port}/api/tools")
        
        instances = self.server_manager.get_all_instances()
        if instances:
            print(f"\nRunning Tools ({len(instances)}):")
            for name, instance in instances.items():
                mgmt_info = f"Management: {instance.mgmt_port}" if instance.mgmt_port else "Management: disabled"
                print(f"  - {name}: MCP={instance.port}, {mgmt_info}")
        
        print("\nPress Ctrl+C to stop")
        print("=" * 60 + "\n")


async def main(args: list[str] | None = None) -> None:
    """Main entry point."""
    parsed_args = parse_args(args)
    
    # Setup logging
    setup_logging(debug=parsed_args.debug, config_path=parsed_args.config,
                  level=parsed_args.log_level)
    
    # Create launcher
    launcher = Launcher(parsed_args)
    
    # Setup signal handlers
    loop = asyncio.get_running_loop()
    
    def signal_handler():
        logger.info("Received shutdown signal")
        launcher.shutdown()
    
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)
    
    # Run launcher
    try:
        await launcher.run()
    except Exception as e:
        logger.error(f"Launcher error: {e}", exc_info=True)
        sys.exit(1)


def _arm_exit_guard(exit_code: int, delay: float = 5.0) -> None:
    """C7 post-run exit guard (review 2026-10-24 L2): a lingering non-daemon
    thread keeps the interpreter (and every tool port fd) alive after main()
    finished — launchmcp.py has carried this watchdog since 2026-09-05; the
    `python -m launcher` entry did not. sys.exit still wins the race when
    nothing lingers."""
    import threading

    timer = threading.Timer(delay, lambda: os._exit(exit_code))
    timer.daemon = True
    timer.start()


def cli_main() -> None:
    """CLI entry point."""
    asyncio.run(main())
    # main() returns only after launcher.stop() — arm the guard AFTER, so a
    # hung shutdown never gets a second exit path racing the os._exit(1) in
    # stop()'s timeout branch.
    _arm_exit_guard(0)


if __name__ == "__main__":
    cli_main()
