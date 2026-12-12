"""Bounded ownership of local CARLA servers; importing never starts one."""

import ctypes
import math
import os
import socket
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass
class ServerOptions:
    executable: Path
    port: int = 2000
    traffic_manager_port: int = 8000
    startup_timeout: float = 60.0
    shutdown_timeout: float = 15.0
    poll_interval: float = 0.05
    offscreen_verified: bool = False
    smoke_probe: bool = False
    log_path: Optional[Path] = None
    temp_directory: Optional[Path] = None

    def __post_init__(self):
        if (
            not 1024 <= self.port <= 65533
            or not 1024 <= self.traffic_manager_port <= 65535
        ):
            raise ValueError("CARLA ports must be unprivileged valid ports")
        if self.traffic_manager_port in range(self.port, self.port + 3):
            raise ValueError("Traffic Manager port overlaps CARLA ports")
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                self.startup_timeout,
                self.shutdown_timeout,
                self.poll_interval,
            )
        ):
            raise ValueError("Timeouts and poll interval must be positive")


def port_available(port: int) -> bool:
    """Check bindability, including listeners that do not accept connections."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def configure_carla_cache_directory() -> Path:
    """Point the CARLA client and server at a writable, project-local cache."""
    configured = os.environ.get("CARLA_CACHE_DIR")
    cache_directory = (
        Path(configured)
        if configured
        else Path(__file__).resolve().parents[3] / "results" / "carla-cache"
    )
    cache_directory = cache_directory.resolve()
    cache_directory.mkdir(parents=True, exist_ok=True)
    os.environ["CARLA_CACHE_DIR"] = str(cache_directory)
    return cache_directory


class ManagedServer:
    """Own one CARLA process and its ports; disjoint server leases may coexist.

    On Windows launch the packaged Win64 shipping binary directly: the top-level
    launcher creates a child and its PID is not the server's lifetime. The
    manager leases every RPC, streaming, and Traffic Manager port so concurrent
    instances can run safely without allowing port collisions.
    """

    _registry_lock = threading.Lock()
    _active_ports = set()

    def __init__(
        self,
        options: ServerOptions,
        *,
        spawn: Callable = subprocess.Popen,
        port_available: Callable = port_available,
    ):
        if not options.offscreen_verified and not options.smoke_probe:
            raise ValueError(
                "Off-screen support requires a bounded RGB smoke probe first"
            )
        self.options = options
        self._spawn = spawn
        self._port_available = port_available
        self.process = None
        self.exit_verified = False
        self.exit_code: Optional[int] = None
        self.pid: Optional[int] = None
        self.ownership_token: Optional[str] = None
        self._lease_handles = []
        self._reserved_ports = ()
        self._close_job = None
        self._log_handle = None
        self.command = [
            str(options.executable),
            "-RenderOffScreen",
            "-nosound",
            "-carla-rpc-port={}".format(options.port),
        ]

    @property
    def ports(self):
        return (
            self.options.port,
            self.options.port + 1,
            self.options.port + 2,
            self.options.traffic_manager_port,
        )

    def _acquire(self):
        with self._registry_lock:
            conflicts = sorted(set(self.ports).intersection(self._active_ports))
            if conflicts:
                raise RuntimeError(
                    "CARLA ports already leased by another managed instance: {}".format(
                        conflicts
                    )
                )
            self._active_ports.update(self.ports)
            self._reserved_ports = self.ports
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateMutexW.restype = ctypes.c_void_p
            kernel.CreateMutexW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_bool,
                ctypes.c_wchar_p,
            ]
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            for port in sorted(self.ports):
                name = "Local\\ECE276CManagedCARLA_Port_{}".format(port)
                handle = kernel.CreateMutexW(None, False, name)
                if not handle:
                    raise OSError(
                        ctypes.get_last_error(),
                        "Could not create CARLA port ownership mutex {}".format(port),
                    )
                result = kernel.WaitForSingleObject(handle, 0)
                acquired = result in (0, 0x80)
                self._lease_handles.append((handle, acquired))
                if not acquired:
                    raise RuntimeError(
                        "CARLA port {} is already leased by another managed instance".format(
                            port
                        )
                    )

    @staticmethod
    def _configure_cache_environment():
        configure_carla_cache_directory()
        return os.environ.copy()

    def __enter__(self):
        try:
            if self._spawn is subprocess.Popen and os.name != "nt":
                raise RuntimeError(
                    "Production CARLA requires Windows Job process ownership"
                )
            self._acquire()
            busy = [port for port in self.ports if not self._port_available(port)]
            if busy:
                raise RuntimeError(
                    "Refusing unmanaged server: ports in use {}".format(busy)
                )
            environment = self._configure_cache_environment()
            if self._spawn is subprocess.Popen:
                if not self.options.executable.is_file():
                    raise FileNotFoundError(self.options.executable)
                if os.name == "nt" and "Shipping" not in self.options.executable.name:
                    raise ValueError(
                        "Use the packaged Win64 Shipping executable directly"
                    )
            kwargs = dict(
                cwd=str(self.options.executable.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=environment,
            )
            if self.options.temp_directory is not None:
                temp_directory = self.options.temp_directory.resolve()
                temp_directory.mkdir(parents=True, exist_ok=True)
                environment["TEMP"] = str(temp_directory)
                environment["TMP"] = str(temp_directory)
            if self.options.log_path is not None:
                self._log_handle = self.options.log_path.open("wb")
                kwargs["stdout"] = self._log_handle
                kwargs["stderr"] = subprocess.STDOUT
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            self.exit_verified = False
            self.exit_code = None
            if os.name == "nt" and self._spawn is subprocess.Popen:
                from .windows_job import spawn_owned

                self.process, self._close_job = spawn_owned(
                    self.command,
                    kwargs["cwd"],
                    self._log_handle,
                    environment=kwargs.get("env"),
                )
            else:
                self.process = self._spawn(self.command, **kwargs)
            self.pid = self.process.pid
            self.ownership_token = uuid.uuid4().hex
            if self._log_handle is not None:
                self._log_handle.write(
                    (
                        "MANAGED_START pid={} token={}\n".format(
                            self.pid, self.ownership_token
                        )
                    ).encode("ascii")
                )
                self._log_handle.flush()
            deadline = time.monotonic() + self.options.startup_timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError("Owned CARLA process exited during startup")
                if not self._port_available(self.options.port):
                    return self
                time.sleep(
                    min(self.options.poll_interval, max(0, deadline - time.monotonic()))
                )
            raise TimeoutError("CARLA startup timed out")
        except BaseException:
            self.close()
            raise

    def _release_ownership(self):
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        if self._lease_handles:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.ReleaseMutex.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            for handle, acquired in reversed(self._lease_handles):
                if acquired:
                    kernel.ReleaseMutex(handle)
                kernel.CloseHandle(handle)
            self._lease_handles.clear()
        if self._reserved_ports:
            with self._registry_lock:
                self._active_ports.difference_update(self._reserved_ports)
            self._reserved_ports = ()

    def close(self):
        """Retain the PID, handle and lease until wait/poll confirms OS exit.

        A failed terminate/kill/wait is retryable via this same manager. Another
        manager cannot acquire overlapping ports while this process may be alive;
        managers with disjoint port sets remain independent.
        """
        errors = []
        if self.process is not None:
            try:
                if self.process.poll() is None:
                    try:
                        if self._close_job is not None:
                            self._close_job()
                            self._close_job = None
                        else:
                            self.process.terminate()
                    except Exception as error:
                        errors.append(error)
                        if self._close_job is not None:
                            try:
                                self.process.terminate()
                            except Exception as fallback_error:
                                errors.append(fallback_error)
                try:
                    self.exit_code = self.process.wait(
                        timeout=self.options.shutdown_timeout
                    )
                    self.exit_verified = True
                except subprocess.TimeoutExpired as error:
                    errors.append(error)
                    try:
                        if self._close_job is not None:
                            self._close_job()
                            self._close_job = None
                        else:
                            self.process.kill()
                    except Exception as error:
                        errors.append(error)
                    try:
                        self.exit_code = self.process.wait(
                            timeout=self.options.shutdown_timeout
                        )
                        self.exit_verified = True
                    except Exception as error:
                        errors.append(error)
            except Exception as error:
                errors.append(error)
            if not self.exit_verified:
                code = self.process.poll()
                if code is not None:
                    self.exit_code = code
                    self.exit_verified = True
            if self.exit_verified:
                # A first wait timeout is the expected trigger for escalation.
                errors = [
                    error
                    for error in errors
                    if not isinstance(error, subprocess.TimeoutExpired)
                ]
                deadline = time.monotonic() + self.options.shutdown_timeout
                while True:
                    busy = [
                        port for port in self.ports if not self._port_available(port)
                    ]
                    if not busy:
                        break
                    if time.monotonic() >= deadline:
                        errors.append(
                            RuntimeError("CARLA ports not released: {}".format(busy))
                        )
                        break
                    time.sleep(
                        min(
                            self.options.poll_interval,
                            max(0, deadline - time.monotonic()),
                        )
                    )
                self.process = None
            else:
                errors.append(
                    RuntimeError("Owned CARLA may still be alive; ownership retained")
                )
        if self.process is None:
            if self._close_job is not None:
                self._close_job()
                self._close_job = None
            self._release_ownership()
        if errors:
            raise RuntimeError(
                "Managed CARLA shutdown failed: {}".format(errors)
            ) from errors[0]

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
