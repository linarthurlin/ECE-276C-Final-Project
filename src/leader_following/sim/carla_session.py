"""Owned synchronous CARLA world and episode resources."""

import math
import threading
import time
from typing import Callable, Optional


class CarlaSession:
    """One batch context; calibration supplies the fixed step explicitly.

    The Traffic Manager belongs to the fresh server, so its prior synchronous
    state is False for a freshly owned server; CARLA does not expose a
    corresponding Traffic Manager synchronous-state getter.
    """

    def __init__(
        self,
        manager,
        benchmark,
        group_id: str,
        *,
        fixed_delta_seconds: float,
        connection_timeout: float = 20.0,
        rpc_timeout: float = 5.0,
        client_factory: Optional[Callable] = None,
        cleanup_timeout: float = 5.0,
        phase_logger: Optional[Callable[[str], None]] = None,
        no_rendering_mode: bool = False,
    ):
        if not math.isfinite(fixed_delta_seconds) or fixed_delta_seconds <= 0:
            raise ValueError("A positive calibrated fixed step is required")
        if any(
            not math.isfinite(value) or value <= 0
            for value in (connection_timeout, rpc_timeout)
        ):
            raise ValueError("Connection and RPC timeouts must be positive")
        if not math.isfinite(cleanup_timeout) or cleanup_timeout <= 0:
            raise ValueError("A finite positive cleanup timeout is required")
        groups = {group["id"]: group for group in benchmark["experiment"]["groups"]}
        if group_id not in groups:
            raise ValueError("Unknown scenario group {}".format(group_id))
        self.manager = manager
        if type(no_rendering_mode) is not bool:
            raise ValueError("Rendering mode must be an explicit boolean")
        self.no_rendering_mode = no_rendering_mode
        self.benchmark = benchmark
        self.group = groups[group_id]
        self.fixed_delta_seconds = fixed_delta_seconds
        self.connection_timeout = connection_timeout
        self.rpc_timeout = rpc_timeout
        self._client_factory = client_factory
        self.cleanup_timeout = cleanup_timeout
        self._phase_logger = phase_logger
        self._pending_cleanup = []
        self.client = self.world = self.traffic_manager = None
        self._settings = None
        self._actors = []
        self._sensors = []
        self._closers = []
        self._manager_entered = False
        self._tm_configured = False
        self._episode_started = False

    def __enter__(self):
        try:
            self.manager.__enter__()
            self._manager_entered = True
            factory = self._client_factory
            if factory is None:
                import carla

                factory = carla.Client
            self.client = factory("127.0.0.1", self.manager.options.port)
            deadline = time.monotonic() + self.connection_timeout
            last_error = None
            while time.monotonic() < deadline:
                self.client.set_timeout(
                    min(self.rpc_timeout, deadline - time.monotonic())
                )
                try:
                    version = self.client.get_server_version()
                    break
                except RuntimeError as error:
                    last_error = error
                    time.sleep(min(0.01, max(0, deadline - time.monotonic())))
            else:
                raise TimeoutError("CARLA connection timed out") from last_error
            expected_version = self.benchmark["simulator"]["carla_version"]
            client_version = self.client.get_client_version()
            if client_version != expected_version:
                raise RuntimeError(
                    "CARLA client version does not match benchmark: {}".format(
                        client_version
                    )
                )
            if version != expected_version:
                raise RuntimeError(
                    "CARLA server version does not match benchmark: {}".format(version)
                )
            self.client.set_timeout(self.rpc_timeout)
            self._load_world()
            return self
        except BaseException:
            self.close()
            raise

    def _load_world(self):
        simulator = self.benchmark["simulator"]
        map_name = self.group["map"]
        world_map_name = simulator.get("world_map_by_map", {}).get(map_name, map_name)
        map_layer_name = simulator.get("map_layers_by_map", {}).get(map_name)
        if map_layer_name is None:
            self.world = self.client.load_world(world_map_name)
        else:
            import carla

            try:
                map_layer = getattr(carla.MapLayer, map_layer_name)
            except AttributeError as error:
                raise ValueError(
                    "Unknown CARLA map layer: {}".format(map_layer_name)
                ) from error
            self.world = self.client.load_world(world_map_name, map_layers=map_layer)
        self._settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.fixed_delta_seconds
        settings.no_rendering_mode = self.no_rendering_mode
        self.world.apply_settings(settings)
        if not simulator.get("traffic_manager_synchronous", True):
            return
        self.traffic_manager = self.client.get_trafficmanager(
            self.manager.options.traffic_manager_port
        )
        self._tm_configured = True
        self.traffic_manager.set_synchronous_mode(True)
        self.traffic_manager.set_random_device_seed(self.group["paired_seed"])

    def prepare_episode(self):
        """Honor the canonical world reload and reseed after the first episode."""
        if any(worker.is_alive() for worker in self._pending_cleanup):
            raise RuntimeError(
                "Cannot start an episode while timed-out cleanup is pending"
            )
        if self._episode_started:
            reload_world = self.benchmark["simulator"]["reload_world_between_episodes"]
            errors = []
            try:
                self._attempt_phase(
                    "session.episode_resources",
                    self._close_episode_resources,
                    errors,
                )
                if reload_world:
                    if self._tm_configured:
                        self._attempt_phase(
                            "session.traffic_manager.sync_off",
                            lambda: self.traffic_manager.set_synchronous_mode(False),
                            errors,
                        )
                        # The Traffic Manager belongs to this managed server.
                        # Stop Traffic Manager before controlled actors are
                        # destroyed; a prior native shutdown path aborted here.
                        self._tm_configured = False
                    if self._settings is not None:
                        self._attempt_phase(
                            "session.world.restore_settings",
                            lambda: self.world.apply_settings(self._settings),
                            errors,
                        )
                        self._settings = None
                if errors:
                    raise RuntimeError(
                        "CARLA episode cleanup failed: {}".format(errors)
                    ) from errors[0]
            finally:
                self.client.set_timeout(self.rpc_timeout)
            if reload_world:
                self._load_world()
        self._episode_started = True

    def own_actor(self, actor, *, sensor: bool = False):
        if actor is None:
            raise RuntimeError("CARLA actor spawn failed")
        (self._sensors if sensor else self._actors).append(actor)
        return actor

    def own_cleanup(self, close: Callable, *, timeout: Optional[float] = None):
        """Register a Python closer that releases the GIL while blocking.

        The closer runs in a daemon thread with cleanup_timeout as its deadline.
        A timeout is reported and never prevents the owned server shutdown. A
        closer must be safe to finish after a timeout and must not control cars.
        Native GIL-holding teardown requires a process boundary instead.
        """
        budget = self.cleanup_timeout if timeout is None else timeout
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("A finite positive cleanup timeout is required")
        self._closers.append((close, budget))

    def _bounded_cleanup(self, function, timeout):
        result = []

        def run():
            try:
                function()
            except BaseException as error:
                result.append(error)

        worker = threading.Thread(target=run, daemon=True, name="carla-python-cleanup")
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            self._pending_cleanup.append(worker)
            raise TimeoutError("cleanup callback timed out")
        if result:
            raise RuntimeError(
                "cleanup callback failed: {}".format(result[0])
            ) from result[0]

    def _record_phase(self, event, errors):
        if self._phase_logger is None:
            return
        try:
            self._phase_logger(event)
        except Exception as error:
            errors.append(
                RuntimeError("CARLA phase logger failed at {}: {}".format(event, error))
            )

    def _attempt_phase(self, name, function, errors):
        self._record_phase(name + ".start", errors)
        try:
            function()
        except Exception as error:
            errors.append(error)
            self._record_phase(name + ".error:" + type(error).__name__, errors)
        else:
            self._record_phase(name + ".done", errors)

    def own_dashboard(self, dashboard, *, timeout: Optional[float] = None):
        self.own_cleanup(dashboard.close, timeout=timeout)
        return dashboard

    def tick(self) -> int:
        return self.world.tick(self.rpc_timeout)

    def close_episode(self):
        """Release episode sensors and callbacks, retaining actors until transition.

        Stop Traffic Manager before destroying controlled actors. A prior
        native shutdown path aborted when this order was reversed.
        """
        try:
            self._close_episode_resources(destroy_actors=False)
        finally:
            if self.client is not None:
                self.client.set_timeout(self.rpc_timeout)

    def _close_episode_resources(self, *, destroy_actors=True):
        """Keep the cleanup budget active for a larger teardown operation."""
        errors = []

        if self.client is not None:
            # TM shares this same client with world.tick. Its Stop wakes the
            # synchronous wait; remaining network calls use this finite timeout.
            try:
                self.client.set_timeout(min(self.rpc_timeout, self.cleanup_timeout))
            except Exception as error:
                errors.append(error)
        # Stop every callback first, even when stopping one sensor fails.
        for index, sensor in reversed(list(enumerate(self._sensors))):
            self._attempt_phase(
                "episode.sensor.{}.stop".format(index), sensor.stop, errors
            )
        for index, sensor in reversed(list(enumerate(self._sensors))):
            self._attempt_phase(
                "episode.sensor.{}.destroy".format(index), sensor.destroy, errors
            )
        if destroy_actors:
            for index, actor in reversed(list(enumerate(self._actors))):
                self._attempt_phase(
                    "episode.actor.{}.destroy".format(index), actor.destroy, errors
                )
        for index, (close, budget) in reversed(list(enumerate(self._closers))):
            self._attempt_phase(
                "episode.cleanup.{}".format(index),
                lambda close=close, budget=budget: self._bounded_cleanup(close, budget),
                errors,
            )
        self._sensors.clear()
        if destroy_actors:
            self._actors.clear()
        self._closers.clear()
        if errors:
            raise RuntimeError(
                "CARLA episode cleanup failed: {}".format(errors)
            ) from errors[0]

    def close(self):
        errors = []

        if self._tm_configured:
            self._attempt_phase(
                "session.traffic_manager.shutdown",
                self.traffic_manager.shut_down,
                errors,
            )
            self._tm_configured = False

        self._attempt_phase(
            "session.episode_resources", self._close_episode_resources, errors
        )

        if self._settings is not None:
            self._attempt_phase(
                "session.world.restore_settings",
                lambda: self.world.apply_settings(self._settings),
                errors,
            )
            self._settings = None
        if self._manager_entered:
            # Release CARLA RPC wrappers before terminating their owned server.
            self.traffic_manager = None
            self.world = None
            self.client = None
            exited = []

            def exit_manager():
                self.manager.__exit__(None, None, None)
                exited.append(True)

            self._attempt_phase(
                "session.managed_server.exit",
                exit_manager,
                errors,
            )
            if exited:
                self._manager_entered = False
        if errors:
            raise RuntimeError(
                "CARLA session cleanup failed: {}".format(errors)
            ) from errors[0]

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_value is not None and self._phase_logger is not None:
            import traceback as traceback_module

            self._phase_logger(
                "episode.failure:"
                + "".join(
                    traceback_module.format_exception(exc_type, exc_value, traceback)
                )
            )
        self.close()
