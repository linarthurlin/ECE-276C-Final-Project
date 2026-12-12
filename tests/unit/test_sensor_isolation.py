"""Exercise the actual formal path with obsolete dependencies unavailable."""

from pathlib import Path
import os
import subprocess
import sys


def test_formal_object_runtime_needs_no_rgb_or_neural_inference_packages():
    code = """
import importlib.abc,sys
class DenyLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','torchvision','ultralytics','cv2','carla'}:
            raise ImportError('Forbidden formal-runtime dependency: '+fullname)
        if fullname.startswith(('leader_following.perception','leader_following.prediction','leader_following.evaluation.history_oracle')):
            raise ImportError('Forbidden formal-runtime module: '+fullname)
sys.meta_path.insert(0,DenyLegacy())
from pathlib import Path
from leader_following.config import load_benchmark
from leader_following.control.following import FollowingController
from leader_following.runtime import EgoTelemetry,ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement
from leader_following.sim.qualification import AVAILABLE_METHODS
for policy in ('nestlinger_kinematic','nestlinger_calibrated'):
    config=load_benchmark(Path('configs/benchmark.toml'))
    config['estimation']['odometry_model']=policy
    c=FollowingController(config)
    m=ObjectMeasurement(0,0,1,(13.0,0.1),True,capture_frame=1)
    d=c.step(ObjectRuntimeObservation(EgoTelemetry(1,0,0,0,0,yaw_rate_interval_s=.05,steering_is_actual=True),m))
    assert not d.used_fallback and len(d.history)==1
assert AVAILABLE_METHODS==('baseline','raw_matched','classical_kf','classical_rts')
"""
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_methods_a_b_and_c_do_not_import_osqp():
    code = """
import importlib.abc,sys
class DenyLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','torchvision','ultralytics','cv2','carla'}:
            raise ImportError('Forbidden formal-runtime dependency: '+fullname)
        if fullname.startswith(('leader_following.perception','leader_following.prediction','leader_following.evaluation.history_oracle')):
            raise ImportError('Forbidden formal-runtime module: '+fullname)
sys.meta_path.insert(0,DenyLegacy())
from pathlib import Path
from leader_following.config import load_benchmark
from leader_following.control.following import FollowingController
from leader_following.runtime import EgoTelemetry,ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement
from leader_following.estimation import rtsnet_history
config=load_benchmark(Path('configs/benchmark.toml'))
for method in ('baseline','classical_rts'):
    controller=FollowingController(config,method)
    for frame in range(3):
        t=frame*.05
        measurement=ObjectMeasurement(t,t,1,(13.0+frame*.1,.1),True,capture_frame=frame)
        observation=ObjectRuntimeObservation(EgoTelemetry(frame,t,0,0,0,yaw_rate_interval_s=.05,steering_is_actual=True),measurement)
        controller.step(observation)
try:
    FollowingController(config,'rtsnet_history')
except ValueError as exc:
    assert 'not qualified' in str(exc)
else:
    raise AssertionError('Method C must reject without its qualified smoother')
assert 'osqp' not in sys.modules
"""
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
