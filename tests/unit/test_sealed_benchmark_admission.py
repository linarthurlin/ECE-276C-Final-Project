"""Offline heldout admission; fixture artifacts are synthetic, never a real fit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from leader_following.config import file_digest
from leader_following.sim import qualification as q


ANCHOR_POINTS = [[-26.247846603393555, -84.4333267211914, 0.0], [-24.247846603393555, -84.4303207397461, 0.0], [-22.24785041809082, -84.42730712890625, 0.0], [-20.24785041809082, -84.4242935180664, 0.0], [-18.247854232788086, -84.42127990722656, 0.0], [-16.24785804748535, -84.41826629638672, 0.0], [-14.247858047485352, -84.41525268554688, 0.0], [-12.247861862182617, -84.41223907470703, 0.0], [-10.24786376953125, -84.40923309326172, 0.0], [-8.247865676879883, -84.40621948242188, 0.0], [-6.247867584228516, -84.40320587158203, 0.0], [-4.247869491577148, -84.40019226074219, 0.0], [-2.247873306274414, -84.39717864990234, 0.0], [-0.24787510931491852, -84.3941650390625, 0.0], [1.7521229982376099, -84.39115142822266, 0.0], [3.7521209716796875, -84.38813781738281, 0.0], [5.752118110656738, -84.3851318359375, 0.0], [7.7521162033081055, -84.38211822509766, 0.0], [9.752114295959473, -84.37910461425781, 0.0], [11.752111434936523, -84.37609100341797, 0.0], [13.75210952758789, -84.37307739257812, 0.0], [15.752107620239258, -84.37006378173828, 0.0], [17.752105712890625, -84.36705017089844, 0.0], [19.75210189819336, -84.36404418945312, 0.0], [21.750755310058594, -84.36097717285156, 0.0], [23.7337703704834, -84.34687042236328, 0.0], [25.716554641723633, -84.31359100341797, 0.0], [27.69892692565918, -84.2611312866211, 0.0], [29.680696487426758, -84.18950653076172, 0.0], [31.67612648010254, -84.1007308959961, 0.0], [33.70165252685547, -84.03022003173828, 0.0], [35.72801971435547, -83.99069213867188, 0.0], [37.754756927490234, -83.98218536376953, 0.0], [39.78138732910156, -84.00466918945312, 0.0], [41.7921142578125, -84.0526123046875, 0.0], [43.79239273071289, -84.10304260253906, 0.0], [45.7917594909668, -84.15345764160156, 0.0], [47.79112243652344, -84.20386505126953, 0.0], [49.790489196777344, -84.2542724609375, 0.0], [51.789852142333984, -84.30467987060547, 0.0], [53.789215087890625, -84.35509490966797, 0.0], [55.78858184814453, -84.40550231933594, 0.0], [57.62025451660156, -84.43161010742188, 0.0], [59.38297653198242, -84.37992858886719, 0.0], [61.14158248901367, -84.24896240234375, 0.0], [62.892513275146484, -84.03897094726562, 0.0], [64.63221740722656, -83.75039672851562, 0.0], [66.35717010498047, -83.3838119506836, 0.0], [68.06388092041016, -82.93995666503906, 0.0], [69.74888610839844, -82.41973114013672, 0.0], [71.40875244140625, -81.82421112060547, 0.0], [73.04014587402344, -81.1545639038086, 0.0], [74.6397476196289, -80.41218566894531, 0.0], [76.20431518554688, -79.59855651855469, 0.0], [77.73067474365234, -78.71533966064453, 0.0], [79.21573638916016, -77.7643051147461, 0.0], [80.656494140625, -76.74740600585938, 0.0], [82.05001831054688, -75.66669464111328, 0.0], [83.39348602294922, -74.52435302734375, 0.0], [84.6841812133789, -73.32270812988281, 0.0], [85.91947937011719, -72.0641860961914, 0.0], [87.09688568115234, -70.75133514404297, 0.0], [88.21400451660156, -69.3868179321289, 0.0], [89.26858520507812, -67.97341918945312, 0.0], [90.25847625732422, -66.51397705078125, 0.0], [91.18167877197266, -65.01145935058594, 0.0], [92.03632354736328, -63.468910217285156, 0.0], [92.8206787109375, -61.889469146728516, 0.0], [93.53314208984375, -60.27632141113281, 0.0], [94.17227935791016, -58.63274383544922, 0.0], [94.7367935180664, -56.962059020996094, 0.0], [95.22554779052734, -55.267662048339844, 0.0], [95.63754272460938, -53.55298614501953, 0.0], [95.97193908691406, -51.82150650024414, 0.0], [96.22807312011719, -50.07672882080078, 0.0], [96.40541076660156, -48.32218933105469, 0.0], [96.50360107421875, -46.56144714355469, 0.0], [96.52385711669922, -44.75149154663086, 0.0], [96.5179443359375, -42.75149917602539, 0.0], [96.51203918457031, -40.75151062011719, 0.0], [96.5061264038086, -38.75151824951172, 0.0], [96.5002212524414, -36.75152587890625, 0.0], [96.49430847167969, -34.75153350830078, 0.0], [96.48839569091797, -32.75154495239258, 0.0], [96.48249053955078, -30.751554489135742, 0.0], [96.47657775878906, -28.751562118530273, 0.0], [96.47067260742188, -26.751571655273438, 0.0], [96.46475982666016, -24.7515811920166, 0.0], [96.45885467529297, -22.751588821411133, 0.0], [96.45294189453125, -20.751598358154297, 0.0], [96.44703674316406, -18.75160789489746, 0.0]]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return {'path': path.as_posix(), 'sha256': file_digest(path)}


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(q, '_REPOSITORY_ROOT', tmp_path, raising=False)
    template = (Path(__file__).resolve().parents[2] / 'configs/benchmark.toml').read_text()
    train_config = tmp_path / 'fit/config.toml'
    train_config.parent.mkdir()
    train_config.write_text(template.replace('scored_frozen = true', 'scored_frozen = false'))
    runtime = tmp_path / 'scored.toml'
    runtime.write_text(train_config.read_text().replace('scored_frozen = false', 'scored_frozen = true'))
    weights = tmp_path / 'fit/rtsnet.pt'
    weights.write_bytes(b'synthetic non-loadable test weights')
    manifest = tmp_path / 'data/manifest.json'
    write(manifest, {'split': 'train'})
    raw = tmp_path / 'raw-summary.json'
    write(raw, {'status': 'PASS'})
    route_hash = hashlib.sha256(json.dumps(tuple(tuple(x) for x in ANCHOR_POINTS),
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    scenario = {'id': 'sealed-case', 'split': 'final_test', 'map': 'Town05',
        'route_id': 'Town05-0197b37e50f4', 'family_id': 'Town05-family-3aa99dadefe6',
        'route_sha256': route_hash, 'coordinates_carla_xyz': ANCHOR_POINTS,
        'leader_speed_schedule_kph': [[0., 7.2], [4., 17.28]],
        'acceptance_criteria': {'scoring_duration_s': 25., 'minimum_scoring_progress_m': 25.}}
    plan = tmp_path / 'sealed-plan.json'
    plan_data = {'sealed_anchor': {'route_id': scenario['route_id'],
        'family_id': scenario['family_id'], 'route_sha256': route_hash}, 'scenarios': [scenario]}
    plan_rec = write(plan, plan_data)
    sr = tmp_path / 'sealed-scenarios.json'
    scenario_data = {'config_sha256': file_digest(runtime), 'scenarios': [scenario],
        'sealed_plan_sha256': plan_rec['sha256'], 'final_test_measurements_read': False}
    sr_rec = write(sr, scenario_data)
    train = {'status': 'candidate_pending_root_fidelity_validation',
        'config_sha256': file_digest(train_config),
        'checkpoint': {'path': 'rtsnet.pt', 'sha256': file_digest(weights)},
        'training': {'max_training_rows': None, 'completed_epochs': 2, 'stop_reason': 'early_stopping'},
        'execution': {'optimizer_steps': 2},
        'physical_qualification': {'path': str(raw), 'sha256': file_digest(raw)},
        'manifests': [{'path': str(manifest), 'sha256': file_digest(manifest), 'split': 'train'}]}
    train_path = tmp_path / 'fit/receipt.json'
    train_rec = write(train_path, train)
    equivalence = {'kind': 'scored_freeze_only', 'all_other_fields_identical': True,
        'training_config_path': str(train_config), 'training_config_sha256': file_digest(train_config),
        'runtime_config_sha256': file_digest(runtime), 'administrative_changes': [
            {'path': 'experiment.scored_frozen', 'training_value': False, 'runtime_value': True}]}
    accepted = {'status': 'PASS', 'checks': {k: 'PASS' for k in
        ('fidelity', 'validation', 'provenance', 'runtime_latency')},
        'checkpoint_sha256': file_digest(weights), 'config_sha256': file_digest(runtime),
        'training_receipt_sha256': train_rec['sha256'],
        'training_config_sha256': file_digest(train_config),
        'training_config_path': str(train_config), 'configuration_equivalence': equivalence,
        'model_source_sha256': file_digest(Path(q.__file__).resolve().parents[1] / 'models/rtsnet.py'),
        'final_test_read': False}
    accepted_path = tmp_path / 'accepted.json'
    accepted_rec = write(accepted_path, accepted)
    frozen = {'status': 'FROZEN_QA_PASS_READY_FOR_FORMAL_TRAINING',
        'scope': 'Formal Round2 dataset, no additional pilot fits', 'fit': 'fit',
        'config': 'fit/config.toml', 'config_sha256': file_digest(train_config),
        'raw_summary': str(raw), 'raw_summary_sha256': file_digest(raw),
        'full_causal_trajectories': True,
        'scored_runtime_config': {'path': 'scored.toml', 'sha256': file_digest(runtime)},
        'manifest_hashes': {'data/manifest.json': file_digest(manifest)},
        'sealed_test_plan': plan_rec, 'sealed_scenario_roster': sr_rec}
    freeze_path = tmp_path / 'prepared.json'
    freeze_rec = write(freeze_path, frozen)
    auth = {'schema_version': 1, 'scope': 'formal_sealed_benchmark', 'path_base': 'project_root',
        'runtime_config': {'path': 'scored.toml', 'sha256': file_digest(runtime)},
        'checkpoint': {'path': 'fit/rtsnet.pt', 'sha256': file_digest(weights)},
        'checkpoint_receipt': accepted_rec, 'training_receipt': train_rec,
        'dataset_freeze': freeze_rec, 'sealed_test_plan': plan_rec, 'sealed_scenario_roster': sr_rec}
    # Authorization references use explicit Project-relative paths only.
    for rec in auth.values():
        if isinstance(rec, dict) and 'path' in rec:
            rec['path'] = Path(rec['path']).relative_to(tmp_path).as_posix() if Path(rec['path']).is_absolute() else rec['path']
    for key in ('sealed_test_plan', 'sealed_scenario_roster'):
        frozen[key] = deepcopy(auth[key])
    auth['dataset_freeze'] = {'path': 'prepared.json', 'sha256': write(freeze_path, frozen)['sha256']}
    auth_path = tmp_path / 'authorization.json'
    write(auth_path, auth)
    return {'root': tmp_path, 'auth': auth, 'auth_path': auth_path, 'runtime': runtime,
        'scenario_path': sr, 'scenario_data': scenario_data, 'plan_data': plan_data,
        'train': train, 'accepted': accepted, 'frozen': frozen}


def invoke(b, method='baseline', **kwargs):
    return q.load_sealed_test_scenario(b['auth_path'], b['scenario_path'], 'sealed-case',
        b['runtime'], method=method, **kwargs)


def refresh(b, key, payload):
    path = b['root'] / b['auth'][key]['path']
    b['auth'][key]['sha256'] = write(path, payload)['sha256']
    write(b['auth_path'], b['auth'])


def test_valid_formal_authorization_without_neural_loading(bundle):
    scenario, proof = invoke(bundle)
    assert scenario['split'] == proof['scope'] == 'final_test'
    assert proof['authorization_sha256'] == file_digest(bundle['auth_path'])


@pytest.mark.parametrize('method', ['baseline', 'classical_rts', 'rtsnet_history'])
def test_all_paired_arms_share_authorization(bundle, method):
    flags = {'checkpoint': bundle['root'] / 'fit/rtsnet.pt',
             'checkpoint_receipt': bundle['root'] / 'accepted.json'} if method == 'rtsnet_history' else {}
    assert invoke(bundle, method, **flags)[0]['map'] == 'Town05'


def test_development_guard_still_rejects_final_test(bundle):
    with pytest.raises(ValueError, match='Only isolated development'):
        q.load_development_scenario(bundle['scenario_path'], 'sealed-case', file_digest(bundle['runtime']))


@pytest.mark.parametrize('flag', ['false', 'missing'])
def test_requires_explicit_true_scoring_freeze(bundle, flag):
    t = bundle['runtime'].read_text()
    bundle['runtime'].write_text(t.replace('scored_frozen = true',
        'scored_frozen = false' if flag == 'false' else ''))
    bundle['auth']['runtime_config']['sha256'] = file_digest(bundle['runtime'])
    write(bundle['auth_path'], bundle['auth'])
    with pytest.raises(ValueError, match='scored_frozen=true'):
        invoke(bundle)


@pytest.mark.parametrize('record', ['checkpoint', 'checkpoint_receipt', 'training_receipt',
    'dataset_freeze', 'sealed_test_plan', 'sealed_scenario_roster', 'runtime_config'])
def test_stale_artifact_hash_rejected(bundle, record):
    bundle['auth'][record]['sha256'] = '0' * 64
    write(bundle['auth_path'], bundle['auth'])
    with pytest.raises(ValueError):
        invoke(bundle)


@pytest.mark.parametrize('field,value', [('status', 'PASS'), ('scope', 'pilot')])
def test_pilot_freeze_cannot_admit_final_test(bundle, field, value):
    bundle['frozen'][field] = value
    refresh(bundle, 'dataset_freeze', bundle['frozen'])
    with pytest.raises(ValueError):
        invoke(bundle)


@pytest.mark.parametrize('field,value', [('map', 'Town04'), ('split', 'development'),
    ('controller', {}), ('sensor', {}), ('history', {}), ('limits', {}), ('vehicle', {}),
    ('acceptance_criteria', {'minimum_clearance_m': 0.})])
def test_unapproved_scenario_or_component_override_rejected(bundle, field, value):
    bundle['scenario_data']['scenarios'][0][field] = value
    refresh(bundle, 'sealed_scenario_roster', bundle['scenario_data'])
    bundle['frozen']['sealed_scenario_roster'] = deepcopy(bundle['auth']['sealed_scenario_roster'])
    refresh(bundle, 'dataset_freeze', bundle['frozen'])
    with pytest.raises(ValueError):
        invoke(bundle)


def test_neural_flags_must_match_authorization(bundle):
    with pytest.raises(ValueError):
        invoke(bundle, 'rtsnet_history', checkpoint=bundle['root'] / 'wrong.pt',
               checkpoint_receipt=bundle['root'] / 'accepted.json')


def test_absolute_authorization_path_reference_rejected(bundle):
    bundle['auth']['checkpoint']['path'] = str(bundle['root'] / 'fit/rtsnet.pt')
    write(bundle['auth_path'], bundle['auth'])
    with pytest.raises(ValueError):
        invoke(bundle)


def test_manifest_digest_cannot_change(bundle):
    bundle['frozen']['manifest_hashes']['data/manifest.json'] = '0' * 64
    refresh(bundle, 'dataset_freeze', bundle['frozen'])
    with pytest.raises(ValueError):
        invoke(bundle)


def test_run_validates_sealed_authorization_before_native_preflight(bundle, monkeypatch):
    seen = []
    original = q.load_sealed_test_scenario

    def verify(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append(result[1]['scope'])
        return result

    def native_boundary(*args):
        assert seen == ['final_test']
        raise RuntimeError('offline native boundary reached')

    monkeypatch.setattr(q, 'load_sealed_test_scenario', verify)
    monkeypatch.setattr(q, 'verify_offscreen_smoke', native_boundary)
    with pytest.raises(RuntimeError, match='offline native boundary'):
        q.run(bundle['runtime'], 'baseline', bundle['root'] / 'never-created',
            scenario_path=bundle['scenario_path'], scenario_id='sealed-case',
            sealed_test_authorization=bundle['auth_path'])
    assert not (bundle['root'] / 'never-created').exists()


def test_sealed_run_cannot_override_frozen_sensor_seed(bundle):
    with pytest.raises(ValueError):
        q.run(bundle['runtime'], 'baseline', bundle['root'] / 'never-created',
            scenario_path=bundle['scenario_path'], scenario_id='sealed-case',
            sealed_test_authorization=bundle['auth_path'], sensor_seed_override=999999)


def test_sealed_run_cannot_disable_collision_sensors(bundle):
    with pytest.raises(ValueError):
        q.run(bundle['runtime'], 'baseline', bundle['root'] / 'never-created',
            scenario_path=bundle['scenario_path'], scenario_id='sealed-case',
            sealed_test_authorization=bundle['auth_path'],
            frames=30, diagnostic_no_collision_sensor=True)


@pytest.mark.parametrize('check', ['fidelity', 'validation', 'provenance', 'runtime_latency'])
def test_every_checkpoint_gate_required(bundle, check):
    del bundle['accepted']['checks'][check]
    refresh(bundle, 'checkpoint_receipt', bundle['accepted'])
    with pytest.raises(ValueError, match='four post-fit'):
        invoke(bundle)


def test_raw_summary_change_invalidates_closed_fit(bundle):
    (bundle['root'] / 'raw-summary.json').write_text('changed')
    with pytest.raises(ValueError):
        invoke(bundle)


def test_stale_model_source_in_accepted_receipt_rejected(bundle):
    bundle['accepted']['model_source_sha256'] = '0' * 64
    refresh(bundle, 'checkpoint_receipt', bundle['accepted'])
    with pytest.raises(ValueError):
        invoke(bundle)


def test_nonadministrative_runtime_config_change_rejected(bundle):
    bundle['runtime'].write_text(bundle['runtime'].read_text().replace('speed_max_mps = 30.0', 'speed_max_mps = 29.0'))
    bundle['auth']['runtime_config']['sha256'] = file_digest(bundle['runtime'])
    bundle['accepted']['config_sha256'] = file_digest(bundle['runtime'])
    bundle['accepted']['configuration_equivalence']['runtime_config_sha256'] = file_digest(bundle['runtime'])
    refresh(bundle, 'checkpoint_receipt', bundle['accepted'])
    with pytest.raises(ValueError):
        invoke(bundle)


@pytest.mark.parametrize('component', ['controller', 'sensor'])
def test_override_guard_after_consistent_prefrozen_plan_chain(bundle, component):
    # Keep every plan/roster/freeze authorization binding consistent so rejection
    # must come from the component guard, rather than an earlier hash/equality gate.
    bundle['plan_data']['scenarios'][0][component] = {'forbidden': True}
    refresh(bundle, 'sealed_test_plan', bundle['plan_data'])
    bundle['scenario_data']['scenarios'] = deepcopy(bundle['plan_data']['scenarios'])
    bundle['scenario_data']['sealed_plan_sha256'] = bundle['auth']['sealed_test_plan']['sha256']
    refresh(bundle, 'sealed_scenario_roster', bundle['scenario_data'])
    for key in ('sealed_test_plan', 'sealed_scenario_roster'):
        bundle['frozen'][key] = deepcopy(bundle['auth'][key])
    refresh(bundle, 'dataset_freeze', bundle['frozen'])
    with pytest.raises(ValueError, match='Sealed scenario cannot override shared method components'):
        invoke(bundle)
