"""Regression checks for timing and tie-break statistics on recorded plans."""
import importlib.util
import json
from pathlib import Path

module = Path(__file__).resolve().parents[3]/'tools/route_report.py'
spec = importlib.util.spec_from_file_location('route_report', module)
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


def action(t, text):
    return f'[capacity_pick-8] [INFO] [{t:.9f}] [pbl_capacity_sim]: {text}\n'


def test_contact_review_checks_part_identity_and_time():
    import runpy
    classify = runpy.run_path(str(module.with_name('contact_review.py')))['classify']
    pad = 'ag95_right_finger_pad'
    events = [(99, 'attached B1', 'B1'), (199, 'released B1', 'B1')]
    samples = dict(samples=500, contacts=[
        (pad, 'B1', 90, 212, .5, 200), ('B1', 'C1', 199, 500, .3, 333),
        (pad, 'C1', 100, 104, .1, 5), (pad, 'B1', 365, 367, .1, 2),
        ('table_plus_deck', pad, 375, 376, .2, 3)])
    result, rows = classify(samples, 500, events, {'B1', 'C1'}, [dict(name='B1', on='C1')])
    assert result == dict(samples=500, grasp=1, support=1, unexpected=3)
    assert [row['kind'] for row in rows] == ['grasp', 'support']+['unexpected']*3


def test_grasp_uses_physical_jaw_interval_and_keeps_knuckle_contacts():
    import runpy
    classify = runpy.run_path(str(module.with_name('contact_review.py')))['classify']
    events = [(99, 'attached C4', 'C4'), (199, 'released C4', 'C4')]
    samples = dict(samples=250, jaw_moves=[[35, 95, .1, .93], [190, 249, .93, .1]], contacts=[
        ('ag95_left_finger_pad', 'C4', 46, 185, .5, 250),
        ('ag95_left_finger_pad', 'C4', 22, 26, .2, 5),
        ('ag95_right_inner_knuckle', 'C4', 100, 110, .1, 11)])
    result, rows = classify(samples, 250, events, {'C4'}, [])
    assert [row['kind'] for row in rows] == ['grasp', 'unexpected', 'unexpected']
    assert result['unexpected'] == 2


def test_future_support_is_not_allowed_before_final_pick():
    import runpy
    classify = runpy.run_path(str(module.with_name('contact_review.py')))['classify']
    events = [(99, 'attached C1', 'C1'), (199, 'released C1', 'C1'),
              (399, 'attached C1', 'C1'), (499, 'released C1', 'C1')]
    samples = dict(samples=600, contacts=[
        ('ag95_right_finger_pad', 'C1', 90, 202, .3, 170),
        ('B1', 'C1', 100, 105, .3, 33),
        ('ag95_right_finger_pad', 'C1', 390, 486, .2, 90),
        ('B1', 'C1', 490, 600, .3, 330)])
    _, rows = classify(samples, 600, events, {'B1', 'C1'}, [dict(name='C1', on='B1')])
    assert [row['kind'] for row in rows] == ['grasp', 'unexpected', 'grasp', 'support']


def test_grasp_intervals_require_matching_commands_and_releases():
    import pytest
    import runpy
    intervals = runpy.run_path(str(module.with_name('contact_review.py')))['grasp_intervals']
    commands = [[12, 72, .2, .93], [210, 270, .93, .2]]
    events = [(69, 'attached B1', 'B1'), (245, 'released B1', 'B1')]
    assert list(intervals(events, commands)) == [(12, 270, 'B1', 246)]
    with pytest.raises(ValueError, match='jaw commands'):
        list(intervals(events, []))
    with pytest.raises(ValueError, match='release'):
        list(intervals(events[1:], commands))
    with pytest.raises(ValueError, match='Incomplete'):
        list(intervals(events[:1], commands))


def log(t, ms, accepted, *, area='pallet', picked=0):
    trials = [dict(xy=[x, .45], rank=i, ms=10, score=1., carry=5.+i, lower=1., wrist=13.,
                   excess=12., travel=155.+i*6) for i, x in enumerate((.3, .5))]
    if not accepted:
        trials = [dict(reject='preview carry: straight path would take 24 s')]
    return action(t, 'ROUTE '+json.dumps(dict(code='B1', ms=ms, area=area, budget_hit=False,
                                              selected=picked if accepted else None, trials=trials)))


def test_window_includes_fallback_wait():
    lines = log(1.3, 300, False)+log(2.1, 690, True)
    row = rr.report(lines)
    assert row['searches'] == 2 and row['transfers'] == 1
    assert row['longest_search_ms'] == 1100 and row['with_fallback'] == 1
    assert row['rejected'] == 1 and row['slowest_rejected_s'] == 24
    assert row['unable'] == row['budget_hits'] == 0


def test_planning_joint_instead_of_cartesian_is_a_separate_event():
    lines = action(1., 'forward inspection: Cartesian timestamps do not increase, planning a joint path')
    lines += action(1.1, 'JOINT_PLAN 0.102 s forward inspection')
    lines += action(2., 'return: incomplete straight motion, planning a joint path')
    row = rr.report(lines + log(4., 200, True))
    assert row['joint_fallbacks'] == 2 and row['timestamp_fallbacks'] == 1
    assert row['joint_plans'] == 1 and row['joint_max_s'] == .102
    assert row['joint_replans'] == row['unable'] == row['with_fallback'] == 0


def test_unrelated_objects_with_same_catalogue_code():
    lines = log(1., 300, False)+action(1.1, 'putting it back')+log(2., 100, True)
    row = rr.report(lines)
    assert row['transfers'] == 2 and row['unable'] == 1
    assert row['longest_search_ms'] == 300
    assert row['average_search_ms'] == 200


def test_radius_excludes_buffers_and_invalid_paths():
    lines = log(1., 400, True, picked=1)+log(2., 500, True)+log(3., 300, True, area='F')
    row = rr.report(lines+log(6., 230, False))
    assert row['distance_choices'] == 2 and row['farthest_selected'] == 1
    assert row['farther_extra_joint_deg'] == 6 and row['farther_extra_move_s'] == 1


def test_camera_wait_and_grasp_limits_are_distinct_from_searches():
    row = rr.report(action(10., 'HELD_CAMERA 2.5 s B1') + action(12., 'GRASP_LIMIT C1'))
    assert row['held_s'] == 2.5 and row['grasp_limits'] == 1
    assert row['transfers'] == row['budget_hits'] == row['longest_search_ms'] == 0


def test_record_status_excludes_objects_in_the_buffer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(module.parent))
    from capacity_status import read_status
    (tmp_path/'metadata.json').write_text('{"limit": 7}')
    log_lines = ('feed: 6 objects on the table, 1 waiting\n'
                 +action(10., 'placed C2 (F) in the F buffer at (0.392, 0.062) in 27 s')
                 +action(20., 'placed B2 (N) in the pallet at (0.370, 0.460) in 30 s')
                 +'feed: B4 put on the table at (0.55, 0.18), 0 still waiting\n')
    (tmp_path/'run.log').write_text(log_lines+'[pbl_capacity_sim]: ROUTE {"code":')
    counters = read_status(tmp_path)
    assert (counters['arrived'], counters['loaded'], counters['buffered']) == (7, 1, 1)
    (tmp_path/'run.log').write_text(
        log_lines+action(40., 'loaded C2 (F) from the F buffer onto the pallet at (0.402, 0.34, layer 3) in 23 s'))
    counters = read_status(tmp_path)
    assert (counters['loaded'], counters['buffered']) == (2, 0)


def test_status_uses_logged_initial_batch_even_during_audit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(module.parent))
    from capacity_status import read_status
    (tmp_path/'metadata.json').write_text('{"limit": 30}')
    (tmp_path/'run.log').write_text('feed: 4 objects on the table, 26 waiting\n'
                                    'feed: B4 put on the table at (0.6, 0.1), 25 still waiting\n'
                                    'CAPACITY_FINISHED\n')
    (tmp_path/'review').mkdir()
    (tmp_path/'review/summary.json').write_text('{"on_pallet":')
    counters = read_status(tmp_path)
    assert counters['arrived'] == 5 and not counters['complete']
    assert '검증 결과 대기' in counters['stage']


def test_status_separates_camera_from_planning_and_links_review(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(module.parent))
    from capacity_status import main
    (tmp_path/'metadata.json').write_text('{"limit": 7}')
    (tmp_path/'run.log').write_text(log(1., 300, True)+action(3., 'HELD_CAMERA 2.5 s B4')
                                   +action(4., 'JOINT_PLAN 0.121 s return to scan'))
    out = tmp_path/'review'
    out.mkdir()
    (out/'summary.json').write_text('{"arrived": 6, "on_pallet": 3, "errors": []}')
    (out/'index.html').write_text('<html lang="ko"></html>')
    monkeypatch.setattr('sys.argv', ['capacity_status.py', str(tmp_path)])
    main()
    output = capsys.readouterr().out
    assert '공급 6/7개' in output and '평균 0.30초' in output
    assert '경로 계획 최장 0.12초' in output and '정면 2.5초 (1장)' in output
    assert str(out/'index.html') in output


def test_static_support_checks_four_offsets_without_moving_the_stack(monkeypatch):
    import numpy as np
    monkeypatch.syspath_prepend(str(module.parent))
    from support_offsets import sensitivity
    foot = np.array([[0., 0.], [20., 0.], [20., 20.], [0., 20.]], np.float32)
    rows = [dict(name='A', on='deck', support_pct=100.), dict(name='B', on='A', support_pct=90.)]
    lower = foot + np.array([2., 0.], np.float32)
    faces = {'A': (lower, lower), 'B': (foot, foot)}
    before = foot.copy()
    results = sensitivity(rows, faces)
    assert len(results) == 1
    row = results[0]
    assert row['observed_pct'] == 90. and row['lowest_pct'] == 75.
    assert row['direction'] == 'x_minus'
    assert row['y_minus'] == row['y_plus'] == 76.5
    assert row['x_plus'] == 95. and np.array_equal(foot, before)
    assert not sensitivity(rows[:1], faces)


def test_raw_and_archived_pose_records_have_identical_samples(tmp_path):
    import runpy
    import numpy as np
    import pytest
    read = runpy.run_path(str(module.with_name('scene_trace.py')))['load_scene']
    q = (np.arange(6*13).reshape(6, 13)/1000.).astype('<f4')
    arm = np.column_stack((np.arange(len(q))*.01, q[:, :6]))
    with pytest.raises(FileNotFoundError, match='missing scene trace'):
        read(tmp_path, arm)
    np.savez_compressed(tmp_path/'arm.scene.npz', qpos=np.asfortranarray(q))
    archive = read(tmp_path, arm, nq=q.shape[1])
    assert archive.flags.c_contiguous and archive.tobytes() == q.tobytes()
    np.save(tmp_path/'arm.scene.npy', q, allow_pickle=False)
    assert read(tmp_path, arm).tobytes() == archive.tobytes()
    with pytest.raises(ValueError, match='inconsistent'):
        read(tmp_path, arm, nq=q.shape[1]+1)
    for column in (0, 4):
        bad = arm.copy()
        bad[1, column] += .001
        with pytest.raises(ValueError, match='inconsistent'):
            read(tmp_path, bad)


def test_invalid_scene_is_not_hidden_by_archive(tmp_path):
    import runpy
    import numpy as np
    import pytest
    read = runpy.run_path(str(module.with_name('scene_trace.py')))['load_scene']
    arm = np.zeros((2, 7))
    arm[1, 0] = .01
    q = np.zeros((2, 13), dtype='<f4')
    np.savez_compressed(tmp_path/'arm.scene.npz', qpos=q)
    q[0, -1] = np.nan
    np.save(tmp_path/'arm.scene.npy', q, allow_pickle=False)
    with pytest.raises(ValueError, match='inconsistent'):
        read(tmp_path, arm)
