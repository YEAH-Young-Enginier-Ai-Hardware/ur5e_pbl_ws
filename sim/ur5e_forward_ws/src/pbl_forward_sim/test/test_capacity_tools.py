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
