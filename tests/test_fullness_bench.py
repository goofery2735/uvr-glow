"""The fullness harness measures the chain, so the chain's own contract is what
it has to keep measuring.

These are the two claims the app is built on, as directions rather than as magic
numbers: the glue stage puts body back (fullness up, at some cost in bleed), and
the sweep takes vocal out (bleedless up, at some cost in fullness). If a change
reverses either one, the harness has stopped describing the app.
"""
import bench_fullness


def _row(rows, label):
    for name, scores in rows:
        assert name != label or True
    for name, scores in rows:
        if name == label:
            return scores
    raise AssertionError(f"no row named {label!r} in {[n for n, _ in rows]}")


def test_the_harness_reports_the_scores_the_meter_calls_for():
    rows = bench_fullness.run_synthetic(only="blend only")
    assert len(rows) == 1
    scores = rows[0][1]
    assert set(scores) >= {"fullness", "bleedless", "level_db"}
    assert 0.0 < scores["fullness"] <= 100.0
    assert 0.0 < scores["bleedless"] <= 100.0


def test_the_glue_stage_puts_body_back_and_the_sweep_takes_vocal_out():
    blend = _row(bench_fullness.run_synthetic(only="blend only"), "blend only")
    glue = _row(bench_fullness.run_synthetic(only="gated glue"), "gated glue")
    sweep = _row(bench_fullness.run_synthetic(only="sweep only"), "sweep only")

    # glue: more content back, and it is allowed to cost a little bleed
    assert glue["fullness"] > blend["fullness"]
    # the sweep: less vocal left, and it costs body to get it
    assert sweep["bleedless"] > blend["bleedless"]
    assert sweep["fullness"] < blend["fullness"]


def test_the_gated_fold_buys_more_fullness_per_point_of_bleed_than_the_full_fold():
    """The gated fold folds nearly as much body back, and it does not hand the
    voice over to do it."""
    blend = _row(bench_fullness.run_synthetic(only="blend only"), "blend only")
    gated = _row(bench_fullness.run_synthetic(only="gated glue"), "gated glue")
    full = _row(bench_fullness.run_synthetic(only="full-band glue"), "full-band glue")

    gated_value = (gated["fullness"] - blend["fullness"]) / max(
        blend["bleedless"] - gated["bleedless"], 1e-6
    )
    full_value = (full["fullness"] - blend["fullness"]) / max(
        blend["bleedless"] - full["bleedless"], 1e-6
    )
    assert gated_value > full_value, (gated, full)


def test_the_fill_buys_body_and_pays_for_it_in_bleed():
    """Not a flaw, the trade the whole app is built on, and it has to stay
    visible: under a hard mask the fill gives back real body and real vocal."""
    bare = _row(bench_fullness.run_synthetic(only="sweep, clean preset"), "sweep, clean preset")
    filled = _row(bench_fullness.run_synthetic(only="fill, clean preset"), "fill, clean preset")
    assert filled["fullness"] > bare["fullness"]
    assert filled["bleedless"] < bare["bleedless"]
