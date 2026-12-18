from src.monitoring.closed_loop import _f1_alert


def test_alert_only_for_a_drop_beyond_the_configured_threshold():
    kwargs = {"turns": 10, "validation_f1": 0.8, "f1_drop": 0.1}
    assert _f1_alert(0.69, **kwargs) == "performance alert (F1 0.69 vs validation 0.80)"
    assert _f1_alert(0.7, **kwargs) == ""
    assert _f1_alert(0.81, **kwargs) == ""


def test_no_alert_without_labeled_turns_or_validation_f1():
    assert _f1_alert(0.0, turns=0, validation_f1=0.8, f1_drop=0.1) == ""
    assert _f1_alert(0.0, turns=10, validation_f1=None, f1_drop=0.1) == ""
