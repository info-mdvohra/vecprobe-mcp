from vecprobe.cli import evaluate_gate


def test_evaluate_gate():
    passed, msgs = evaluate_gate(0.85, 0.90, 0.80, 0.85)
    assert passed is True
    assert msgs == []

    passed, msgs = evaluate_gate(0.70, 0.80, 0.80, 0.85)
    assert passed is False
    assert len(msgs) == 2
