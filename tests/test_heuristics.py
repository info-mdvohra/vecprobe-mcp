from vecprobe.heuristics import (
    analyze_chunk_health,
    analyze_score_spread,
    distance_to_score,
)


def test_distance_to_score():
    assert distance_to_score(0.0, "cosine") == 1.0
    assert distance_to_score(0.25, "cosine") == 0.75
    assert distance_to_score(-0.9, "ip") == 0.9
    assert distance_to_score(0.0, "l2") == 1.0
    assert distance_to_score(1.0, "l2") == 0.5


def test_chunk_health_flags():
    seen: set[str] = set()
    clean = "This is a well-formed paragraph that starts cleanly and ends properly."
    assert analyze_chunk_health(clean, seen) == []
    # Duplicate detection
    assert "duplicate_text" in analyze_chunk_health(clean, seen)

    assert "too_short" in analyze_chunk_health("Tiny.", seen)

    mid = "started mid-sentence and also cuts off without punctuation right here"
    flags = analyze_chunk_health(mid, seen)
    assert "mid_sentence_start" in flags
    assert "mid_sentence_end" in flags

    orphan_table = "| col1 | col2 |\n| val1 | val2 |\n| val3 | val4 |"
    assert "orphaned_markdown_table" in analyze_chunk_health(orphan_table, seen)


def test_score_spread_flat_curve():
    diag = analyze_score_spread([0.81, 0.805, 0.801, 0.80], "cosine")
    assert diag.flat_curve is True
    assert diag.warning is not None

    healthy = analyze_score_spread([0.92, 0.75, 0.61], "cosine")
    assert healthy.flat_curve is False
    assert healthy.warning is None
