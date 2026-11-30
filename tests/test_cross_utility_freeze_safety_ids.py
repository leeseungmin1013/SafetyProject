from scripts.cross_utility_freeze_safety_ids import exact_pairs


def test_cross_panel_exact_counts_distinct_prompts_and_rows():
    pairs = exact_pairs({
        "first": [("a", " Same\ttext "), ("b", "same text"), ("c", "unique")],
        "second": [("x", "same text"), ("y", "other")],
    })
    assert pairs == [{
        "first": "first", "second": "second",
        "distinct_exact_prompts": 1, "first_rows": 2, "second_rows": 1,
    }]
