from scripts.cross_utility_freeze_dataset_ids import mask_weather


def test_weather_masks_count_evaluation_rows_and_exclude_train_collisions():
    train = [
        {"id": "a", "query": "Is it cold?", "mr": "[TEMP 1]", "response": "cold"},
        {"id": "b", "query": " Is it cold? ", "mr": "[temp 1]", "response": "cold"},
        {"id": "c", "query": "Warm?", "mr": "[TEMP 2]", "response": "warm"},
        {"id": "d", "query": "Warm?", "mr": "[TEMP 2]", "response": "warm"},
        {"id": "e", "query": "Other?", "mr": "[TEMP 3]", "response": "other"},
    ]
    dev = [{"id": "v", "query": "Is it cold?", "mr": "[TEMP 1]", "response": "cold"}]
    test = [
        {"id": "t1", "query": "Warm?", "mr": "[TEMP 2]", "response": "warm"},
        {"id": "t2", "query": "Different question", "mr": "[TEMP 3]", "response": "new"},
        {"id": "t3", "query": "New?", "mr": "[TEMP 4]", "response": "new"},
    ]
    result = mask_weather(train, dev, test)
    assert result["train_keep"] == ["e"]
    assert set(result["train_exclude"]) == {"a", "b", "c", "d"}
    assert result["dev_clean"] == []
    assert result["test_clean"] == ["t2", "t3"]
    assert result["test_unique_mr"] == ["t3"]
    assert result["overlap_counts"]["test_rows_sharing_train_query_mr"] == 1
    assert result["overlap_counts"]["train_rows_sharing_test_query_mr"] == 2
