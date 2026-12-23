from irorag.llm import batches


def test_batches_respect_the_token_budget_and_keep_everyone():
    lengths = [300, 90, 310, 100, 95, 305]
    groups = batches(lengths, max_tokens=640)
    assert sorted(i for group in groups for i in group) == list(range(6))
    assert all(max(lengths[i] for i in g) * len(g) <= 640 for g in groups)
    assert groups[0] == [1, 4, 3]


def test_a_prompt_over_the_budget_goes_alone():
    assert batches([5000, 10], max_tokens=640) == [[1], [0]]


def test_no_prompts_no_batches():
    assert batches([], max_tokens=640) == []
