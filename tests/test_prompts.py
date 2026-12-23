from irorag.index import Example
from irorag.prompts import classification, explanation
from irorag.tasks import EMOTION, IRONY


def test_zero_shot_has_no_examples():
    system, user = classification(IRONY, "@user nice weather")
    assert '"not ironic", "ironic"' in system["content"]
    assert user["content"] == "Tweet: nice weather\nLabel:"


def test_most_similar_example_is_last_and_query_closes_the_prompt():
    examples = [Example("vicino", 1, 0.9), Example("lontano", 0, 0.2)]
    content = classification(IRONY, "domanda", examples)[1]["content"]
    assert content.index("lontano") < content.index("vicino") < content.index("domanda")
    assert "Tweet: vicino\nLabel: ironic" in content
    assert content.endswith("Tweet: domanda\nLabel:")


def test_explanation_numbers_examples_from_the_most_similar():
    examples = [Example("vicino", 3, 0.9), Example("lontano", 1, 0.2)]
    system, user = explanation(EMOTION, "domanda", 3, examples)
    assert "Italian" in system["content"]
    assert "[1] Tweet: vicino\nLabel: sadness" in user["content"]
    assert user["content"].endswith("Assigned label: sadness")
