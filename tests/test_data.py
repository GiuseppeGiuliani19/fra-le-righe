from irorag import data
from irorag.data import Split, clean, prepare_train, remove_giveaways
from irorag.tasks import IRONY


def test_remove_giveaways_only_touches_the_three_hashtags():
    assert remove_giveaways("Love Mondays #Sarcasm #work #NOT") == "Love Mondays #work"
    assert remove_giveaways("#nothing is #ironyfree, not even irony") == (
        "#nothing is #ironyfree, not even irony"
    )
    assert remove_giveaways("great#not#bad") == "great #bad"


def test_clean_drops_mentions_and_links_but_keeps_emoji_and_hashtags():
    assert clean("@user  so &amp; so 😒 #monday http://t.co/x") == "so & so 😒 #monday"


def test_prepare_train_drops_corrupted_duplicated_and_held_out_tweets():
    train = Split(
        ["Good day!", "good day", "seen in test @user", "bad 3030\t0\tother tweet", "😒", "😂"],
        [0, 1, 1, 0, 1, 0],
    )
    result = prepare_train(train, [Split(["Seen in TEST"], [1])])
    assert result == Split(["Good day!", "😒", "😂"], [0, 1, 0])


def test_load_keeps_train_apart_from_val_and_test(tmp_path, monkeypatch):
    files = {
        "train": Split(["solo train", "anche in val", "anche in test"], [0, 0, 1]),
        "val": Split(["anche in val"], [0]),
        "test": Split(["anche in test #irony"], [1]),
    }
    monkeypatch.setattr(data, "download", lambda task, folder: None)
    monkeypatch.setattr(data, "read_split", lambda task, name, folder: files[name])
    splits = data.load(IRONY, tmp_path)
    assert splits["train"].texts == ["solo train"]
    assert splits["test"].texts == ["anche in test"]
    assert splits["test_raw"].texts == ["anche in test #irony"]
