from src.multicolor_mnist import MultiColorMNIST, group_counts


def test_dataset_shape_and_metadata():
    dataset = MultiColorMNIST("data", "train", 0.01, 0.05, 4)
    sample = dataset[0]
    assert sample["image"].shape == (3, 28, 28)
    assert sample["image"].min() >= 0
    assert sample["image"].max() <= 1
    assert 0 <= sample["target"].item() <= 9
    assert 0 <= sample["group"].item() <= 3
    assert sample["index"].item() == 0


def test_expected_training_group_counts():
    dataset = MultiColorMNIST("data", "train", 0.01, 0.05, 4)
    assert group_counts(dataset) == {"AA": 56430, "AC": 2972, "CA": 573, "CC": 25}

