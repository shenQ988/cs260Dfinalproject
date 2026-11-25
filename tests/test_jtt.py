import torch
import torch.nn.functional as F

from jtt import weighted_cross_entropy


def test_weighted_cross_entropy_matches_manual_calculation():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    targets = torch.tensor([0, 0])
    is_error = torch.tensor([False, True])
    losses = F.cross_entropy(logits, targets, reduction="none")
    expected = (losses[0] + 5 * losses[1]) / 6
    actual = weighted_cross_entropy(logits, targets, is_error, 5.0)
    torch.testing.assert_close(actual, expected)


def test_weight_one_matches_standard_cross_entropy():
    logits = torch.tensor([[1.5, -0.5], [-0.5, 1.5]])
    targets = torch.tensor([0, 1])
    is_error = torch.tensor([True, False])
    actual = weighted_cross_entropy(logits, targets, is_error, 1.0)
    expected = F.cross_entropy(logits, targets)
    torch.testing.assert_close(actual, expected)

