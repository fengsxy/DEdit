import math

import torch

from dedit.tests.dflash_test_loader import load_dflash_module

dflash = load_dflash_module()
OnlineDFlashModel = dflash.OnlineDFlashModel
build_l1_token_mask = dflash.build_l1_token_mask
combine_ce_and_l1 = dflash.combine_ce_and_l1
gather_causal_teacher_hidden = dflash.gather_causal_teacher_hidden
probability_l1_per_token = dflash.probability_l1_per_token


class CountingLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        return super().forward(inputs)


def test_teacher_hidden_uses_causal_label_minus_one_shift():
    hidden = torch.arange(5, dtype=torch.float32).view(1, 5, 1)
    labels = torch.tensor([[[1, 2, 4]]])

    gathered = gather_causal_teacher_hidden(hidden, labels)

    assert gathered.shape == (1, 1, 3, 1)
    assert gathered.flatten().tolist() == [0.0, 1.0, 3.0]


def test_probability_l1_is_full_l1_not_half_tv():
    teacher_prob = torch.tensor([[0.8, 0.2]], dtype=torch.float64)
    student_prob = torch.tensor([[0.5, 0.5]], dtype=torch.float64)

    actual = probability_l1_per_token(student_prob.log(), teacher_prob.log())
    full_l1 = (teacher_prob - student_prob).abs().sum(dim=-1)
    mathematical_tv = 0.5 * full_l1

    torch.testing.assert_close(actual.double(), full_l1)
    assert math.isclose(actual.item(), 0.6, rel_tol=1e-6)
    assert not math.isclose(actual.item(), mathematical_tv.item(), rel_tol=1e-6)


def test_probability_l1_is_symmetric_and_bounded_by_two():
    first = torch.tensor([[1.2, -0.4, 0.7]])
    second = torch.tensor([[-0.3, 0.5, 1.1]])

    forward = probability_l1_per_token(first, second)
    reverse = probability_l1_per_token(second, first)

    torch.testing.assert_close(forward, reverse)
    assert 0.0 <= forward.item() <= 2.0


def test_l1_token_scopes_are_exact():
    valid = torch.tensor([[True, True, True, False]])
    high = torch.tensor([[True, False, True, True]])
    overwrite = torch.tensor([[False, False, True, True]])

    assert build_l1_token_mask("all", valid).tolist() == [[True, True, True, False]]
    assert build_l1_token_mask("high_conf", valid, high).tolist() == [
        [True, False, True, False]
    ]
    assert build_l1_token_mask("overwrite", valid, high, overwrite).tolist() == [
        [False, False, True, False]
    ]


def test_l1_zero_preserves_the_exact_ce_tensor_and_gradient():
    ce = torch.tensor(3.25, requires_grad=True)
    l1 = torch.tensor(1.25, requires_grad=True)

    combined = combine_ce_and_l1(ce, l1, ce_alpha=1.0, l1_alpha=0.0)
    combined.backward()

    assert combined is ce
    assert ce.grad.item() == 1.0
    assert l1.grad is None


def test_chunked_l1_reuses_teacher_projection_across_passes():
    model = OnlineDFlashModel.__new__(OnlineDFlashModel)
    torch.nn.Module.__init__(model)
    model.lm_head = CountingLinear(3, 4)
    model.l1_token_chunk_size = 2

    teacher_hidden = torch.tensor(
        [[[1.0, 0.0, 0.5], [0.2, -0.1, 0.3], [0.0, 0.4, 0.7]]]
    )
    pass1 = torch.tensor(
        [[[0.4, 0.1, -0.2, 0.0], [0.3, -0.5, 0.2, 0.7], [0.1, 0.2, 0.3, 0.4]]],
        requires_grad=True,
    )
    pass2 = (pass1.detach() + 0.25).requires_grad_(True)
    pass1_weights = torch.tensor([[[1.0, 0.0, 2.0]]])
    pass2_weights = torch.tensor([[[0.5, 1.0, 0.0]]])

    losses = model._compute_l1_losses(
        {"pass1": pass1, "pass2": pass2},
        {"pass1": pass1_weights, "pass2": pass2_weights},
        teacher_hidden,
    )

    assert model.lm_head.calls == 2
    teacher_logits = torch.nn.functional.linear(
        teacher_hidden.reshape(-1, 3), model.lm_head.weight
    )
    expected_pass1 = (
        probability_l1_per_token(pass1.reshape(-1, 4), teacher_logits)
        * pass1_weights.flatten()
    ).sum() / pass1_weights.sum()
    expected_pass2 = (
        probability_l1_per_token(pass2.reshape(-1, 4), teacher_logits)
        * pass2_weights.flatten()
    ).sum() / pass2_weights.sum()

    torch.testing.assert_close(losses["pass1"], expected_pass1)
    torch.testing.assert_close(losses["pass2"], expected_pass2)
    (losses["pass1"] + losses["pass2"]).backward()
    assert pass1.grad is not None
    assert pass2.grad is not None
    assert model.lm_head.weight.grad is None


if __name__ == "__main__":
    test_teacher_hidden_uses_causal_label_minus_one_shift()
    test_probability_l1_is_full_l1_not_half_tv()
    test_probability_l1_is_symmetric_and_bounded_by_two()
    test_l1_token_scopes_are_exact()
    test_l1_zero_preserves_the_exact_ce_tensor_and_gradient()
    test_chunked_l1_reuses_teacher_projection_across_passes()
    print("verified: L1 scale, shift, masks, CE parity, and chunking")
