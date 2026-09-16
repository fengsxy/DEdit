import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "matched_objective.py"
SPEC = importlib.util.spec_from_file_location("matched_objective", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_anchor_sampling_is_independent_of_global_rng():
    loss_mask = torch.ones(2, 32)
    torch.manual_seed(1)
    left = MODULE.sample_anchor_positions(
        loss_mask, 4, 5, 314159, global_step=7, rank=2
    )
    torch.manual_seed(999)
    _ = torch.rand(1000)
    right = MODULE.sample_anchor_positions(
        loss_mask, 4, 5, 314159, global_step=7, rank=2
    )
    assert torch.equal(left[0], right[0])
    assert torch.equal(left[1], right[1])


def test_raw_and_gt_preserve_canvases_have_expected_semantics():
    anchor_tokens = torch.tensor([[3, 7]])
    proposals = torch.tensor([[[4, 5, 6, 7], [8, 9, 10, 11]]])
    probabilities = torch.tensor(
        [[[0.9, 0.7, 0.4, 0.8], [0.9, 0.9, 0.9, 0.9]]]
    )
    targets = torch.tensor([[[3, 5, 9, 10], [7, 12, 13, 14]]])
    keep = torch.tensor([[True, False]])

    raw = MODULE.build_raw_canvas(
        anchor_tokens, proposals, keep, mask_token_id=0
    )
    gt, high_conf, overwritten = MODULE.build_gt_preserve_canvas(
        anchor_tokens,
        proposals,
        probabilities,
        targets,
        keep,
        mask_token_id=0,
        threshold=0.5,
    )
    assert raw[0, 0].tolist() == [3, 5, 6, 7]
    assert gt[0, 0].tolist() == [3, 5, 6, 10]
    assert raw[0, 1].tolist() == [0, 0, 0, 0]
    assert gt[0, 1].tolist() == [0, 0, 0, 0]
    assert high_conf[0, 0].tolist() == [True, True, False, True]
    assert overwritten[0, 0].tolist() == [True, False, False, True]


class TinyDraft(torch.nn.Module):
    def __init__(self, vocab_size, proposal=False):
        super().__init__()
        self.block_size = 4
        self.mask_token_id = 0
        self.target_layer_ids = [1]
        self.config = SimpleNamespace(num_hidden_layers=1)
        self.weight = torch.nn.Parameter(torch.eye(vocab_size))
        self.proposal = proposal
        self.seen = []

    def forward(self, noise_embedding, **_):
        self.seen.append(noise_embedding.detach().clone())
        output = noise_embedding @ self.weight
        if self.proposal:
            output = torch.roll(output, shifts=1, dims=-1)
        return output


def identity_embedding_and_head(vocab_size):
    embedding = torch.nn.Embedding(vocab_size, vocab_size)
    head = torch.nn.Linear(vocab_size, vocab_size, bias=False)
    with torch.no_grad():
        embedding.weight.copy_(torch.eye(vocab_size))
        head.weight.copy_(torch.eye(vocab_size))
    return embedding, head


def run_tiny(mode):
    vocab_size = 16
    proposal = TinyDraft(vocab_size, proposal=True)
    trainable = TinyDraft(vocab_size)
    embedding, head = identity_embedding_and_head(vocab_size)
    model = MODULE.MatchedObjectiveTrainingModel(
        proposal_model=proposal,
        trainable_model=trainable,
        target_lm_head=head,
        target_embed_tokens=embedding,
        mask_token_id=0,
        mode=mode,
        num_anchors=1,
        loss_decay_gamma=7,
        anchor_seed=314159,
        gt_preserve_threshold=0.1,
    )
    input_ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    loss_mask = torch.ones_like(input_ids)
    hidden_states = torch.zeros(1, 8, vocab_size)
    outputs = model(
        input_ids=input_ids,
        hidden_states=hidden_states,
        loss_mask=loss_mask,
        global_step=5,
        rank=0,
    )
    return outputs, proposal, trainable


def test_all_modes_use_only_weighted_token_ce():
    for mode in MODULE.MatchedObjectiveTrainingModel.MODES:
        outputs, proposal, trainable = run_tiny(mode)
        total, m2t, t2t = outputs[:3]
        torch.testing.assert_close(total, m2t + t2t)
        assert t2t.item() > 0
        if mode in {"joint_fixed", "gt_joint_fixed"}:
            assert m2t.item() > 0
        else:
            assert m2t.item() == 0
        total.backward()
        assert all(parameter.grad is None for parameter in proposal.parameters())
        assert any(parameter.grad is not None for parameter in trainable.parameters())


def test_t2t_only_and_joint_share_initial_t2t_branch_per_canvas():
    for t2t_mode, joint_mode in (
        ("t2t_only", "joint_fixed"),
        ("gt_t2t_only", "gt_joint_fixed"),
    ):
        t2t, _, t2t_trainable = run_tiny(t2t_mode)
        joint, proposal, joint_trainable = run_tiny(joint_mode)
        torch.testing.assert_close(t2t[2], joint[2])
        assert torch.equal(t2t[-1], joint[-1])
        assert torch.equal(t2t_trainable.seen[0], joint_trainable.seen[0])
        assert len(proposal.seen) == 1
        assert len(joint_trainable.seen) == 2


def test_raw_and_gt_modes_share_proposal_but_not_canvas():
    raw, _, _ = run_tiny("t2t_only")
    gt, _, _ = run_tiny("gt_t2t_only")
    assert torch.equal(raw[-1][:4], gt[-1][:4])
    assert raw[-1][4] != gt[-1][4]
    assert raw[7].item() == 0
    assert raw[8].item() == 0
    assert gt[7].item() > 0
    assert 0 <= gt[8].item() <= gt[7].item()


if __name__ == "__main__":
    test_anchor_sampling_is_independent_of_global_rng()
    test_raw_and_gt_preserve_canvases_have_expected_semantics()
    test_all_modes_use_only_weighted_token_ce()
    test_t2t_only_and_joint_share_initial_t2t_branch_per_canvas()
    test_raw_and_gt_modes_share_proposal_but_not_canvas()
    print("verified: pure CE, four modes, canvases, trajectories, gradients")
