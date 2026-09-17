import torch

from dedit.tests.dflash_test_loader import load_dflash_module

create_dflash_sdpa_mask = load_dflash_module().create_dflash_sdpa_mask


def build_masks():
    anchors = torch.tensor([[3, 4]])
    keep = torch.tensor([[True, True]])
    kwargs = {
        "anchor_positions": anchors,
        "block_keep_mask": keep,
        "S": 5,
        "block_size": 4,
        "device": torch.device("cpu"),
    }
    causal = create_dflash_sdpa_mask(
        **kwargs,
        intra_block_mode="causal",
    )
    bidirectional = create_dflash_sdpa_mask(
        **kwargs,
        intra_block_mode="bidirectional",
    )
    return causal, bidirectional, kwargs


def test_default_mask_is_the_original_bidirectional_geometry():
    _, bidirectional, kwargs = build_masks()
    default = create_dflash_sdpa_mask(**kwargs)
    assert torch.equal(default, bidirectional)


def test_context_visibility_and_cross_block_isolation_match():
    causal, bidirectional, _ = build_masks()

    for mask in (causal, bidirectional):
        assert mask.shape == (1, 1, 8, 13)
        assert mask[0, 0, 0, :3].all()
        assert not mask[0, 0, 0, 3:5].any()
        assert mask[0, 0, 4, :4].all()
        assert not mask[0, 0, 4, 4:5].any()
        assert not mask[0, 0, :4, 9:13].any()
        assert not mask[0, 0, 4:, 5:9].any()


def test_causal_mask_is_lower_triangular_inside_each_block():
    causal, bidirectional, _ = build_masks()

    expected_causal = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    expected_bi = torch.ones(4, 4, dtype=torch.bool)
    assert torch.equal(causal[0, 0, :4, 5:9], expected_causal)
    assert torch.equal(causal[0, 0, 4:, 9:13], expected_causal)
    assert torch.equal(bidirectional[0, 0, :4, 5:9], expected_bi)
    assert torch.equal(bidirectional[0, 0, 4:, 9:13], expected_bi)


def test_invalid_block_attends_nowhere():
    anchors = torch.tensor([[3, 4]])
    keep = torch.tensor([[True, False]])
    mask = create_dflash_sdpa_mask(
        anchors,
        keep,
        S=5,
        block_size=4,
        device=torch.device("cpu"),
        intra_block_mode="causal",
    )
    assert mask[0, 0, :4].any()
    assert not mask[0, 0, 4:].any()


def test_unknown_attention_mode_is_rejected():
    anchors = torch.tensor([[3]])
    keep = torch.tensor([[True]])
    try:
        create_dflash_sdpa_mask(
            anchors,
            keep,
            S=5,
            block_size=4,
            device=torch.device("cpu"),
            intra_block_mode="unknown",
        )
    except ValueError as error:
        assert "intra_block_mode" in str(error)
    else:
        raise AssertionError("unknown attention mode must raise ValueError")


if __name__ == "__main__":
    test_default_mask_is_the_original_bidirectional_geometry()
    test_context_visibility_and_cross_block_isolation_match()
    test_causal_mask_is_lower_triangular_inside_each_block()
    test_invalid_block_attends_nowhere()
    test_unknown_attention_mode_is_rejected()
    print("verified: causal and bidirectional attention-mask geometry")
