import torch

from jervis200m import Jervis200M, Jervis200MConfig


def test_param_count():
    model = Jervis200M()
    parts = model.parameter_breakdown()
    assert parts["embedding"] == 77_791_232
    assert parts["layers"] == 46_251_056
    assert parts["born_head"] == 78_095_104
    assert parts["total"] == 202_137_392


def test_forward_and_diary():
    model = Jervis200M()
    model.eval()
    ids = torch.randint(0, 1000, (2, 8))
    with torch.no_grad():
        logits = model(ids, commit=False)
    assert logits.shape == (2, 8, 151936)
    assert torch.isfinite(logits).all()
    assert all(d.size == 0 for d in model.diaries)

    model.train()
    _, loss = model(ids, labels=ids.clone())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(d.size == 8 for d in model.diaries)
    assert model.embed.weight.grad is not None


def test_diary_truncates_at_cap():
    cfg = Jervis200MConfig(eternal_entries=16, memory_window=4)
    model = Jervis200M(cfg)
    model.train()
    ids = torch.randint(0, 1000, (1, 6))
    for _ in range(5):
        _, loss = model(ids, labels=ids.clone())
        loss.backward()
        model.zero_grad(set_to_none=True)
    assert all(0 < d.size <= 16 for d in model.diaries)
