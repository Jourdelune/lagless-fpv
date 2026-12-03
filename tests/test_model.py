import torch


def _step(m, s, x, d_align=1.0, d_pred=3.0, stale=0.0):
    one = lambda v: torch.tensor([v])
    return m.step(x, s, one(d_align), one(d_pred), one(stale), torch.zeros(1, 16, 4), torch.zeros(1),
                  torch.tensor([[1.0, 2.6]]), torch.eye(3).reshape(1, 9))


@torch.no_grad()
def test_shapes_and_range(tiny_model):
    s = tiny_model.init_state(1, 'cpu')
    x = torch.rand(1, 3, 480, 640)
    out, can, s = _step(tiny_model, s, x, d_align=0.0)
    assert out.shape == (1, 3, 480, 640) and can.shape == (1, 3, 480, 640)
    assert s['canvas'].shape == (1, 3, 960, 1280)          # 2x history
    assert 0 <= out.min() and out.max() <= 1
    out2, _, s = _step(tiny_model, s, x)
    assert torch.isfinite(out2).all()


@torch.no_grad()
def test_freeze_keeps_history(tiny_model):
    s = tiny_model.init_state(1, 'cpu')
    x = torch.rand(1, 3, 480, 640)
    _, _, s = _step(tiny_model, s, x, d_align=0.0)
    _, _, s = _step(tiny_model, s, x)
    before = s['canvas'].clone()
    _, _, s = _step(tiny_model, s, torch.rand(1, 3, 480, 640), d_align=0.0, stale=10.0)   # no new frame: history untouched
    assert (s['canvas'] - before).abs().max() < 0.02


@torch.no_grad()
def test_deterministic(tiny_model):
    x = torch.rand(1, 3, 480, 640)
    a, _, _ = _step(tiny_model, tiny_model.init_state(1, 'cpu'), x, d_align=0.0)
    b, _, _ = _step(tiny_model, tiny_model.init_state(1, 'cpu'), x, d_align=0.0)
    assert torch.equal(a, b)
