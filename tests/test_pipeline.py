import torch

from nst.core.optimize import run_style_transfer


def test_run_style_transfer_smoke():
    device = torch.device("cpu")
    content = torch.rand(1, 3, 32, 32, device=device)
    style = torch.rand(1, 3, 32, 32, device=device)

    img, _ = run_style_transfer(
        content=content,
        style=style,
        content_layers={"relu4_2": 1.0},
        style_layers={"relu1_1": 1.0},
        steps=1,
        init="content",
        optimizer="adam",
        lr=0.1,
        multiscale=[32],
        tv_weight=0.0,
        fp16=False,
    )
    assert img.shape == content.shape
