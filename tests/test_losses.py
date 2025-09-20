import torch
from nst.core.losses import gram_matrix, ContentStyleTVLoss


def test_gram_matrix_shape():
    x = torch.rand(2, 8, 4, 4)
    g = gram_matrix(x)
    assert g.shape == (2, 8, 8)


def test_losses_types():
    loss_fn = ContentStyleTVLoss({"relu4_2": 1.0}, {"relu1_1": 1.0}, tv_weight=1e-6)
    out_feats = {"relu4_2": torch.rand(1, 16, 8, 8), "relu1_1": torch.rand(1, 8, 8, 8)}
    content_feats = {"relu4_2": torch.rand(1, 16, 8, 8)}
    style_grams = {"relu1_1": gram_matrix(out_feats["relu1_1"]) }

    c = loss_fn.content_loss(out_feats, content_feats)
    s = loss_fn.style_loss(out_feats, style_grams)
    t = loss_fn.tv_loss(torch.rand(1, 3, 8, 8))
    assert c.dim() == 0 and s.dim() == 0 and t.dim() == 0
