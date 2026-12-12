"""The head UNet should accept an optional gradient channel."""
import numpy as np
import torch

from pocuskit.infer import predict_probs
from pocuskit.model import POCUSKit


def test_two_channel_model_accepts_gradient_input():
    net = POCUSKit(base=8, out=1, in_ch=2).eval()
    x = torch.rand(1, 2, 256, 256)
    with torch.no_grad():
        out = net(x)
    assert out.shape == (1, 1, 256, 256)


def test_predict_probs_still_single_channel():
    net = POCUSKit(base=8, out=1).eval()
    img = (np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8)
    prob = predict_probs(net, img, size=64)
    assert prob.shape == (64, 64)
    assert 0.0 <= prob.min() and prob.max() <= 1.0
