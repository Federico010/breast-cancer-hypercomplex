"""Hypercomplex layers on CPU, strict weight loading and Grad-CAM on the trained architecture."""

import pytest
import torch

from HCbaselines import PHConv2d
from networks import HCResNet18, PHResNetWithRefiner, RefinerCAM
from utils import load_weights


def refiner_model() -> PHResNetWithRefiner:
    return PHResNetWithRefiner(weights = HCResNet18(num_classes = 5, n = 2, base_channels = 8), num_classes = 2, n = 2, base_channels = 8)


def test_phconv_runs_on_cpu_and_keeps_module_cuda() -> None:
    conv = PHConv2d(n = 2, in_features = 2, out_features = 4, kernel_size = 3, padding = 1)
    out = conv(torch.rand(1, 2, 16, 16))
    assert out.shape == (1, 4, 16, 16) and out.device.type == 'cpu'
    assert callable(conv.cuda)      # the attribute no longer hides nn.Module.cuda


def test_two_view_network_runs_on_cpu() -> None:
    with torch.no_grad():
        assert refiner_model().eval()(torch.rand(2, 2, 64, 48)).shape == (2, 2)


def test_load_weights_refuses_a_partial_load(tmp_path) -> None:
    trained = refiner_model()
    torch.save(trained.state_dict(), tmp_path / 'refiner.pth')
    # The old Grad-CAM cell loaded these weights into a bare HCResNet18: only 3 of 161 tensors matched
    with pytest.raises(ValueError, match = 'missing'):
        load_weights(HCResNet18(num_classes = 2, n = 2, base_channels = 8), str(tmp_path / 'refiner.pth'), 'cpu')
    other = load_weights(refiner_model(), str(tmp_path / 'refiner.pth'), 'cpu')
    assert all(torch.equal(a, b) for a, b in zip(trained.state_dict().values(), other.state_dict().values()))


def test_refiner_cam_explains_the_trained_network() -> None:
    model = refiner_model().eval()
    cam = RefinerCAM(model).eval()
    x = torch.rand(1, 2, 64, 48)
    logits = cam(x)
    with torch.no_grad():
        assert torch.allclose(logits, model(x), atol = 1e-5)     # same output as the model being explained
    logits[:, 1].backward()
    grads, acts = cam.get_activations_gradient(), cam.get_activations(x)
    assert grads.shape == acts.shape and acts.shape[1] == 8 * 8   # base_channels * 8 after the refiner blocks


def test_lime_views_side_by_side() -> None:
    import numpy as np
    from utils import lime_segments, model_predict_lime
    model = refiner_model().eval()
    cc, mlo = torch.rand(64, 48), torch.rand(64, 48)
    side = np.hstack([cc.numpy(), mlo.numpy()])
    probs = model_predict_lime(np.repeat(side[None, ..., None], 3, axis=-1), model, 'cpu')
    with torch.no_grad():
        ref = torch.softmax(model(torch.stack([cc, mlo])[None]), 1).numpy()
    assert np.allclose(probs, ref, atol=1e-5) and np.allclose(probs.sum(1), 1)   # probabilities of the two-view input
    seg = lime_segments(side)
    assert not set(np.unique(seg[:, :48])) & set(np.unique(seg[:, 48:]))       # no superpixel spans both views
