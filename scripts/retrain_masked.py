"""
Retrain the two-view networks on breast-only images (GPU), with aligned attention maps, and measure where Grad-CAM looks.

Stages (cached, each can be re-run):
  mask     breast masks for train/val pairs + a contact sheet to check them
  train    ResNet-18 and PHResNet-18+refiner on masked images (same recipe as the notebook)
  patch    PatchConvNet retrained on masked images; whole, single-channel attention maps for train/val
  attn     PHResNet-18+refiner with the aligned maps as extra channels [CC, map, MLO, map]
  cam      Grad-CAM inside-breast share for the old and the new PHResNet-18
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DL = Path(os.environ.get('WEIGHTS_DIR', ROOT / 'weights_flat'))   # torch_saved .pt splits + <NET>_pretrain.pth / <NET>_train.pth
OUT = Path(os.environ.get('OUT_DIR', ROOT / 'retrained')); OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'src'))
from baselines import ResNet18                                          # noqa: E402
from networks import load_backbone, PHResNetWithRefiner, PatchConvNet, RefinerCAM   # noqa: E402
DEV = os.environ.get('DEV', 'cuda')
torch.manual_seed(0); np.random.seed(0)
LOG = open(OUT / 'log.txt', 'a')


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def breast_mask(v: np.ndarray) -> np.ndarray:
    """Largest bright component after removing a thin frame, holes filled, slightly dilated."""
    h, w = v.shape; m = v > 0.10
    mh, mw = int(0.03 * h), int(0.03 * w)
    m[:mh] = False; m[-mh:] = False; m[:, -mw:] = False; m[:, :mw] = False
    m = ndimage.binary_opening(m, iterations=3)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones_like(m)
    k = 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    m = ndimage.binary_fill_holes(lab == k)
    return ndimage.binary_dilation(m, iterations=4)


def load_split(pt: str, cache: Path):
    if cache.exists():
        d = np.load(cache); return d['x'], d['m'], d['y']
    data = torch.load(DL / pt, map_location='cpu', mmap=True, weights_only=False)
    xs, ms, ys = [], [], []
    for img, y in data:
        v = img.numpy().astype(np.float32)
        m = np.stack([breast_mask(v[0]), breast_mask(v[1])])
        xs.append((v * m * 255).astype(np.uint8)); ms.append(m); ys.append(int(y))
    x, m, y = np.stack(xs), np.stack(ms), np.array(ys)
    np.savez(cache, x=x, m=m, y=y); return x, m, y


def stage_mask():
    for split, pt in (('val', 'validation_images2views_whole.pt'), ('train', 'training_images2views_whole.pt')):
        x, m, y = load_split(pt, OUT / f'{split}.npz'); log(split, x.shape, 'malignant', int(y.sum()), 'mask cover', round(float(m.mean()), 3))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x, m, _ = load_split('', OUT / 'val.npz')
    orig = torch.load(DL / 'validation_images2views_whole.pt', map_location='cpu', mmap=True, weights_only=False)
    fig, ax = plt.subplots(4, 8, figsize=(16, 9))
    for k, i in enumerate([0, 9, 50, 76, 112, 120, 145, 200]):
        for r, v in enumerate([0, 1]):
            ax[2 * r, k].imshow(orig[i][0][v].numpy(), cmap='gray'); ax[2 * r + 1, k].imshow(x[i, v], cmap='gray')
    for a in ax.flat: a.axis('off')
    plt.tight_layout(); plt.savefig(OUT / 'mask_check.png', dpi=60)


def batches(x, y, idx, bs, extra=None):
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        t = torch.from_numpy(x[b]).float().div(255)
        if extra is not None:   # [CC, map, MLO, map]
            a = torch.from_numpy(extra[b]).float()
            t = torch.stack([t[:, 0], a, t[:, 1], a], 1)
        yield t.to(DEV), torch.from_numpy(y[b]).long().to(DEV)


def evaluate(model, x, y, extra=None):
    model.eval(); ps, loss = [], 0.0
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.5], device=DEV), reduction='sum')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for t, yy in batches(x, y, np.arange(len(y)), 4, extra):
            o = model(t).float(); loss += crit(o, yy).item(); ps.append(torch.softmax(o, 1)[:, 1].cpu().numpy())
    s = np.concatenate(ps); p = (s >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return loss / len(y), {'accuracy': accuracy_score(y, p), 'auc': roc_auc_score(y, s), 'ap': average_precision_score(y, s),
                           'sensitivity': tp / (tp + fn), 'specificity': tn / (tn + fp)}, s


def fit(name, model, xt, yt, xv, yv, at=None, av=None, max_epochs=60, patience=10, bs=4, amp=False):
    """Notebook recipe: Adam 1e-4, weight decay 1e-4, CE weights [1, 1.5], batch 4, early stopping on val loss."""
    model = model.to(DEV)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.5], device=DEV))
    best, wait, path = 1e9, 0, OUT / f'{name}.pth'
    for ep in range(max_epochs):
        model.train(); t0 = time.time()
        for t, yy in batches(xt, yt, np.random.permutation(len(yt)), bs, at):
            if np.random.rand() < 0.5: t = t.flip(-2)          # vertical flip: same anatomy, no leak of film side
            opt.zero_grad()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                loss = crit(model(t).float(), yy)
            loss.backward(); opt.step()
        vl, m, _ = evaluate(model, xv, yv, av)
        log(f'{name} ep {ep + 1} val_loss {vl:.4f} auc {m["auc"]:.3f} acc {m["accuracy"]:.3f} ({time.time() - t0:.0f}s)')
        if vl < best: best, wait = vl, 0; torch.save(model.state_dict(), path)
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(torch.load(path)); _, m, s = evaluate(model, xv, yv, av)
    np.savez(OUT / f'pred_{name}.npz', y=yv, s=s)
    res = json.loads((OUT / 'results.json').read_text()) if (OUT / 'results.json').exists() else {}
    res[name] = {k: round(float(v), 4) for k, v in m.items()}; (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    log('RESULT', name, res[name]); return model


def hcr(in_ch=2):
    bb = load_backbone(name='HCR18', weight_path=DL / 'HCR18_pretrain.pth', num_classes=5, n=2, base_channels=64,
                       in_channels=in_ch, use_attention_map=in_ch == 4)
    m = PHResNetWithRefiner(weights=bb, num_classes=2, n=2, base_channels=64)
    for p in m.parameters():            # the notebook trains the whole network (unfreeze_epoch = 0)
        p.requires_grad = True
    return m


def stage_train():
    xt, _, yt = load_split('', OUT / 'train.npz'); xv, _, yv = load_split('', OUT / 'val.npz')
    if not (OUT / 'RN18_masked.pth').exists():
        fit('RN18_masked', ResNet18(img_channels=2, num_classes=2), xt, yt, xv, yv)
    fit('HCR18_masked', hcr(), xt, yt, xv, yv)


def stage_patch():
    xt, _, yt = load_split('', OUT / 'train.npz'); xv, _, yv = load_split('', OUT / 'val.npz')
    net = PatchConvNet(in_channels=2, dim=384, depth=8, num_classes=2)
    net.load_state_dict(torch.load(DL / 'PatchConv_pretrain.pth', map_location='cpu')); net = net.to(DEV)
    prep = lambda t: (F.interpolate(t, size=(1024, 1024), mode='bilinear', align_corners=False) - 0.5) / 0.5

    class Wrap(nn.Module):
        def __init__(s, n): super().__init__(); s.n = n
        def forward(s, t): return s.n(prep(t))
    fit('PatchConv_masked', Wrap(net), xt, yt, xv, yv, max_epochs=25, patience=5, bs=2, amp=True)
    net.eval()
    for split, x in (('train', xt), ('val', xv)):
        maps = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t, _ in batches(x, np.zeros(len(x), int), np.arange(len(x)), 2):
                _, a = net(prep(t), return_attn=True); a = a.float()
                a = F.interpolate(a.unsqueeze(1), size=(600, 500), mode='bilinear', align_corners=False)[:, 0]
                a = a - a.amin((1, 2), keepdim=True); a = a / (a.amax((1, 2), keepdim=True) + 1e-8)
                maps.append(a.cpu().numpy().astype(np.float16))
        np.save(OUT / f'attn_{split}.npy', np.concatenate(maps)); log('maps', split)


def stage_attn():
    xt, _, yt = load_split('', OUT / 'train.npz'); xv, _, yv = load_split('', OUT / 'val.npz')
    at, av = np.load(OUT / 'attn_train.npy'), np.load(OUT / 'attn_val.npy')
    fit('HCR18_masked_attn', hcr(4), xt, yt, xv, yv, at, av)


def cam_share(model, x, m, extra=None, n=None):
    """Share of the positive Grad-CAM mass that falls inside the breast mask (both views share one map)."""
    cam = RefinerCAM(model.eval()).to(DEV).eval(); shares, maps = [], []
    for i in range(len(x) if n is None else n):
        t = torch.from_numpy(x[i:i + 1]).float().div(255).to(DEV)
        if extra is not None:
            a = torch.from_numpy(extra[i:i + 1]).float().to(DEV); t = torch.stack([t[:, 0], a, t[:, 1], a], 1)
        o = cam(t); cam.zero_grad(); o[:, 1].backward()
        g = cam.get_activations_gradient().mean((0, 2, 3)); act = cam.get_activations(t)[0] * g[:, None, None]
        h = torch.clamp(act.mean(0), min=0)[None, None]
        h = F.interpolate(h, size=(600, 500), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        # interior of the breast: the mask eroded by 25 px, so the skin line and the borders count as outside
        inside = ndimage.binary_erosion(m[i, 0], iterations=25) | ndimage.binary_erosion(m[i, 1], iterations=25)
        shares.append(float((h * inside).sum() / (h.sum() + 1e-8))); maps.append(h.astype(np.float16))
    return np.array(shares), np.stack(maps)


def stage_cam():
    xv, mv, yv = load_split('', OUT / 'val.npz')
    orig = torch.load(DL / 'validation_images2views_whole.pt', map_location='cpu', mmap=True, weights_only=False)
    xo = np.stack([(img.numpy() * 255).astype(np.uint8) for img, _ in orig])
    old = hcr(); old.load_state_dict(torch.load(DL / 'HCR18_train.pth', map_location='cpu')); old = old.to(DEV)
    new = hcr(); new.load_state_dict(torch.load(OUT / 'HCR18_masked.pth', map_location='cpu')); new = new.to(DEV)
    res = {}
    s_old, c_old = cam_share(old, xo, mv); s_new, c_new = cam_share(new, xv, mv)
    res['old_unmasked'] = float(s_old.mean()); res['new_masked'] = float(s_new.mean())
    np.savez_compressed(OUT / 'cams.npz', old=c_old, new=c_new)
    if (OUT / 'HCR18_masked_attn.pth').exists():
        att = hcr(4); att.load_state_dict(torch.load(OUT / 'HCR18_masked_attn.pth')); att = att.to(DEV)
        s_att, c_att = cam_share(att, xv, mv, np.load(OUT / 'attn_val.npy')); res['new_masked_attn'] = float(s_att.mean())
        np.savez_compressed(OUT / 'cams_attn.npz', attn=c_att)
    (OUT / 'cam_share.json').write_text(json.dumps(res, indent=1)); log('CAM inside-breast share', res)


if __name__ == '__main__':
    for st in sys.argv[1:]:
        log('=== stage', st); globals()[f'stage_{st}']()
