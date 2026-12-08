"""
Evaluate the trained two-view networks on the CBIS-DDSM validation split, on CPU or GPU.

Run from the repository root, after downloading torch_saved/ and models_weights/ (see the README):

    python scripts/evaluate.py                       # RN18 RN50 HCR18 HCR50, with and without attention maps
    python scripts/evaluate.py --nets HCR18 --no-attention
    python scripts/evaluate.py --overlap             # how many "test" pairs of the old notebook were training pairs

The PNG folders (dataset_images/, dataset_mass/) are created from torch_saved/ when missing, with the same
conversion as src/dataset.py. Attention maps are generated for the validation images with the pre-trained PatchConvNet.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import imageio.v3 as iio
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from baselines import ResNet18, ResNet50                                # noqa: E402
from dataset import CBISMass2ViewsDataset                                # noqa: E402
from networks import load_backbone, PHResNetWithRefiner, PatchConvNet    # noqa: E402
from train import TestModel                                              # noqa: E402
import utils                                                             # noqa: E402


def to_png(pt_file: Path, out: Path) -> list[str]:
    """Write the pairs of a .pt split as CC / MLO PNGs plus meta.pkl; return one hash per pair."""
    if not (out / 'hashes.json').exists():
        (out / 'images').mkdir(parents = True, exist_ok = True)
        data = torch.load(pt_file, map_location = 'cpu', mmap = True, weights_only = False)
        labels, ids, hashes = [], [], []
        for i, (img, label) in enumerate(data):
            h = hashlib.sha1()
            for view, name in zip(img, ['CC', 'MLO']):
                arr = (view.numpy() * 255).astype(np.uint8)
                iio.imwrite(out / 'images' / f'{i}_{name}.png', arr)
                h.update(arr.tobytes())
            labels.append(label); ids.append(str(i)); hashes.append(h.hexdigest())
        pickle.dump({'labels': labels, 'ids': ids}, open(out / 'meta.pkl', 'wb'))
        (out / 'hashes.json').write_text(json.dumps(hashes))
    return json.loads((out / 'hashes.json').read_text())


def build(name: str, weights: Path, attention: bool) -> torch.nn.Module:
    if name in ('RN18', 'RN50'):
        return (ResNet18 if name == 'RN18' else ResNet50)(img_channels = 2, num_classes = 2)
    backbone = load_backbone(name = name, weight_path = weights / name / 'pretrain' / 'best_model.pth', num_classes = 5, n = 2,
                             base_channels = 64, in_channels = 4 if attention else 2, use_attention_map = attention)
    return PHResNetWithRefiner(weights = backbone, num_classes = 2, n = 2, base_channels = 64)


def main() -> None:
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument('--torch-dir', type = Path, default = ROOT / 'torch_saved')
    p.add_argument('--weights', type = Path, default = ROOT / 'models_weights')
    p.add_argument('--data', type = Path, default = ROOT)
    p.add_argument('--nets', nargs = '+', default = ['RN18', 'RN50', 'HCR18', 'HCR50'])
    p.add_argument('--no-attention', action = 'store_true', help = 'skip the attention-map variants of HCR18 / HCR50')
    p.add_argument('--overlap', action = 'store_true', help = 'compare dataset_mass/train with the training split and exit')
    p.add_argument('--out', type = Path, default = ROOT / 'results.json')
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.overlap:
        train = set(to_png(args.torch_dir / 'training_images2views_whole.pt', args.data / 'dataset_images' / 'train'))
        mass = to_png(args.torch_dir / 'training_mass2views_whole.pt', args.data / 'dataset_mass' / 'train')
        print(f'{sum(h in train for h in mass)} of the {len(mass)} pairs of dataset_mass/train are training pairs')
        return

    val = args.data / 'dataset_images' / 'val'
    to_png(args.torch_dir / 'validation_images2views_whole.pt', val)
    runs = [(n, False) for n in args.nets]
    if not args.no_attention:
        runs += [(n, True) for n in args.nets if n.startswith('HCR')]
        attn = args.data / 'attention_maps'
        (attn / 'train').mkdir(parents = True, exist_ok = True)
        (attn / 'train' / 'SKIP').touch()    # only the validation maps are needed here
        utils.generate_attention_maps(model_class = lambda: PatchConvNet(in_channels = 2, dim = 384, depth = 8, num_classes = 2),
                                      model_path = str(args.weights / 'PatchConv' / 'pretrain' / 'best_model.pth'),
                                      dataset_train_path = val, dataset_val_path = val, output_dir = attn, batch_size = 2,
                                      device = device)

    results = {}
    for name, attention in runs:
        ds = CBISMass2ViewsDataset(val, use_attention_map = attention, attention_dir = args.data / 'attention_maps' / 'val')
        ckpt = args.weights / name / 'train' / ('best_model_attn.pth' if attention else 'best_model.pth')
        metrics, *_ = TestModel(model = build(name, args.weights, attention), model_path = str(ckpt),
                                test_dataloader = DataLoader(ds, batch_size = 4), device = device).evaluate(verbose = False)
        key = name + (' + attention maps' if attention else '')
        results[key] = {k: round(float(v), 4) for k, v in metrics.items()}
        print(f'{key:24s}', '  '.join(f'{k} {v:.3f}' for k, v in results[key].items()), flush = True)
    args.out.write_text(json.dumps(results, indent = 1))


if __name__ == '__main__':
    main()
