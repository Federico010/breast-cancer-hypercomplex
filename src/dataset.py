import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import pickle
import pydicom
from torch.utils.data import Dataset
import torch.nn.functional as F
import imageio.v3 as iio  
import cv2
import random


########################
### Dataset Factory ####
########################

class DatasetFactory:
    def __init__(self, torch_saved_dir: Path, out_dir: Path):
        """
        To convert and save datasets.
        """
        self.torch_saved = Path(torch_saved_dir)
        self.out_dir = Path(out_dir)

    # Convert .pt splits to image files
    def convert_pt_splits(self, train_pt: str, val_pt: str, view_names=None):
        for split, fname in (("train", train_pt), ("val", val_pt)):
            pt_path = self.torch_saved / fname
            if not pt_path.exists():
                raise FileNotFoundError(f"{split} file not found: {pt_path}")
            print(f"[CBIS] Loading {split} from {fname}…")
            data_list = torch.load(pt_path, map_location="cpu")

            out_split = self.out_dir / split
            img_dir = out_split / "images"
            img_dir.mkdir(parents=True, exist_ok=True)

            labels, ids = [], []
            for idx, (img, label) in enumerate(data_list):
                try:
                    views = img if isinstance(img, (list, tuple)) else [img[i] for i in range(img.shape[0])]
                    V = len(views)
                    names = view_names or (["CC", "MLO"] if V == 2 else [f"view{i}" for i in range(V)])
                    for v, name in zip(views, names):
                        iio.imwrite(img_dir / f"{idx}_{name}.png", (v.numpy() * 255).astype(np.uint8))
                    labels.append(label)  
                    ids.append(str(idx))
                except Exception as e:
                    print(f"[SKIP] Error saving {split} {idx}: {e}")

            with open(out_split / "meta.pkl", "wb") as f:
                pickle.dump({"labels": labels, "ids": ids}, f)
            print(f"→ {len(labels)} x {V} images saved in {split}/images")

    # Convert InBreast DICOM to PNG
    def convert_inbreast_dicom_to_png(self, xls_path: Path, dcm_dir: Path):
        print(f"[INFO] Loading Excel from: {xls_path}")
        df_labels = pd.read_excel(
            xls_path,
            dtype={"File Name": str},
            usecols=["File Name", "Bi-Rads"]
        ).rename(columns={"File Name": "file"})

        # Maps the Bi-Rads value to binary labels
        def birads_to_label(b):
            try:
                return 1 if int(str(b)[0]) >= 4 else 0
            except:
                return -1

        df_labels["file"] = df_labels["file"].str.strip()
        df_labels["label"] = df_labels["Bi-Rads"].apply(birads_to_label)
        df_labels = df_labels[df_labels["label"].isin([0, 1])]
        label_dict = dict(zip(df_labels["file"], df_labels["label"]))
        print(f"[INFO] Valid labels from Excel: {len(label_dict)}")

        records = []
        for path in dcm_dir.glob("*.dcm"):
            try:
                name = path.stem
                parts = name.split("_")
                if len(parts) < 5:
                    continue
                base_file = parts[0]
                patient_id = parts[1]
                side = parts[3].upper()
                view = parts[4].upper()
                if view == "ML":
                    view = "MLO"
                if base_file not in label_dict:
                    continue
                label = label_dict[base_file]
                records.append({
                    "patient_id": patient_id,
                    "side": side,
                    "view": view,
                    "path": path,
                    "label": label
                })
            except Exception as e:
                print(f"[ERR] {e} → {path}")

        df_parsed = pd.DataFrame(records)
        print(f"[INFO] Valid DICOM found and parsed: {len(df_parsed)}")

        grouped = df_parsed.groupby(["patient_id", "side"])
        for split in ("train", "val"):
            data_dir = self.out_dir / split / "images"
            data_dir.mkdir(parents=True, exist_ok=True)
            labels, ids = [], []
            idx = 0
            for (pid, side), group in grouped:
                views = set(group["view"])
                if views != {"CC", "MLO"}:
                    continue
                if (split == "val" and hash(pid + side) % 5 == 0) or (split == "train" and hash(pid + side) % 5 != 0):
                    try:
                        cc_path = group[group["view"] == "CC"]["path"].iloc[0]
                        mlo_path = group[group["view"] == "MLO"]["path"].iloc[0]

                        # Read and normalize
                        cc_img = pydicom.dcmread(str(cc_path)).pixel_array.astype(np.float32)
                        mlo_img = pydicom.dcmread(str(mlo_path)).pixel_array.astype(np.float32)
                        cc_img = (cc_img / cc_img.max() * 255).astype(np.uint8)
                        mlo_img = (mlo_img / mlo_img.max() * 255).astype(np.uint8)

                        # Save as PNG
                        cc_png = data_dir / f"{idx}_CC.png"
                        mlo_png = data_dir / f"{idx}_MLO.png"
                        iio.imwrite(cc_png, cc_img)
                        iio.imwrite(mlo_png, mlo_img)

                        labels.append(int(group["label"].iloc[0]))
                        ids.append(str(idx))
                        idx += 1
                    except Exception as e:
                        print(f"[SKIP] Error with {group}: {e}")
            
            with open(self.out_dir / split / "meta.pkl", "wb") as f:
                pickle.dump({"labels": labels, "ids": ids}, f)
            print(f"  → {len(labels)} PNG couples saved in {split}")


# Data augmentation
class ClassAwareAugmentation:
    def __init__(self, class_params: dict):
        """
            {
                0: {"rotation_deg": 5, "hflip": True, "vflip": False, "scale_range": (0.95, 1.05)},
                1: {"rotation_deg": 20, "hflip": True, "vflip": True, "scale_range": (0.8, 1.2)}
            }
        """
        self.class_params = class_params

    def __call__(self, img: np.ndarray, label: torch.Tensor) -> np.ndarray:
        h, w = img.shape

        # Extracts class id 
        if isinstance(label, torch.Tensor):
            if label.ndim == 1:
                class_id = int(torch.argmax(label).item())
            else:
                class_id = int(label.item())
        else:
            class_id = int(label)

        # Parameters of current class 
        params = self.class_params.get(class_id, {})
        rotation_deg = params.get("rotation_deg", 0)
        hflip = params.get("hflip", False)
        vflip = params.get("vflip", False)
        scale_range = params.get("scale_range", (1.0, 1.0))

        # Horizontal flip
        if hflip and random.random() < 0.5:
            img = np.fliplr(img)

        # Vertical flip
        if vflip and random.random() < 0.5:
            img = np.flipud(img)

        # Rotation
        angle = random.uniform(-rotation_deg, rotation_deg)

        # Scaling (zoom)
        scale = random.uniform(scale_range[0], scale_range[1])

        # Compose affine transformation (rotation + scale)
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        img = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        return img


# Necessary class to read CBIS 2 views dataset
class CBISMass2ViewsDataset(Dataset):
    def __init__(self, split_dir: Path, transform=None, use_attention_map: bool = False, attention_dir: Path = None): # type: ignore
        meta_path = split_dir / "meta.pkl"
        img_dir = split_dir / "images"
        if not meta_path.exists() or not img_dir.exists():
            raise FileNotFoundError(split_dir)
        meta = pickle.load(open(meta_path, "rb"))
        self.labels, self.ids = meta["labels"], meta["ids"]
        self.img_dir = img_dir
        self.tf = transform
        self.use_attention_map = use_attention_map
        self.attn_dir = attention_dir

        if self.use_attention_map and self.attn_dir is None:
            raise ValueError("attention_dir must be provided when use_attention_map=True")

    def __len__(self): 
        return len(self.ids)

    def __getitem__(self, i):
        uid = self.ids[i]
        y = self.labels[i]

        views = ["CC", "MLO"]
        img_tensors = []
        for view in views:
            img_path = self.img_dir / f"{uid}_{view}.png"
            img = torch.tensor(iio.imread(img_path) / 255.0, dtype=torch.float32).unsqueeze(0) 
            img_tensors.append(img)

            # Add attention map if requested 
            if self.use_attention_map:
                attn_path = self.attn_dir / f"attn_{int(uid):04d}_{view}.png"
                attn = torch.tensor(iio.imread(attn_path), dtype=torch.float32)
                if attn.ndim == 2:
                    attn = attn.unsqueeze(0)  
                elif attn.ndim == 3:
                    attn = attn.permute(2, 0, 1)[:1] 
                attn = attn / 255.0
                attn = F.interpolate(attn.unsqueeze(0), size=img.shape[1:], mode="bilinear", align_corners=False).squeeze(0)
                img_tensors.append(attn)

        x = torch.cat(img_tensors, dim=0)  # [4, H, W] if use_attention_map, [2, H, W] otherwise
        return (self.tf(x) if self.tf else x, y)


# Necessary class to read InBreast 2 views dataset
class INbreast2ViewsDataset(Dataset):
    def __init__(self, split_dir: Path, transform=None, augmentor=None, resize: tuple[int, int] = (1024, 1024)):
        meta_path = split_dir / "meta.pkl"
        img_dir = split_dir / "images"
        if not meta_path.exists() or not img_dir.exists():
            raise FileNotFoundError(split_dir)

        meta = pickle.load(open(meta_path, "rb"))
        self.labels = meta["labels"]
        self.ids = meta["ids"]
        self.img_dir = img_dir
        self.augmentor = augmentor
        self.resize = resize  
        self.tf = transform

    def __len__(self): 
        return len(self.ids)

    # Resize the image because the dataset has varying image sizes
    def preprocess_image(self, img: torch.Tensor) -> torch.Tensor:
        img = F.interpolate(img.unsqueeze(0), size=self.resize, mode="bilinear", align_corners=False)
        return img.squeeze(0)  

    def __getitem__(self, i):
        uid = self.ids[i]
        y = self.labels[i]

        views = [f"{uid}_CC.png", f"{uid}_MLO.png"]
        images = []

        # Read and preprocess each view
        for v in views:
            img = iio.imread(self.img_dir / v) 
            if self.augmentor:
                img = self.augmentor(img)
            img = torch.from_numpy(img).float().div(255).unsqueeze(0)  
            img = self.preprocess_image(img)  
            images.append(img)

        x = torch.cat(images, dim=0)
        if self.tf:
            x = self.tf(x)

        return x, y


# Necessary class to read InBreast 4 views dataset
class INbreast4ViewsDataset(Dataset):
    def __init__(self, split_dir: Path, transform=None, augmentor=None):
        meta_path = split_dir / "meta.pkl"
        img_dir = split_dir / "images"
        if not meta_path.exists() or not img_dir.exists():
            raise FileNotFoundError(split_dir)
        meta = pickle.load(open(meta_path, "rb"))
        self.labels, self.ids = meta["labels"], meta["ids"]
        self.img_dir, self.tf = img_dir, transform
        self.augmentor = augmentor

    def __len__(self): 
        return len(self.ids)

    def __getitem__(self, i):
        uid = self.ids[i]
        y = self.labels[i]
        y_tensor = torch.tensor(y, dtype=torch.long)

        views = [f"{uid}_L_CC.png", f"{uid}_L_MLO.png", f"{uid}_R_CC.png", f"{uid}_R_MLO.png"]
        images = []

        # Read and preprocess each view
        for v in views:
            img = iio.imread(self.img_dir / v)
            
            if self.augmentor:
                img = self.augmentor(img, y_tensor) 

            img = torch.from_numpy(img).float().div(255).unsqueeze(0)  
            images.append(img)

        x = torch.cat(images, dim=0) 
        return (self.tf(x) if self.tf else x, y_tensor)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--torch-dir", type=Path,
                   default=Path("~/Desktop/nn-hw/torch_saved").expanduser())
    p.add_argument("--xls", type=Path, help="Percorso INbreast.xls")
    p.add_argument("--img-root", type=Path, help="Cartella con i file .dcm")
    p.add_argument("--out-dir", type=Path, default=Path("dataset_inbreast"))
    p.add_argument("--type", choices=["calc_mass", "mass", "patches", "inbreast", "4views"], default="inbreast")

    args = p.parse_args()

    f = DatasetFactory(args.torch_dir, args.out_dir)

    if args.type == "calc_mass":
        f.convert_pt_splits("training_images2views_whole.pt", "validation_images2views_whole.pt")
    elif args.type == "mass":
        f.convert_pt_splits("training_mass2views_whole.pt", "validation_mass2views_whole.pt")
    elif args.type == "patches":
        f.convert_pt_splits("training_patches10_2views.pt", "validation_patches10_2views.pt")
    elif args.type == "4views":
        f.convert_pt_splits("training_4views_whole_2labels.pt", "validation_4views_whole_2labels.pt",
                            view_names=["L_CC", "L_MLO", "R_CC", "R_MLO"])
    elif args.type == "inbreast":
        if not args.xls or not args.img_root:
            p.error("--xls e --img-root obbligatori per INbreast")
        f.convert_inbreast_dicom_to_png(args.xls, args.img_root)