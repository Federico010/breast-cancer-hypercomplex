import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from skimage.segmentation import mark_boundaries, slic
from lime import lime_image
import seaborn as sns
import pandas as pd
from skimage.transform import resize
from sklearn import metrics
import random
import pickle
from shutil import copyfile
import json
import cv2
import shap
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib import image as mimg
from torchvision import transforms
from dataset import CBISMass2ViewsDataset
from typing import Dict, Tuple, List


#######################
#### VISUALIZATION ####
#######################

def get_hypercomplex_name(n):
    """
    Return the name of the hypercomplex algebra based on n
    """
    names = {2: 'Complex', 4: 'Quaternion', 8: 'Octonion', 16: 'Sedenion'}

    return names.get(n, f'PHM-{n}')


def plot_stacked(ax, labels, counts, width=0.35, title=""):
    """
    Plot a stacked bar chart.
    """
    V = {k: np.array(v) for k, v in counts.items()}
    totals = sum(V.values())

    if len(labels) == 1:
        x_pos = [0, 1, 2]
        visible = [False, True, False]
        for k in V:
            V[k] = np.array([0, V[k][0], 0])
        totals = np.array([0, totals[0], 0]) # type: ignore
        tick_labels = ["", labels[0], ""]
        label_names = ["", labels[0], ""]
    else:
        x_pos = np.arange(len(labels))
        visible = [True] * len(labels)
        tick_labels = labels
        label_names = labels

    dataset_colors = {
        "patches": "#e41a1c",        
        "mass": "#1f77b4",           
        "mass+calc": "#ff7f0e",      
        "inbreast": "#2ca02c",       
        "inbreast4views": "#9467bd", 
    }

    # Function to get color with transparency based on split
    def get_color(dataset_name, split):
        base = dataset_colors.get(dataset_name, "#bbbbbb")
        return to_rgba(base, alpha=1.0 if split == "train" else 0.4)

    bottom = np.zeros(len(x_pos))

    for split, vals in V.items():
        bar_colors = [get_color(label_names[i], split) for i in range(len(x_pos))]
        bars = ax.bar(x_pos, vals, width=width, label=split, bottom=bottom, color=bar_colors)
        bottom += vals

    for x, t, show in zip(x_pos, totals, visible): # type: ignore
        if show:
            ax.text(x, t + max(totals) * 0.02, f"{int(t)}", ha="center", va="bottom", fontsize=9) # type: ignore

    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels, rotation=15)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(totals) * 1.15) # type: ignore


def plot_two(dataset, dataset_name=None, index=0):
    """
    Visualize images from 2-view or 4-view datasets.
    """
    img, _ = dataset[index]
    img = img.cpu()
    num_views = img.shape[0]

    fig, axes = plt.subplots(1, num_views, figsize=(3 * num_views, 3))

    if num_views == 1:
        axes = [axes]

    for i in range(num_views):
        ax = axes[i] # type: ignore
        ax.imshow(img[i], cmap="gray", interpolation="none")
        ax.axis("off")
        
        name = dataset_name[i] if isinstance(dataset_name, (list, tuple)) else dataset_name
        if name:
            ax.text(0.5, -0.12, name, transform=ax.transAxes,
                    ha="center", va="top", fontsize=10, color="white", style="italic")

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.05, hspace=0)
    fig.patch.set_facecolor("black")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, labels=("Benign", "Malignant"), return_matrix=False):
    """
    Plot confusion matrix for binary classification (single or double view).
    Usage:
        - For 2-view models:
            plot_confusion_matrix(y_true, y_pred)
        - For 4-view models:
            plot_confusion_matrix((y_true_left, y_true_right), (y_pred_left, y_pred_right))
    """

    def _plot(cm, title):
        plt.figure(figsize=(4, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, cbar=False)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    # === 2-view ===
    if isinstance(y_true, (list, np.ndarray)) and isinstance(y_pred, (list, np.ndarray)):
        cm = metrics.confusion_matrix(y_true, y_pred, labels=[0, 1])
        _plot(cm, "Confusion Matrix")
        return cm if return_matrix else None

    # === 4-view ===
    elif isinstance(y_true, (tuple, list)) and isinstance(y_pred, (tuple, list)) and len(y_true) == 2:
        y_true_left, y_true_right = y_true
        y_pred_left, y_pred_right = y_pred

        cm_left = metrics.confusion_matrix(y_true_left, y_pred_left, labels=[0, 1])
        cm_right = metrics.confusion_matrix(y_true_right, y_pred_right, labels=[0, 1])

        _plot(cm_left, "Confusion Matrix - Left Breast")
        _plot(cm_right, "Confusion Matrix - Right Breast")

        return (cm_left, cm_right) if return_matrix else None

    else:
        raise ValueError("Input must be (y_true, y_pred) for 2-view or ((y_true_L, y_true_R), (y_pred_L, y_pred_R)) for 4-view.")
    

def plot_roc_curve(y_true, y_score):
    """
    Plot ROC curve for binary classification.
    - If input is a tuple: assumed to be (left, right) and plots both curves.
    - If input is a single array: plots one curve.
    """
    plt.figure()
    
    if isinstance(y_true, tuple) and isinstance(y_score, tuple):
        for side, yt, ys, color in zip(["Left", "Right"], y_true, y_score, ["blue", "red"]):
            fpr, tpr, _ = metrics.roc_curve(yt, ys)
            auc = metrics.auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{side} (AUC = {auc:.2f})", color=color)
    else:
        fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
        auc = metrics.auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.2f})", color="blue")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_pr_curve(y_true, y_score):
    """
    Plot PR curve for binary classification.
    - Handles both 2-view and 4-view (tuple) input.
    """
    plt.figure()

    if isinstance(y_true, tuple) and isinstance(y_score, tuple):
        for side, yt, ys, color in zip(["Left", "Right"], y_true, y_score, ["blue", "red"]):
            precision, recall, _ = metrics.precision_recall_curve(yt, ys)
            ap = metrics.average_precision_score(yt, ys)
            plt.plot(recall, precision, label=f"{side} (AP = {ap:.2f})", color=color)
    else:
        precision, recall, _ = metrics.precision_recall_curve(y_true, y_score)
        ap = metrics.average_precision_score(y_true, y_score)
        plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})", color="blue")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_score_distributions(y_true, y_score):
    """
    Plot score distributions for benign/malignant cases.
    - Handles both 2-view and 4-view (tuple) input.
    """
    plt.figure()

    if isinstance(y_true, tuple) and isinstance(y_score, tuple):
        for side, yt, ys, color in zip(["Left", "Right"], y_true, y_score, ["blue", "red"]):
            sns.histplot(ys[np.array(yt) == 0], color=color, label=f"{side} - Benign", kde=True, stat="density", alpha=0.5)
            sns.histplot(ys[np.array(yt) == 1], color=color, label=f"{side} - Malignant", kde=True, stat="density", alpha=0.8, linestyle="--")
    else:
        sns.histplot(y_score[np.array(y_true) == 0], color="blue", label="Benign", kde=True, stat="density")
        sns.histplot(y_score[np.array(y_true) == 1], color="red", label="Malignant", kde=True, stat="density")

    plt.title("Distribution of Prediction Scores")
    plt.xlabel("Score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_model_comparison_barplot(metrics_dict: dict):
    """
    Plot a bar chart comparing different models across various metrics.
    """
    df = pd.DataFrame(metrics_dict).T
    df.plot(kind="bar", figsize=(10, 5))
    plt.ylabel("Metric Value")
    plt.title("Comparison of Models Across Metrics")
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    plt.tight_layout()
    plt.show()


def plot_training_curves(train_losses, val_losses, val_loss_left=None, val_loss_right=None):
    """
    Plot training and validation loss curves, including optional left/right validation losses.
    """
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    
    if val_loss_left is not None:
        plt.plot(val_loss_left, label="Val Loss Left", linestyle='--')
    if val_loss_right is not None:
        plt.plot(val_loss_right, label="Val Loss Right", linestyle='--')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def save_training_log(metrics_dict: dict, save_path: str | Path, model_weights_path: str | Path, format: str = "csv"):
    """
    Saves training data in CSV or JSON format, including the model path.
    """
    save_path = Path(save_path).with_suffix(f".{format}")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(metrics_dict)
    df.index.name = "epoch"

    if format == "csv":
        df["model_path"] = str(model_weights_path)
        df.to_csv(save_path)
    elif format == "json":
        log = df.to_dict(orient="index")
        metadata = {"model_path": str(model_weights_path)}
        result = {"log": log, "meta": metadata}
        with open(save_path, "w") as f:
            json.dump(result, f, indent=4)
    else:
        raise ValueError("Unsupported format. Use 'csv' or 'json'.")
    
    print(f"Training log saved to: {save_path}")


def save_test_results(metrics: Dict[str, float], save_path: str | Path, model_weights_path: str | Path, 
                      dataset_name: str = "Unknown", format: str = "csv"):
    """
    Saves test results in CSV or JSON format.
    """
    save_path = Path(save_path).with_suffix(f".{format}")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "csv":
        row = {**metrics, "model_path": str(model_weights_path), "dataset": dataset_name}
        df = pd.DataFrame([row])
        df.to_csv(save_path, index=False)

    elif format == "json":
        metrics_with_meta = {
            "metrics": metrics,
            "model_path": str(model_weights_path),
            "dataset": dataset_name
        }
        with open(save_path, "w") as f:
            json.dump(metrics_with_meta, f, indent=4)

    else:
        raise ValueError("Unsupported format. Use 'csv' or 'json'.")

    print(f"Test log saved to: {save_path}")


# Function to generate attention maps
def generate_attention_maps(
    model_class,
    model_path: str,
    dataset_train_path: Path,
    dataset_val_path: Path,
    output_dir: Path,
    batch_size: int = 1,
    device: str = "cuda"
):
    """
    Generate attention maps for both train and val datasets.
    """
    def _generate_for_split(split_name, dataset_path):
        out_dir = os.path.join(output_dir, split_name)
        os.makedirs(out_dir, exist_ok=True)
        if any(os.scandir(out_dir)):
            print(f"[INFO] Skipping {split_name}: maps already exist in {out_dir}")
            return

        transform = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.Normalize(mean=[0.5, 0.5], std=[0.5, 0.5])
        ])

        dataset = CBISMass2ViewsDataset(dataset_path, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        model = model_class()
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device).eval()

        with torch.no_grad():
            for i, (x_batch, _) in enumerate(loader):
                uids = dataset.ids[i * batch_size : (i + 1) * batch_size]
                x_batch = x_batch.to(device)
                logits, attn_maps = model(x_batch, return_attn=True)

                for j in range(len(uids)):
                    uid = int(uids[j])
                    attn_map = attn_maps[j].cpu().numpy()
                    attn_map = (attn_map - attn_map.min()) / (attn_map.max() + 1e-8)

                    # Split the attention map into CC and MLO
                    h = attn_map.shape[0] // 2
                    attn_cc, attn_mlo = attn_map[:h], attn_map[h:]

                    # Resize to match image size
                    attn_cc = resize(attn_cc, (600, 500), preserve_range=True)
                    attn_mlo = resize(attn_mlo, (600, 500), preserve_range=True)

                    mimg.imsave(os.path.join(out_dir, f"attn_{uid:04d}_CC.png"), attn_cc, cmap="jet") # type: ignore
                    mimg.imsave(os.path.join(out_dir, f"attn_{uid:04d}_MLO.png"), attn_mlo, cmap="jet") # type: ignore

    _generate_for_split("train", dataset_train_path)
    _generate_for_split("val", dataset_val_path)


def load_weights(model, weights_path: str, device: str = "cuda"):
    """
    Load weights into the model. Every tensor of the model must come from the checkpoint: a silent partial load
    leaves random layers behind (an explanation of such a model explains noise).
    """
    state_dict = torch.load(weights_path, map_location=device)
    model_dict = model.state_dict()
    filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.size() == model_dict[k].size()}
    missing = [k for k in model_dict if k not in filtered_dict]
    if missing:
        raise ValueError(f"{weights_path} does not fit {type(model).__name__}: {len(missing)} of {len(model_dict)} "
                         f"tensors missing or of another shape (first: {missing[0]})")
    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    
    return model


class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        """
        alpha: weight for the minority class (e.g., 2.7)
        gamma: how much to penalize wrong predictions (e.g., 2.0)
        reduction: 'mean', 'sum' or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: [B, C] logits (no softmax!)
        targets: [B] class indices
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')  
        pt = torch.exp(-ce_loss)  # prob of true class
        # Giving more weight to hard samples
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss  


########################
#### EXPLAINABILITY ####
########################

#### SHAP ####

def compute_shap_values(
    model,
    dataset_path: str,
    weights_path: str,
    num_background: int = 100,
    num_samples_to_explain: int = 10,
    device: str = "cuda"
) -> Tuple[list, torch.Tensor]:
    """
    Computes SHAP values with GradientExplainer for a given model.
    SHAP is useful for understanding how much each feature contributes to the prediction.
    """
    # Load dataset
    dataset = CBISMass2ViewsDataset(Path(dataset_path))
    small_dataset = torch.stack([dataset[i][0] for i in range(min(num_background, len(dataset)))])
    small_dataset = small_dataset.float().to(device)

    # Load weights
    load_weights(model, weights_path, device)
    model.eval()

    # SHAP explainer
    explainer = shap.GradientExplainer(model, small_dataset)

    # Subset for explanation
    x_test = small_dataset[:num_samples_to_explain]

    # Compute SHAP
    shap_values = explainer.shap_values(x_test)

    return shap_values, x_test # type: ignore

def plot_shap_all_classes(shap_values: np.ndarray, images: torch.Tensor):
    """
    Plot SHAP values channel by channel for each class.
    """
    imgs = images.cpu().numpy()
    N, C, H, W = imgs.shape
    num_classes = shap_values.shape[-1]

    # Plot SHAP values
    for i in range(N):
        for class_idx in range(num_classes):
            fig, axs = plt.subplots(1, C, figsize=(6 * C, 6))
            if C == 1:
                axs = [axs]
            for c in range(C):
                axs[c].imshow(imgs[i, c], cmap="gray")
                axs[c].imshow(shap_values[i, c, :, :, class_idx], cmap="seismic", alpha=0.6)
                axs[c].set_title(f"Img {i}, Ch {c}, Class {class_idx}")
                axs[c].axis("off")
            plt.tight_layout()
            plt.show()

def plot_shap_summary(shap_values: List[np.ndarray], class_idx: int = 0, plot_bar: bool = True):
    """
    Plot SHAP summary (mean/image) per channel for a given class.
    """
    channel_importance = np.abs(shap_values).mean(axis=(2, 3))
    class_importance = channel_importance[:, :, class_idx] 
    shap.summary_plot(
        class_importance,
        features=np.arange(class_importance.shape[1]),
        plot_type="bar" if plot_bar else "dot"
    )


#### LIME ####

def model_predict_lime(images: np.ndarray, model, device="cuda") -> np.ndarray:
    """
    Classifier for LIME. `images` are side-by-side views (N, H, 2W, 3) as LIME passes them: the left half is CC,
    the right half MLO. They are split back into the two input channels and the class probabilities are returned
    (LIME fits its local linear model to probabilities, not to logits).
    """
    model.eval()
    x = torch.tensor(images[..., 0], dtype=torch.float32)            # gray: the 3 RGB copies are equal
    w = x.shape[2] // 2
    x = torch.stack([x[:, :, :w], x[:, :, w:]], dim=1).to(device)    # (N, 2, H, W)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    return probs.cpu().numpy()


def lime_segments(image: np.ndarray, n_segments: int = 40) -> np.ndarray:
    """SLIC superpixels computed on each view separately, so a superpixel never spans CC and MLO."""
    gray = image[..., 0] if image.ndim == 3 else image
    w = gray.shape[1] // 2
    left = slic(gray[:, :w], n_segments=n_segments, compactness=0.1, channel_axis=None, start_label=0)
    right = slic(gray[:, w:], n_segments=n_segments, compactness=0.1, channel_axis=None, start_label=0)
    return np.hstack([left, right + left.max() + 1])


def explain_with_lime(image_tensor, model, num_classes=2, num_samples=3000, device="cuda"):
    """
    LIME explanation for one two-view input (2, H, W). The views are laid side by side, perturbed with superpixels
    of their own, and fed back to the model as two channels. Returns the explanation and the side-by-side image.
    """
    x = image_tensor.detach().cpu().float().numpy()
    img_lime = np.hstack([x[0], x[1]])                                # (H, 2W), values as the model sees them

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_lime,
        lambda imgs: model_predict_lime(imgs, model, device),
        top_labels=num_classes,
        hide_color=0,
        num_samples=num_samples,
        segmentation_fn=lime_segments
    )

    return explanation, img_lime

def visualize_lime_explanation(explanation, img_lime, model, device="cuda"):
    """
    Superpixels that push towards the predicted class (CC left, MLO right) and the weight of every superpixel.
    """
    top_label = explanation.top_labels[0]
    _, mask = explanation.get_image_and_mask(label=top_label, positive_only=True, num_features=5, hide_rest=False)

    plt.figure(figsize=(10, 6))
    plt.imshow(img_lime, cmap="gray")
    plt.imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.45)
    plt.title(f"Top 5 superpixels for class {top_label} (CC left, MLO right)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    features, weights = zip(*explanation.local_exp[top_label])
    weights = np.array(weights) / (np.abs(weights).max() + 1e-8)
    plt.figure(figsize=(8, 4))
    plt.bar(features, weights)
    plt.xlabel("Superpixel index")
    plt.ylabel(f"Normalized contribution to class {top_label}")
    plt.title("LIME feature contributions (normalized)")
    plt.show()

    probs = model_predict_lime(np.repeat(img_lime[None, ..., None], 3, axis=-1), model, device)
    print("Model probabilities:", probs, "| predicted class:", top_label)

def plot_lime_explanation(explanation, img_lime, model_predict_fn=None):
    """
    Visualizes LIME explanations as normalized contributions for superpixels.
    """
    # Top predicted label 
    top_label = explanation.top_labels[0]
    local_exp = explanation.local_exp[top_label]

    # Dictionary {superpixel: normalized weight}
    dict_exp = dict(local_exp)
    weights = np.array(list(dict_exp.values()))
    if len(weights) > 0:
        weights /= (np.abs(weights).max() + 1e-8)  # normalize to [-1, 1]
        dict_exp = {k: w for k, w in zip(dict_exp.keys(), weights)}  # put back normalized weights

    # Segmentation and contribution map
    segments = explanation.segments
    contrib_map = np.zeros(segments.shape)
    for sp_idx, weight in dict_exp.items():
        contrib_map[segments == sp_idx] = weight

    # Visualization
    vmax = np.max(np.abs(contrib_map)) if np.max(np.abs(contrib_map)) > 0 else 1.0
    img_combined = img_lime if img_lime.ndim == 2 else img_lime.mean(axis=2)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(img_combined, cmap="gray")
    plt.imshow(contrib_map, cmap="seismic", alpha=0.5, vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Normalized contribution weight")
    plt.title(f"LIME contributions for class {top_label}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mark_boundaries(img_combined, segments)) # type: ignore
    plt.imshow(contrib_map, cmap="seismic", alpha=0.5, vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Normalized contribution weight")
    plt.title("Superpixels with contribution overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Debug 
    if model_predict_fn is not None:
        print("Model predictions (probs):", model_predict_fn(np.repeat(img_lime[None, ..., None], 3, axis=-1)))
        print("Predicted class:", top_label)


#### GRAD-CAM ####

def visualize_batch_with_heatmaps(model_cam, dataloader, device, n=4):
    """
    Visualize n images with their respective Grad-CAM maps superimposed.
    Return the regions of the image that pushed the model towards a certain class.
    Use the gradients of the target class with respect to the feature maps of the last convolutional layer.
    """
    model_cam.eval()
    images, _ = next(iter(dataloader))  
    images = images.to(device)
    n = min(n, images.size(0))

    for idx in range(n):
        image = images[idx:idx+1]  

        # Forward
        pred = model_cam(image)
        target_class = pred.argmax(dim=1).item()

        # Backward
        model_cam.zero_grad()
        pred[:, target_class].backward()

        # Gradients and activations
        gradients = model_cam.get_activations_gradient()
        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
        activations = model_cam.get_activations(image).detach()

        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = torch.clamp(heatmap, min=0)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        heatmap = heatmap.cpu().numpy()

        # Resize heatmap
        H, W = image.shape[2], image.shape[3]
        heatmap_resized = cv2.resize(heatmap, (W, H))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET) # type: ignore

        # Plot
        fig, ax = plt.subplots(3, 2, figsize=(8, 10))

        # Original views
        ax[0,0].imshow(images[idx,0].cpu(), cmap="gray"); ax[0,0].set_title("Original View 1"); ax[0,0].axis("off")
        ax[0,1].imshow(images[idx,1].cpu(), cmap="gray"); ax[0,1].set_title("Original View 2"); ax[0,1].axis("off")

        # Heatmap alone
        ax[1,0].imshow(heatmap_resized, cmap="jet"); ax[1,0].set_title("Heatmap"); ax[1,0].axis("off")
        ax[1,1].imshow(heatmap_resized, cmap="jet"); ax[1,1].axis("off")

        # Superimposed views
        for j in range(2):
            img_gray = images[idx,j].cpu().numpy()
            img_gray = cv2.cvtColor(np.uint8(255 * img_gray / img_gray.max()), cv2.COLOR_GRAY2BGR) # type: ignore
            superimposed = cv2.addWeighted(img_gray, 0.6, heatmap_color, 0.4, 0)
            ax[2,j].imshow(cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB))
            ax[2,j].set_title(f"Superimposed View {j+1}")
            ax[2,j].axis("off")

        plt.tight_layout()
        plt.show()