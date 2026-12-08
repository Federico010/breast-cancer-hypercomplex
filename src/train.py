import torch
from tqdm import tqdm
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn import metrics
from  torch.optim import Optimizer
from typing import Dict, Tuple
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)


# 2 VIEWS
class TrainNetwork(nn.Module):
    """
    Trainer class for the network.
    """
    def __init__(self, model, train_loader: DataLoader, val_loader: DataLoader, 
                 criterion: nn.Module, optimizer: Optimizer, device: str, patience: int, save_path: str):
        super(TrainNetwork, self).__init__()

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.patience = patience
        self.save_path = save_path
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.early_stop_counter = 0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracy = []
        self.val_f1 = []
        self.val_auc = []

    def train(self, epochs, unfreeze_epoch=None):
        backbone_unfrozen = False

        for epoch in range(epochs):
            # Unfreeze backbone
            if not backbone_unfrozen and unfreeze_epoch is not None and epoch >= unfreeze_epoch:
                if hasattr(self.model, 'backbone'):
                    for param in self.model.backbone.parameters():
                        param.requires_grad = True
                    self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
                    backbone_unfrozen = True
                    print(f"Backbone unfrozen at epoch {epoch+1} with lr=1e-4")

            self.model.train()
            running_train_loss = 0.0
            train_loop = tqdm(self.train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")

            for images, labels in train_loop:
                images, labels = images.to(self.device), labels.to(self.device)
                # Forward pass
                self.optimizer.zero_grad()
                preds = self.model(images)
                loss = self.criterion(preds, labels)
                # Backward pass
                loss.backward()
                self.optimizer.step()
                running_train_loss += loss.item()
                train_loop.set_postfix(loss=loss.item())

            avg_train_loss = running_train_loss / len(self.train_loader)
            avg_val_loss, acc, auc, f1 = self.evaluate()

            self.train_losses.append(avg_train_loss)
            self.val_losses.append(avg_val_loss)
            self.val_accuracy.append(acc)
            self.val_f1.append(f1)
            self.val_auc.append(auc)

            torch.save(self.model.state_dict(), self.save_path.replace(".pth", f"model_epoch{epoch+1}.pth"))

            # Early stopping logic
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self.best_val_acc = acc
                self.best_auc = auc
                self.best_f1 = f1
                self.best_epoch = epoch + 1
                self.early_stop_counter = 0
                torch.save(self.model.state_dict(), self.save_path.replace(".pth", f"best_model.pth"))
                print(f"Saved new best model with val loss: {avg_val_loss:.4f}")
            else:
                self.early_stop_counter += 1
                print(f"No improvement. Early stop counter: {self.early_stop_counter}/{self.patience}")
                if self.early_stop_counter >= self.patience:
                    print("Early stopping triggered.")
                    break

            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | Accuracy: {acc:.2f}% | AUC: {auc:.4f} | F1: {f1:.4f}")

        print(f"Final Best Model: {self.best_val_loss:.4f} val loss, {self.best_val_acc:.4f} val accuracy, {self.best_f1:.4f} F1 score and AUC: {self.best_auc:.4f} at epoch {self.best_epoch}")

        return (self.train_losses, self.val_losses, self.val_accuracy, self.val_f1, self.val_auc)

    def evaluate(self):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                # Forward pass
                preds = self.model(images)
                loss = self.criterion(preds, labels)
                total_loss += loss.item()
                all_preds.append(preds)
                all_labels.append(labels)

        # Concatenate all predictions and labels
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        # Return predictions and labels with argmax
        predicted_classes = torch.argmax(all_preds, dim=1)
        accuracy = (predicted_classes == all_labels).float().mean().item() * 100

        # Compute AUC and F1 only if possible
        try:
            num_classes = all_preds.shape[1]

            if num_classes == 2:
                # Binary classification
                probs_class1 = torch.softmax(all_preds, dim=1)[:, 1]
                auc = metrics.roc_auc_score(all_labels.cpu().numpy(), probs_class1.cpu().numpy())
            else:
                # Multi-class classification
                probs = torch.softmax(all_preds, dim=1).cpu().numpy()
                auc = metrics.roc_auc_score(all_labels.cpu().numpy(), probs, multi_class='ovr')

            f1 = metrics.f1_score(all_labels.cpu().numpy(), predicted_classes.cpu().numpy(), average='macro')

        except Exception as e:
            print(f"[WARNING] Skipping AUC/F1 computation due to: {e}")
            auc = f1 = 0.0

        return total_loss / len(self.val_loader), accuracy, auc, f1


### TRAIN CLASS 4 VIEWS ###
class TrainNetwork4Views(nn.Module):
    """
    Trainer class for the 4-views network.
    """
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, 
                 criterion: nn.Module, optimizer: Optimizer, device: str, patience: int, save_path: str):
        super(TrainNetwork4Views, self).__init__()

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.patience = patience
        self.save_path = save_path
        self.best_val_loss = float('inf')
        self.best_val_loss_left = float('inf')
        self.best_val_loss_right = float('inf')
        self.best_epoch = 0
        self.early_stop_counter = 0
        self.best_acc_left = 0.0
        self.best_acc_right = 0.0
        self.best_auc_left = 0.0
        self.best_auc_right = 0.0
        self.best_f1_left = 0.0
        self.best_f1_right = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_acc_left = []
        self.val_acc_right = []
        self.val_auc_left = []
        self.val_auc_right = []
        self.val_f1_left = []
        self.val_f1_right = []
        self.val_loss_left = []
        self.val_loss_right = []

    def train(self, epochs, unfreeze_epoch=None):
        backbone_unfrozen = False

        for epoch in range(epochs):
            # Unfreeze backbone
            if not backbone_unfrozen and unfreeze_epoch is not None and epoch >= unfreeze_epoch:
                for param in self.model.parameters():
                    param.requires_grad = True
                self.optimizer = torch.optim.Adam(
                    filter(lambda p: p.requires_grad, self.model.parameters()), lr=1e-4
                )
                backbone_unfrozen = True
                print(f"Backbone unfrozen at epoch {epoch+1} with lr=1e-4")

            self.model.train()
            # Separate losses for left and right views
            running_loss_left = 0.0
            running_loss_right = 0.0
            train_loop = tqdm(self.train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")

            for images, labels in train_loop:
                images = images.to(self.device)
                # Add channel dimension if missing
                if images.dim() == 4:
                    images = images.unsqueeze(2)
                labels = labels.to(self.device).long()
                # Separate labels for left and right views
                left_label = labels[:, 0]
                right_label = labels[:, 1]

                self.optimizer.zero_grad()

                # Forward pass
                left_input  = torch.cat([images[:, 0], images[:, 1]], dim=1)
                right_input = torch.cat([images[:, 2], images[:, 3]], dim=1)

                left_pred, right_pred = self.model(left_input, right_input)

                # Compute losses for both breasts and average
                loss_left = self.criterion(left_pred, left_label)
                loss_right = self.criterion(right_pred, right_label)
                loss = (loss_left + loss_right) / 2

                # Backward pass
                loss.backward()
                self.optimizer.step()
                running_loss_left += loss_left.item()
                running_loss_right += loss_right.item()
                train_loop.set_postfix(loss=loss.item())

            # Compute average losses
            avg_loss_left = running_loss_left / len(self.train_loader)
            avg_loss_right = running_loss_right / len(self.train_loader)
            avg_train_loss = (avg_loss_left + avg_loss_right) / 2

            val_loss, val_loss_left, val_loss_right, acc_left, acc_right, auc_left, auc_right, f1_left, f1_right = self.evaluate()

            # Save metrics
            self.train_losses.append(avg_train_loss)
            self.val_losses.append(val_loss)
            self.val_loss_left.append(val_loss_left)
            self.val_loss_right.append(val_loss_right)
            self.val_acc_left.append(acc_left)
            self.val_acc_right.append(acc_right)
            self.val_auc_left.append(auc_left)
            self.val_auc_right.append(auc_right)
            self.val_f1_left.append(f1_left)
            self.val_f1_right.append(f1_right)

            # Save model
            torch.save(self.model.state_dict(), self.save_path.replace(".pth", f"model_epoch{epoch+1}.pth"))

            improved_left = val_loss_left < self.best_val_loss_left
            improved_right = val_loss_right < self.best_val_loss_right

            # Early stopping logic
            if improved_left or improved_right:
                if improved_left:
                    self.best_val_loss_left = val_loss_left
                if improved_right:
                    self.best_val_loss_right = val_loss_right

                self.best_acc_left = acc_left
                self.best_acc_right = acc_right
                self.best_auc_left = auc_left
                self.best_auc_right = auc_right
                self.best_f1_left = f1_left
                self.best_f1_right = f1_right
                self.best_epoch = epoch + 1
                self.early_stop_counter = 0

                torch.save(self.model.state_dict(), self.save_path.replace(".pth", f"best_model.pth"))
                print(f"Saved new best model with avg accuracy: {(acc_left + acc_right)/2:.2f}%")

            else:
                self.early_stop_counter += 1
                print(f"No improvement: Early stop counter: {self.early_stop_counter}/{self.patience}")
                if self.early_stop_counter >= self.patience:
                    print("Early stopping triggered.")
                    break

        print(f"Final Best Model: Val Accuracy {self.best_acc_left:.2f}% | {self.best_acc_right:.2f}% (sx | dx), "
              f"F1 score {self.best_f1_left:.4f} | {self.best_f1_right:.4f} (sx | dx) and "
              f"AUC {self.best_auc_left:.4f} | {self.best_auc_right:.4f} (sx | dx) at epoch {self.best_epoch}")

        return self.train_losses, self.val_losses, self.val_acc_left, self.val_acc_right, self.val_f1_left, self.val_f1_right, self.val_auc_left, self.val_auc_right

    def evaluate(self):
        self.model.eval()
        total_loss = 0.0
        total_loss_left = 0.0
        total_loss_right = 0.0
        all_preds_left, all_preds_right = [], []
        all_labels_left, all_labels_right = [], []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                # Add channel dimension if missing
                if images.dim() == 4:
                    images = images.unsqueeze(2)

                labels = labels.to(self.device).long()
                # Separate labels for left and right views
                left_label = labels[:, 0]
                right_label = labels[:, 1]

                # Forward pass
                left_input = torch.cat([images[:, 0], images[:, 1]], dim=1)
                right_input = torch.cat([images[:, 2], images[:, 3]], dim=1)

                left_pred, right_pred = self.model(left_input, right_input)

                loss_left = self.criterion(left_pred, left_label)
                loss_right = self.criterion(right_pred, right_label)
                total_loss_left += loss_left.item()
                total_loss_right += loss_right.item()
                loss = (loss_left + loss_right) / 2
                total_loss += loss.item()

                all_preds_left.append(left_pred)
                all_preds_right.append(right_pred)
                all_labels_left.append(left_label)
                all_labels_right.append(right_label)

        # Concatenate predictions and labels
        left_preds = torch.cat(all_preds_left)
        right_preds = torch.cat(all_preds_right)
        left_labels = torch.cat(all_labels_left)
        right_labels = torch.cat(all_labels_right)

        # Compute probabilities and class predictions
        left_probs = torch.softmax(left_preds, dim=1)
        right_probs = torch.softmax(right_preds, dim=1)

        left_cls = left_probs.argmax(dim=1)
        right_cls = right_probs.argmax(dim=1)

        acc_left = (left_cls == left_labels).float().mean().item()
        acc_right = (right_cls == right_labels).float().mean().item()

        try:
            auc_left = metrics.roc_auc_score(left_labels.cpu(), left_probs[:, 1].cpu())
            auc_right = metrics.roc_auc_score(right_labels.cpu(), right_probs[:, 1].cpu())

            f1_left = metrics.f1_score(left_labels.cpu(), left_cls.cpu(), average='macro')
            f1_right = metrics.f1_score(right_labels.cpu(), right_cls.cpu(), average='macro')
        except Exception as e:
            print(f"[WARNING] Skipping AUC/F1 computation due to: {e}")
            auc_left = auc_right = f1_left = f1_right = 0.0

        avg_loss_left = total_loss_left / len(self.val_loader)
        avg_loss_right = total_loss_right / len(self.val_loader)
        avg_loss = (avg_loss_left + avg_loss_right) / 2

        print(f"[VAL LOSS] Left: {avg_loss_left:.4f} | Right: {avg_loss_right:.4f} | Avg: {avg_loss:.4f}")
        print(f"Left acc: {acc_left*100:.4f}% | Right acc: {acc_right*100:.4f}%")
        print(f"AUC Left: {auc_left:.4f} | AUC Right: {auc_right:.4f}")
        print(f"F1 Left: {f1_left:.4f} | F1 Right: {f1_right:.4f}")
    
        return avg_loss, avg_loss_left, avg_loss_right, acc_left * 100, acc_right * 100, auc_left, auc_right, f1_left, f1_right


### TESTING ###
class TestModel(nn.Module):
    """
    Test class for the network.
    """
    def __init__(self, model: nn.Module, model_path: str, test_dataloader: DataLoader,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super(TestModel, self).__init__()

        self.device = device
        self.model = model.to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.test_loader = test_dataloader

    def evaluate(self, verbose: bool = True) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        all_labels, all_scores, all_preds = [], [], []

        with torch.no_grad():
            bar = tqdm(self.test_loader, desc="Testing", leave=False)
            for batch in bar:
                x, y = batch
                x = x.to(self.device).float()
                y = y.to(self.device).long()

                logits = self.model(x)
                # Compute probabilities and predictions
                if logits.shape[-1] == 1:
                    # Binary classification
                    scores = torch.sigmoid(logits.view(-1))
                    preds = (scores >= 0.5).long()
                else:
                    # Multi-class classification
                    probs = torch.softmax(logits, dim=1)
                    scores = probs[:, 1]
                    preds = probs.argmax(dim=1)

                all_labels.append(y.cpu().numpy())
                all_scores.append(scores.cpu().numpy())
                all_preds.append(preds.cpu().numpy())

        y_true = np.concatenate(all_labels)
        y_score = np.concatenate(all_scores)
        y_pred = np.concatenate(all_preds)

        return self.compute_metrics(y_true, y_score, y_pred, verbose), y_true, y_pred, y_score

    def compute_metrics(self, y_true, y_score, y_pred, verbose: bool = True) -> Dict[str, float]:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, zero_division=0)
        }

        try:
            metrics["auc"] = roc_auc_score(y_true, y_score)
        except:
            metrics["auc"] = float("nan")

        try:
            metrics["ap"] = average_precision_score(y_true, y_score)
        except:
            metrics["ap"] = float("nan")

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        metrics["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

        try:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            idx = np.argmax(tpr >= 0.95)
            metrics["fpr@tpr=95"] = fpr[idx] if tpr[idx] >= 0.95 else float("nan")
        except:
            metrics["fpr@tpr=95"] = float("nan")

        if verbose:
            print("\n--- Evaluation Metrics ---")
            for k, v in metrics.items():
                print(f"{k:15}: {v:.4f}" if np.isfinite(v) else f"{k:15}: N/A")

        return metrics
    

### TEST MODEL 4 VIEWS ###
class TestModel4Views(nn.Module):
    """
    Test class for the 4-views network with separate predictions for left and right.
    """
    def __init__(self, model: nn.Module, model_path: str, test_dataloader: DataLoader,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super(TestModel4Views, self).__init__()

        self.device = device
        self.model = model.to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.test_loader = test_dataloader

    def evaluate(self, verbose: bool = True) -> Tuple[Dict[str, float], Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        all_labels_left, all_scores_left, all_preds_left = [], [], []
        all_labels_right, all_scores_right, all_preds_right = [], [], []

        with torch.no_grad():
            bar = tqdm(self.test_loader, desc="Testing (4 Views)", leave=False)
            for batch in bar:
                x, y = batch  # x: [B, 4, H, W], y: [B, 2]
                x = x.to(self.device).float()
                y = y.to(self.device).long()

                # Split into left and right views
                x_left, x_right = x[:, :2], x[:, 2:]  # Split views
                y_left, y_right = y[:, 0], y[:, 1]

                out_left, out_right = self.model(x_left, x_right)

                # Compute probabilities and predictions
                probs_left = torch.softmax(out_left, dim=1)
                scores_left = probs_left[:, 1]
                preds_left = probs_left.argmax(dim=1)

                probs_right = torch.softmax(out_right, dim=1)
                scores_right = probs_right[:, 1]
                preds_right = probs_right.argmax(dim=1)

                all_labels_left.append(y_left.cpu().numpy())
                all_scores_left.append(scores_left.cpu().numpy())
                all_preds_left.append(preds_left.cpu().numpy())

                all_labels_right.append(y_right.cpu().numpy())
                all_scores_right.append(scores_right.cpu().numpy())
                all_preds_right.append(preds_right.cpu().numpy())

        y_true_left = np.concatenate(all_labels_left)
        y_score_left = np.concatenate(all_scores_left)
        y_pred_left = np.concatenate(all_preds_left)

        y_true_right = np.concatenate(all_labels_right)
        y_score_right = np.concatenate(all_scores_right)
        y_pred_right = np.concatenate(all_preds_right)

        metrics = {
            **self.compute_metrics(y_true_left, y_score_left, y_pred_left, side="Left", verbose=verbose),
            **self.compute_metrics(y_true_right, y_score_right, y_pred_right, side="Right", verbose=verbose)
        }

        return metrics, (y_true_left, y_pred_left, y_score_left), (y_true_right, y_pred_right, y_score_right)

    def compute_metrics(self, y_true, y_score, y_pred, side="Side", verbose: bool = True) -> Dict[str, float]:
        metrics = {}
        prefix = f"{side.lower()}_"

        metrics[prefix + "accuracy"] = accuracy_score(y_true, y_pred)
        metrics[prefix + "f1"] = f1_score(y_true, y_pred, zero_division=0)

        try:
            metrics[prefix + "auc"] = roc_auc_score(y_true, y_score)
        except:
            metrics[prefix + "auc"] = float("nan")

        try:
            metrics[prefix + "ap"] = average_precision_score(y_true, y_score)
        except:
            metrics[prefix + "ap"] = float("nan")

        try:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            metrics[prefix + "sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
            metrics[prefix + "specificity"] = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        except:
            metrics[prefix + "sensitivity"] = metrics[prefix + "specificity"] = float("nan")

        try:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            idx = np.argmax(tpr >= 0.95)
            metrics[prefix + "fpr@tpr=95"] = fpr[idx] if tpr[idx] >= 0.95 else float("nan")
        except:
            metrics[prefix + "fpr@tpr=95"] = float("nan")

        if verbose:
            print(f"\n--- Evaluation Metrics ({side}) ---")
            for k, v in metrics.items():
                print(f"{k:20}: {v:.4f}" if np.isfinite(v) else f"{k:20}: N/A")

        return metrics