import copy
import torch
import torch.nn as nn
from pathlib import Path
from HCbaselines import PHMLinear
from utils import get_hypercomplex_name
from HCbaselines import HCBasicBlock18, HCBasicBlock50, PHRefinerBlock, PHBottleneck, PHSEClassifierHead, Classifier, Encoder, EncoderShared


##################
#### PHRESNET ####
##################

## HCRESNET18 ##
class HCResNet18(nn.Module):
    def __init__(self, num_classes=2, n=4, base_channels=64, in_channels=2):
        """
        Initializes the HCResNet18 model.
        """
        super(HCResNet18, self).__init__()

        self.n = n
        self.hypercomplex_name = get_hypercomplex_name(n)
        
        # HERE WE ENSURE THAT THE BASE CHANNELS ARE DIVISIBLE BY "n"
        if base_channels % n != 0:
            base_channels = ((base_channels // n) + 1) * n
            print(f"Warning: Adjusted base_channels to {base_channels} to be divisible by n={n}")
        
        self.in_channels = base_channels

        # Normal convolution to deal with RGB images (real-valued input)
        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Basic blocks
        self.layer1 = self._make_layer(HCBasicBlock18, base_channels, 2, stride=1)
        self.layer2 = self._make_layer(HCBasicBlock18, base_channels * 2, 2, stride=2)
        self.layer3 = self._make_layer(HCBasicBlock18, base_channels * 4, 2, stride=2)
        self.layer4 = self._make_layer(HCBasicBlock18, base_channels * 8, 2, stride=2)
        
        # Average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Apply a fully connected layer
        final_features = base_channels * 8
        if num_classes % n == 0:
            self.fc = PHMLinear(n=n, in_features=final_features, out_features=num_classes)
        else:
            # Use the real valued version of the linear layer
            self.fc = nn.Linear(final_features, num_classes)
            print(f"Warning: Using regular Linear layer for final classification as num_classes={num_classes} is not divisible by n={n}")

    def _make_layer(self, block, out_channels, num_blocks, stride):

        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, self.n))
            self.in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)

        return out


## HCRESNET50 ##
class HCResNet50(nn.Module):
    def __init__(self, num_classes=2, n=4, base_channels=64, in_channels=2):
        """
        Initializes the HCResNet50 model.
        """
        super(HCResNet50, self).__init__()

        self.n = n
        self.hypercomplex_name = get_hypercomplex_name(n)

        # Base channels divisible by "n"
        if base_channels % n != 0:
            base_channels = ((base_channels // n) + 1) * n
            print(f"Warning: Adjusted base_channels to {base_channels} to be divisible by n={n}")
        
        self.in_channels = base_channels

        # Normal convolution to deal with RGB images (real-valued input)
        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Basic blocks
        self.layer1 = self._make_layer(HCBasicBlock50, base_channels, 3, stride=1)
        self.layer2 = self._make_layer(HCBasicBlock50, base_channels * 2, 4, stride=2)
        self.layer3 = self._make_layer(HCBasicBlock50, base_channels * 4, 6, stride=2)
        self.layer4 = self._make_layer(HCBasicBlock50, base_channels * 8, 3, stride=2)

        # Average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Apply a fully connected layer
        final_features = base_channels * 8 * HCBasicBlock50.expansion
        if num_classes % n == 0:
            self.fc = PHMLinear(n=n, in_features=final_features, out_features=num_classes)
        else:
            # Use the real valued version of the linear layer
            self.fc = nn.Linear(final_features, num_classes)
            print(f"Warning: Using regular Linear layer for final classification as num_classes={num_classes} is not divisible by n={n}")

    def _make_layer(self, block, out_channels, num_blocks, stride):

        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, self.n))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)

        return out


## RESNET WITH REFINER ##
class PHResNetWithRefiner(nn.Module):
    def __init__(self, weights, num_classes=2, n=2, base_channels=64):
        """
        Args:
            weights: a pre-trained encoder. If None, initializes a new Encoder.
            num_classes: number of output classes.
            n: number of channels for hypercomplex layers.
            base_channels: base number of channels for the encoder.
        """
        super().__init__()

        self.backbone = weights

        for param in self.backbone.parameters():
            param.requires_grad = False  # Backbone freezing

        # Compute the correct number of features based on the backbone type
        if isinstance(weights, HCResNet18):
            self.backbone_features = base_channels * 8
        elif isinstance(weights, HCResNet50):
            self.backbone_features = base_channels * 8 * 4
        else:
            raise ValueError(f"Unsupported backbone class: {weights}")

        # Refiner blocks
        self.refiner1 = PHRefinerBlock(self.backbone_features, n=n)
        self.refiner2 = PHRefinerBlock(self.backbone_features, n=n)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        if num_classes % n == 0:
            self.fc = PHMLinear(n=n, in_features=self.backbone_features, out_features=num_classes)
        else:
            self.fc = nn.Linear(self.backbone_features, num_classes)

    def forward(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.refiner1(x)
        x = self.refiner2(x)

        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
    

##################
#### PHYBONET ####
##################

## PHYBONET BACKBONE ##
class EncoderWithClassifier(nn.Module):
    def __init__(self, base_channels=64, num_classes=5, n=2):
        """
        Args:
            base_channels: number of base channels for the encoder.
            num_classes: number of output classes.
            n: number of channels for hypercomplex layers.
        """
        super().__init__()
        self.encoder = Encoder(in_channels=2, base_channels=base_channels, n=n)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_channels * 2, num_classes)

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)

## PHYBONET ##
class PHYBOnet(nn.Module):
    def __init__(self, weights=None, base_channels=64, num_classes=2, n=2):
        """
        Args:
            weights: a pre-trained encoder. If None, initializes a new Encoder.
            base_channels, num_classes, n
            freeze_backbone: if True sets requires_grad=False on the shared encoder.
        """
        super().__init__()

        # 2 Encoders
        if weights is not None:
            self.left_encoder = copy.deepcopy(weights)
            self.right_encoder = copy.deepcopy(weights)
        else:
            self.left_encoder = Encoder(in_channels=2, base_channels=base_channels, n=n)
            self.right_encoder = Encoder(in_channels=2, base_channels=base_channels, n=n)

        # Bottleneck
        self.bottleneck = PHBottleneck(base_channels=base_channels, n=n*2)

        # 2 Classifiers
        bottleneck_features = base_channels * 8
        self.classifier_heads = Classifier(bottleneck_features, num_classes=num_classes, n=n*2)
        
    def forward(self, left_views, right_views):
        """
        Args:
            left_views: [B, 2, H, W] - Left breast CC + MLO views
            right_views: [B, 2, H, W] - Right breast CC + MLO views
        Returns:
            left_pred: [B, num_classes] - Left breast prediction
            right_pred: [B, num_classes] - Right breast prediction
        """
        left_features = self.left_encoder(left_views)
        right_features = self.right_encoder(right_views)
        bottleneck_features = self.bottleneck(left_features, right_features)
        left_pred, right_pred = self.classifier_heads(bottleneck_features)

        return left_pred, right_pred


##################
#### PHYSENET ####
##################

## PHYSENET BACKBONE ##
class EncoderSharedWithClassifier(nn.Module):
    def __init__(self, base_channels=64, num_classes=5, n=2):
        """
        Args:
            base_channels: number of base channels for the encoder.
            num_classes: number of output classes.
            n: number of channels for hypercomplex layers.
        """
        super().__init__()
        self.encoder = EncoderShared(in_channels=2, base_channels=base_channels, n=n)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(base_channels * 8, num_classes)

    def forward(self, x):
        x = self.encoder(x)        # [B, C, H, W]
        x = self.pool(x)           # [B, C, 1, 1]
        x = self.flatten(x)        # [B, C]
        return self.classifier(x)  # [B, num_classes]

## PHYSENet ##
class PHYSENet(nn.Module):
    def __init__(self, weights=None, base_channels=64, num_classes=2, n=2, freeze_backbone=True):
        """
        Args:
            weights: a pre-trained encoder. If None, initializes a new EncoderShared.
            base_channels, num_classes, n.            
            freeze_backbone: if True sets requires_grad=False on the shared encoder.
        """
        super().__init__()

        # Shared Encoder (complex conv + 4 PHResidual Blocks across layer 1 and layer 2)
        if weights is not None:
            self.encoder_shared = weights
            if freeze_backbone:
                for p in self.encoder_shared.parameters():
                    p.requires_grad = False
        else:
            self.encoder_shared = EncoderShared(in_channels=2, base_channels=base_channels, n=n)

        self.backbone = self.encoder_shared

        # PH Residual Blocks after the Encoder (used to process features independently for left/right)
        self.layer3 = create_HCBasicBlock18(base_channels * 8, base_channels * 8, stride=2, n=n)
        self.layer4 = create_HCBasicBlock18(base_channels * 8, base_channels * 8, stride=2, n=n)

        # Separate Classification Heads (one for each breast side)
        self.left_head  = PHSEClassifierHead(base_channels * 8, num_classes=num_classes, n=n)
        self.right_head = PHSEClassifierHead(base_channels * 8, num_classes=num_classes, n=n)

    def forward(self, left_input, right_input):
        """
        left_input/right_input: [B, 2, H, W] (CC + MLO)
        """
        # Shared Encoder (features after layer 2)
        left_feat  = self.encoder_shared(left_input)   # [B, C, H, W]
        right_feat = self.encoder_shared(right_input)  # [B, C, H, W]

        # PHResidual Blocks (layer3 and layer4, applied independently)
        left_feat  = self.layer3(left_feat);  left_feat  = self.layer4(left_feat)
        right_feat = self.layer3(right_feat); right_feat = self.layer4(right_feat)

        # Classification Heads
        left_pred  = self.left_head(left_feat)    # [B, num_classes]
        right_pred = self.right_head(right_feat)  # [B, num_classes]
        return left_pred, right_pred


######################
#### PATCHCONVNET ####
######################

## CONVNET ##
class ConvStem(nn.Module):
    def __init__(self, in_channels=1, dim=384):
        """
        Initializes the convolutional stem.
        """
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim // 2, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.stem(x)  # [B, 384, H/4, W/4]

## TRUNK ##
class PatchConvBlock(nn.Module):
    def __init__(self, dim):
        """
        Initializes a patch convolution block.
        """
        super().__init__()
        self.depthwise = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.pointwise = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = out.flatten(2).transpose(1, 2)  # [B, HW, C]
        out = self.norm(out)
        out = out.transpose(1, 2).view(B, C, H, W)
        return out

## ATTENTION POOLING ##
class AttentionPoolingBlock(nn.Module):
    def __init__(self, dim):
        """
        Initializes the attention pooling block.
        """
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        q = self.q_proj(x_flat[:, 0:1, :])     # [B, 1, C]
        k = self.k_proj(x_flat)               # [B, HW, C]
        v = self.v_proj(x_flat)               # [B, HW, C]

        attn = torch.matmul(q, k.transpose(-2, -1)) / (C ** 0.5)  # [B, 1, HW]
        attn = self.softmax(attn)
        out = torch.matmul(attn, v).squeeze(1)  # [B, C]
        return out, attn.view(B, H, W)  # attention map

## FEEDFORWARD & CLASSIFIER ##
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim=1024):
        """
        Initializes the feedforward network.
        """
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.ff(x)

## PATCH CONV NET ##
class PatchConvNet(nn.Module):
    def __init__(self, in_channels=1, dim=384, depth=8, num_classes=2):
        """
        Initializes the PatchConvNet model.
        Args:
            in_channels: number of input channels.
            dim: dimensionality of the feature space.
            depth: number of patch convolution blocks.
            num_classes: number of output classes.
        """
        super().__init__()

        self.stem = ConvStem(in_channels=in_channels, dim=dim)
        self.trunk = nn.Sequential(*[PatchConvBlock(dim) for _ in range(depth)])
        self.attnpool = AttentionPoolingBlock(dim)
        self.ffn = FeedForward(dim)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x, return_attn=False):
        x = self.stem(x)         # [B, 384, H/4, W/4]
        x = self.trunk(x)        # [B, 384, H/4, W/4]
        pooled, attn_map = self.attnpool(x)  # [B, 384], [B, H/4, W/4]
        pooled = pooled + self.ffn(pooled)   # Residual
        logits = self.classifier(pooled)     # [B, num_classes]

        if return_attn:
            return logits, attn_map
        return logits


##################
#### GRAD-CAM ####
##################

class HCResNetWithCAM(nn.Module):
    def __init__(self, base_model: nn.Module):
        """
        Wrapper for HCResNet18/HCResNet50 models to enable Grad-CAM.
        Uses the last convolutional block as the activation point and gradient saving.
        """
        super().__init__()
        self.base = base_model
        self.gradients = None

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, x):
        x = self.base.conv1(x)
        x = self.base.bn1(x)
        x = self.base.relu(x)
        x = self.base.maxpool(x)

        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.base.layer3(x)
        x = self.base.layer4(x)

        # Hook to save gradients
        x.register_hook(self.activations_hook)

        x = self.base.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.base.fc(x)

        return x

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self, x):
        """
        Partial forward pass up to the last convolutional block, without refiner or classifier.
        Useful for generating Grad-CAM activation maps.
        """
        with torch.no_grad():
            x = self.base.conv1(x)
            x = self.base.bn1(x)
            x = self.base.relu(x)
            x = self.base.maxpool(x)

            x = self.base.layer1(x)
            x = self.base.layer2(x)
            x = self.base.layer3(x)
            x = self.base.layer4(x)

        return x


class RefinerCAM(nn.Module):
    """
    Grad-CAM wrapper for the trained PHResNetWithRefiner: the activations are taken after the second refiner block,
    the last convolutional layer before pooling, so the map explains the network that was actually trained.
    """
    def __init__(self, model: "PHResNetWithRefiner"):
        super().__init__()
        self.base = model
        self.gradients = None

    def activations_hook(self, grad):
        self.gradients = grad

    def _features(self, x):
        b = self.base.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        return self.base.refiner2(self.base.refiner1(x))

    def forward(self, x):
        x = self._features(x)
        x.register_hook(self.activations_hook)
        x = self.base.pool(x)
        return self.base.fc(x.view(x.size(0), -1))

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self, x):
        with torch.no_grad():
            return self._features(x)


###########################
#### FACTORY FUNCTIONS ####
###########################

def create_HCBasicBlock18(in_channels, out_channels, stride=1, n=2):
    return HCBasicBlock18(in_channels, out_channels, stride=stride, n=n)

def create_phresnet18_with_refiner(num_classes=2, n=2, base_channels=64):
    backbone = HCResNet18(num_classes=num_classes, n=n, base_channels=base_channels)
    return PHResNetWithRefiner(backbone, num_classes=num_classes, n=n, base_channels=base_channels)

def create_phresnet50_with_refiner(num_classes=2, n=2, base_channels=64):
    backbone = HCResNet50(num_classes=num_classes, n=n, base_channels=base_channels)
    return PHResNetWithRefiner(backbone, num_classes=num_classes, n=n, base_channels=base_channels)

def create_phybonet(base_channels=64, num_classes=2, n=2):
    """Factory function to create PHYBOnet model"""
    return PHYBOnet(base_channels=base_channels, num_classes=num_classes, n=n)

def create_physenet(base_channels=64, num_classes=2, n=2):
    """Factory function to create PHYSENet model"""
    return PHYSENet(base_channels=base_channels, num_classes=num_classes, n=n)

def load_backbone(name: str, weight_path: Path, num_classes: int, n: int, base_channels: int, in_channels: int, use_attention_map: bool) -> nn.Module:
    def adapt_conv1_weights(state_dict, model_conv1):
        if "conv1.weight" in state_dict:
            pretrained_conv1 = state_dict["conv1.weight"]
            expected_in = model_conv1.in_channels
            current_in = pretrained_conv1.shape[1]

            if current_in != expected_in:
                print(f"[INFO] Adapting conv1 weights: {current_in} → {expected_in} channels")
                new_conv1 = torch.randn(pretrained_conv1.shape[0], expected_in, *pretrained_conv1.shape[2:]) * 0.01
                new_conv1[:, :current_in] = pretrained_conv1
                state_dict["conv1.weight"] = new_conv1
        return state_dict
    
    if name == "HCR18":
        model = HCResNet18(num_classes=num_classes, n=n, base_channels=base_channels, in_channels=in_channels)
        state_dict = torch.load(weight_path, map_location="cpu")
        if use_attention_map:
            state_dict = adapt_conv1_weights(state_dict, model.conv1)
        model.load_state_dict(state_dict)
        return model

    elif name == "HCR50":
        model = HCResNet50(num_classes=num_classes, n=n, base_channels=base_channels, in_channels=in_channels)
        state_dict = torch.load(weight_path, map_location="cpu")
        if use_attention_map:
            state_dict = adapt_conv1_weights(state_dict, model.conv1)
        model.load_state_dict(state_dict)
        return model

    elif name == "PHYBO":
        wrapper = EncoderWithClassifier(base_channels=base_channels, num_classes=num_classes, n=n)
        state_dict = torch.load(weight_path, map_location="cpu")
        # Extracts only the encoder weights
        encoder_state_dict = {k.replace("encoder.", ""): v for k, v in state_dict.items() if k.startswith("encoder.")}
        wrapper.encoder.load_state_dict(encoder_state_dict)

        return wrapper.encoder

    elif name == "PHYSE":
        wrapper = EncoderSharedWithClassifier(base_channels=base_channels, num_classes=num_classes, n=n)
        state_dict = torch.load(weight_path, map_location="cpu")
        # Extracts only the encoder weights
        encoder_state_dict = {k.replace("encoder.", ""): v for k, v in state_dict.items() if k.startswith("encoder.")}
        wrapper.encoder.load_state_dict(encoder_state_dict)

        return wrapper.encoder

    else:
        raise ValueError(f"Unknown backbone: {name}")