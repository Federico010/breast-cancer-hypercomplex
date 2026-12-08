import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, init


###################
#### HC BLOCKS ####
###################

# HC BASIC BLOCK FOR RESNET 18
class HCBasicBlock18(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, n=4):
        """
        Initializes the HC Basic Block for ResNet18.
        """
        super(HCBasicBlock18, self).__init__()

        self.conv1 = PHConv2d(n=n, in_features=in_channels, out_features=out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = PHConv2d(n=n, in_features=out_channels, out_features=out_channels, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                PHConv2d(n=n, in_features=in_channels, out_features=out_channels, kernel_size=1, padding=0, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(x)
        out = self.relu(out)

        return out
    
# HC BASIC BLOCK FOR RESNET 50
class HCBasicBlock50(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1, n=4):
        """
        Initializes the HC Basic Block for ResNet50.
        """
        super(HCBasicBlock50, self).__init__()

        self.conv1 = PHConv2d(n=n, in_features=in_channels, out_features=out_channels, kernel_size=1, padding=0, stride=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = PHConv2d(n=n, in_features=out_channels, out_features=out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = PHConv2d(n=n, in_features=out_channels, out_features=out_channels * self.expansion, kernel_size=1, padding=0, stride=1)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                PHConv2d(n=n, in_features=in_channels, out_features=out_channels * self.expansion, kernel_size=1, padding=0, stride=stride),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x):

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += self.shortcut(x)
        out = self.relu(out)
        
        return out

# HC REFINER BLOCK
class PHRefinerBlock(nn.Module):
    def __init__(self, in_features, n=2):
        """
        A Hypercomplex Refiner Block.
        """
        super().__init__()

        self.block = nn.Sequential(
            PHConv2d(n, in_features, in_features, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),
            PHConv2d(n, in_features, in_features, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_features)
        )

        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        return self.relu(x + self.block(x))


######################
#### PHYBO BLOCKS ####
######################

# ENCODER (Composed by 2 views (left and right) and each view is processed by a separate encoder)
class Encoder(nn.Module):
    def __init__(self, in_channels=2, base_channels=64, n=2):
        """
        Initializes the Encoder.
        """
        super(Encoder, self).__init__()
        
        self.n = n

        # Passage to ensure that the number of base channels is divisible by "n"
        if base_channels % n != 0:
            base_channels = ((base_channels // n) + 1) * n
            print(f"Warning: Adjusted base_channels to {base_channels} to be divisible by n={n}")

        # Hypercomplex convolutional layer
        self.conv1 = PHConv2d(n=n, in_features=in_channels, out_features=base_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)

        self.in_channels = base_channels
        
        # 2 PHResNet blocks (n=2)
        self.layer1 = self._make_layer(HCBasicBlock18, base_channels, 2, stride=1)
        self.layer2 = self._make_layer(HCBasicBlock18, base_channels * 2, 2, stride=2)

    # Support function to create the layers (same as in PHResNet)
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
    
        out = self.layer1(out)  
        out = self.layer2(out)
        
        return out


# LATENT REPRESENTATION LAYER (to project features into a lower-dimensional space)
class LatentRepresentationLayer(nn.Module):
    def __init__(self, in_channels, out_channels, n=4):
        """
        Initializes the Latent Representation Layer. Useful for projecting features into a lower-dimensional space.
        """
        super().__init__()
        self.proj = PHConv2d(
            n=n,
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=1,
            padding=0,
            stride=1
        )

    def forward(self, x):
        return self.proj(x)


# BOTTLENECK --> Merges the Encoders' outputs and processes them using n=4
class PHBottleneck(nn.Module):
    def __init__(self, base_channels=64, n=4):
        """
        Initializes the PH Bottleneck block.
        """
        super(PHBottleneck, self).__init__()
        
        self.n = n
        encoder_output_channels = base_channels * 2 
        merged_channels = encoder_output_channels * 2

        # Hypercomplex Projection: from n=2 to n=4
        self.latent_mapper = LatentRepresentationLayer(
            in_channels=merged_channels,
            out_channels=merged_channels,  # same dimension, but semantics n=4
            n=n
        )

        # Passage to ensure that the number of base channels is divisible by "n"
        if merged_channels % n != 0:
            merged_channels = ((merged_channels // n) + 1) * n
            
        self.in_channels = merged_channels
        
        # 4 PHResNet blocks, 2 in each layer (n=4)
        self.layer3 = self._make_layer(HCBasicBlock18, base_channels * 4, 2, stride=2)
        self.layer4 = self._make_layer(HCBasicBlock18, base_channels * 8, 2, stride=2)

        # 4 ResNet Refiner blocks
        refiner_channels = base_channels * 8
        self.refiner1 = PHRefinerBlock(refiner_channels, n=n)
        self.refiner2 = PHRefinerBlock(refiner_channels, n=n)
        self.refiner3 = PHRefinerBlock(refiner_channels, n=n)
        self.refiner4 = PHRefinerBlock(refiner_channels, n=n)

        # Global Average Pooling
        self.global_avgpool = nn.AdaptiveAvgPool2d((1, 1))

    # Support function to create the layers
    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, self.n))
            self.in_channels = out_channels
        return nn.Sequential(*layers)
        
    def forward(self, left_features, right_features):

        merged = torch.cat([left_features, right_features], dim=1)
        aligned = self.latent_mapper(merged)

        out = self.layer3(aligned)
        out = self.layer4(out)
        
        out = self.refiner1(out)
        out = self.refiner2(out)
        out = self.refiner3(out)
        out = self.refiner4(out)
        
        out = self.global_avgpool(out)
        out = out.view(out.size(0), -1)  
        
        return out
    
# CLASSIFIERS
class Classifier(nn.Module):
    def __init__(self, input_features, num_classes=2, n=4):
        """
        Initializes the Classifier head.
        """
        super(Classifier, self).__init__()

        # Two classifiers (left and right)
        if num_classes % n == 0:
            # Use hypercomplex linear layers
            assert input_features % n == 0, f"input_features={input_features} must be divisible by n={n} for PHMLinear"
            self.left_head = PHMLinear(n=n, in_features=input_features, out_features=num_classes)
            self.right_head = PHMLinear(n=n, in_features=input_features, out_features=num_classes)
        else:
            # Use real-valued linear layers
            self.left_head = nn.Linear(input_features, num_classes)
            self.right_head = nn.Linear(input_features, num_classes)
            print(f"Warning: Using regular Linear layers as num_classes={num_classes} is not divisible by n={n}")
            
    def forward(self, bottleneck_features):
        left_pred = self.left_head(bottleneck_features)
        right_pred = self.right_head(bottleneck_features)
        return left_pred, right_pred


######################
#### PHYSE BLOCKS ####
######################

# ENCODER (Shared version used in PHYSENet)
class EncoderShared(nn.Module):
    def __init__(self, in_channels=2, base_channels=64, n=2):
        """
        Initializes the shared encoder.
        """
        super().__init__()

        if base_channels % n != 0:
            # Adjust base_channels to be divisible by n
            base_channels = ((base_channels // n) + 1) * n
            print(f"Adjusted base_channels to {base_channels} to be divisible by n={n}")

        self.conv1 = PHConv2d(n=n, in_features=in_channels, out_features=base_channels, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # omitted as in the paper

        self.in_channels = self.conv1.out_features

        # 4 layers
        self.layer1 = self._make_layer(HCBasicBlock18, base_channels, 2, stride=1)
        self.layer2 = self._make_layer(HCBasicBlock18, base_channels * 2, 2, stride=2)
        self.layer3 = self._make_layer(HCBasicBlock18, base_channels * 4, 2, stride=2)
        self.layer4 = self._make_layer(HCBasicBlock18, base_channels * 8, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, block, out_channels, num_blocks, stride):

        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, n=2))
            self.in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x

# CLASSIFIER HEAD (used twice: left head and right head)
class PHSEClassifierHead(nn.Module):
    def __init__(self, in_channels, num_classes=2, n=2):
        """
        Initializes the Classifier head.
        """
        super(PHSEClassifierHead, self).__init__()

        # Two PHRefiner blocks (use a residual + bottleneck structure with hypercomplex operations)
        self.refiner1 = PHRefinerBlock(in_channels, n=n)
        self.refiner2 = PHRefinerBlock(in_channels, n=n)

        # Global Average Pooling (reduces the spatial dimensions to 1×1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier layer (PHMLinear if possible, otherwise real-valued linear)
        if num_classes % n == 0:
            self.classifier = PHMLinear(n=n, in_features=in_channels, out_features=num_classes)
        else:
            self.classifier = nn.Linear(in_channels, num_classes)
            print(f"[PHSEClassifierHead] Using standard Linear as num_classes={num_classes} is not divisible by n={n}")

    def forward(self, x):

        x = self.refiner1(x)
        x = self.refiner2(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x


############################
#### STANDARD PHM LAYER ####
############################

class PHMLinear(nn.Module):
  def __init__(self, n, in_features, out_features, cuda=True):
    """
    Hypercomplex linear layer.
    """
    super(PHMLinear, self).__init__()
    self.n = n
    self.in_features = in_features
    self.out_features = out_features

    assert in_features % n == 0, f"in_features={in_features} must be divisible by n={n}"
    assert out_features % n == 0, f"out_features={out_features} must be divisible by n={n}"

    # `cuda` is kept for compatibility: the weights follow the module's device (.to(device))

    self.bias = nn.Parameter(torch.Tensor(out_features))
    self.a = nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n, n, n))))
    self.s = nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n, self.out_features//n, self.in_features//n))))

    fan_in = self.in_features
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)

  def kronecker_product1(self, a, b):
    siz1 = torch.Size(torch.tensor(a.shape[-2:]) * torch.tensor(b.shape[-2:]))  # type: ignore
    res = a.unsqueeze(-1).unsqueeze(-3) * b.unsqueeze(-2).unsqueeze(-4)
    siz0 = res.shape[:-4]
    out = res.reshape(siz0 + siz1)
    return out

  def kronecker_product2(self):
    H = torch.zeros((self.out_features, self.in_features), device=self.a.device)
    for i in range(self.n):
        H = H + torch.kron(self.a[i], self.s[i])
    return H

  def forward(self, input):
    weight = torch.sum(self.kronecker_product1(self.a, self.s), dim=0)
    input = input.to(dtype=weight.dtype, device=weight.device)
    return F.linear(input, weight=weight, bias=self.bias)

  def extra_repr(self) -> str:
    return 'in_features={}, out_features={}, bias={}'.format(
      self.in_features, self.out_features, self.bias is not None)

  def reset_parameters(self) -> None:
    init.kaiming_uniform_(self.a, a=math.sqrt(5))
    init.kaiming_uniform_(self.s, a=math.sqrt(5))
    fan_in = self.in_features
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)


#################################
#### PHC LAYER: CONVOLUTIONS ####
#################################

# 2D CONV
class PHConv2d(Module):
  def __init__(self, n, in_features, out_features, kernel_size, padding=0, stride=1, cuda=True):
    """
    Hypercomplex 2D convolution layer.
    """
    super(PHConv2d, self).__init__()
    self.n = n
    self.in_features = in_features
    self.out_features = out_features
    self.padding = padding
    self.stride = stride
    # `cuda` is kept for compatibility: the weights follow the module's device (.to(device))

    self.bias = nn.Parameter(torch.Tensor(out_features))
    self.A = nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n, n, n))))
    self.F = nn.Parameter(torch.nn.init.xavier_uniform_(
        torch.zeros((n, self.out_features//n, self.in_features//n, kernel_size, kernel_size))))
    self.kernel_size = kernel_size

    fan_in = self.in_features * self.kernel_size * self.kernel_size
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)

  def kronecker_product1(self, A, F):
    siz1 = torch.Size(torch.tensor(A.shape[-2:]) * torch.tensor(F.shape[-4:-2])) # type: ignore
    siz2 = torch.Size(torch.tensor(F.shape[-2:])) # type: ignore
    res = A.unsqueeze(-1).unsqueeze(-3).unsqueeze(-1).unsqueeze(-1) * F.unsqueeze(-4).unsqueeze(-6)
    siz0 = res.shape[:1]
    out = res.reshape(siz0 + siz1 + siz2)
    return out

  def kronecker_product2(self):
    H = torch.zeros((self.out_features, self.in_features, self.kernel_size, self.kernel_size), device=self.A.device)
    for i in range(self.n):
        kron_prod = torch.kron(self.A[i], self.F[i]).view(self.out_features, self.in_features, self.kernel_size, self.kernel_size)
        H = H + kron_prod
    return H

  def forward(self, input):
    weight = torch.sum(self.kronecker_product1(self.A, self.F), dim=0)

    input = input.to(dtype=weight.dtype, device=weight.device)

    return F.conv2d(input, weight=weight, stride=self.stride, padding=self.padding)

  def extra_repr(self) -> str:
    return 'in_features={}, out_features={}, bias={}'.format(
      self.in_features, self.out_features, self.bias is not None)
    
  def reset_parameters(self) -> None:
    init.kaiming_uniform_(self.A, a=math.sqrt(5))
    init.kaiming_uniform_(self.F, a=math.sqrt(5))
    fan_in = self.in_features * self.kernel_size * self.kernel_size
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)


# 1D CONV    
class PHConv1D(Module):
  def __init__(self, n, in_features, out_features, kernel_size, padding=0, stride=1, dilation=1, cuda=True):
    """
    Hypercomplex 1D convolution layer.
    """
    super(PHConv1D, self).__init__()
    self.n = n
    self.in_features = in_features
    self.out_features = out_features
    self.padding = padding
    self.stride = stride
    self.dilation = dilation
    # `cuda` is kept for compatibility: the weights follow the module's device (.to(device))

    self.bias = nn.Parameter(torch.Tensor(out_features))

    self.A = nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n, n, n))))
    self.F = nn.Parameter(torch.nn.init.xavier_uniform_(
        torch.zeros((n, self.out_features//n, self.in_features//n, kernel_size))))
    self.kernel_size = kernel_size

    fan_in = self.in_features * self.kernel_size * self.kernel_size
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)

  def kronecker_product1(self, A, F):
    siz1 = torch.Size(torch.tensor(A.shape[-2:]) * torch.tensor(F.shape[-3:-1])) # type: ignore
    siz2 = torch.Size(torch.tensor(F.shape[-1:])) # type: ignore
    res = A.unsqueeze(-1).unsqueeze(-3).unsqueeze(-1) * F.unsqueeze(-3).unsqueeze(-5)
    siz0 = res.shape[:1]
    out = res.reshape(siz0 + siz1 + siz2)
    return out

  def kronecker_product2(self):
    H = torch.zeros((self.out_features, self.in_features, self.kernel_size, self.kernel_size), device=self.A.device)
    for i in range(self.n):
        kron_prod = torch.kron(self.A[i], self.F[i]).view(self.out_features, self.in_features, self.kernel_size, self.kernel_size)
        H = H + kron_prod
    return H

  def forward(self, input):
    weight = torch.sum(self.kronecker_product1(self.A, self.F), dim=0)
    input = input.to(dtype=weight.dtype, device=weight.device)
    return F.conv1d(input, weight=weight, stride=self.stride, padding=self.padding,dilation=self.dilation)

    def extra_repr(self) -> str:
      return 'in_features={}, out_features={}, bias={}'.format(
        self.in_features, self.out_features, self.bias is not None)
    
  def reset_parameters(self) -> None:
    init.kaiming_uniform_(self.A, a=math.sqrt(5))
    init.kaiming_uniform_(self.F, a=math.sqrt(5))
    fan_in, _ = init._calculate_fan_in_and_fan_out(self.placeholder) # type: ignore
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)
        

# 3D CONV
class PHConv3D(Module):
  def __init__(self, n, in_features, out_features, kernel_size, padding=0, stride=1, dilation=1, cuda=True):
    """
    Hypercomplex 3D convolution layer.
    """
    super(PHConv3D, self).__init__()
    self.n = n
    self.in_features = in_features
    self.out_features = out_features
    self.padding = padding
    self.stride = stride
    self.dilation = dilation
    # `cuda` is kept for compatibility: the weights follow the module's device (.to(device))

    self.bias = nn.Parameter(torch.Tensor(out_features))

    self.A = nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n, n, n))))
    self.F = nn.Parameter(torch.nn.init.xavier_uniform_(
        torch.zeros((n, self.out_features//n, self.in_features//n, kernel_size, kernel_size, kernel_size))))
    self.weight = torch.zeros((self.out_features, self.in_features))
    self.kernel_size = kernel_size

    fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)

  def kronecker_product1(self, A, F):
    siz1 = torch.Size(torch.tensor(A.shape[-2:]) * torch.tensor(F.shape[-5:-3])) # type: ignore
    siz2 = torch.Size(torch.tensor(F.shape[-3:])) # type: ignore
    res = A.unsqueeze(-1).unsqueeze(-3).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * F.unsqueeze(-5).unsqueeze(-7)
    siz0 = res.shape[:1]
    out = res.reshape(siz0 + siz1 + siz2)
    return out

  def kronecker_product2(self):
    H = torch.zeros((self.out_features, self.in_features, self.kernel_size, self.kernel_size,self.kernel_size), device=self.A.device)
    for i in range(self.n):
        kron_prod = torch.kron(self.A[i], self.F[i]).view(self.out_features, self.in_features, self.kernel_size, self.kernel_size, self.kernel_size)
        H = H + kron_prod
    return H

  def forward(self, input):
    self.weight = torch.sum(self.kronecker_product1(self.A, self.F), dim=0)
    input = input.type(dtype=self.weight.type())
    return F.conv3d(input, weight=self.weight, stride=self.stride, padding=self.padding,dilation=self.dilation)    
  
    def extra_repr(self) -> str:
      return 'in_features={}, out_features={}, bias={}'.format(
        self.in_features, self.out_features, self.bias is not None)
    
  def reset_parameters(self) -> None:
    init.kaiming_uniform_(self.A, a=math.sqrt(5))
    init.kaiming_uniform_(self.F, a=math.sqrt(5))
    fan_in, _ = init._calculate_fan_in_and_fan_out(self.placeholder) # type: ignore
    bound = 1 / math.sqrt(fan_in)
    init.uniform_(self.bias, -bound, bound)