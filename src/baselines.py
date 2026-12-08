import torch
import torch.nn as nn


################
#### BLOCKS ####
################
 
# BASIC BLOCK FOR RESNET 18
class block18(nn.Module):

    expansion=1  # to expand the number of channels

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        """
        Initializes the block18.
        """
        super(block18, self).__init__()

        self.conv1=nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride,padding=1)
        self.bn1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=1,padding=1)  # doesn't affect number of channels
        self.bn2=nn.BatchNorm2d(out_channels)
        self.relu=nn.ReLU(inplace=True)
        self.identity_downsample=identity_downsample

    def forward(self, x):

        identity=x
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.conv2(x)
        x=self.bn2(x)

        if self.identity_downsample is not None:
            identity=self.identity_downsample(identity)

        x+=identity  # residual connection
        x=self.relu(x)
        
        return x
    

# BASIC BLOCK FOR RESNET 50
class block50(nn.Module):

    expansion=4  # to expand the number of channels

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1): # Identity downsample is a convolutional layer
        """
        Initializes the block50.
        """
        super(block50, self).__init__()

        self.conv1=nn.Conv2d(in_channels,out_channels,kernel_size=1,stride=1,padding=0)
        self.bn1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=stride,padding=1)
        self.bn2=nn.BatchNorm2d(out_channels)
        self.conv3=nn.Conv2d(out_channels,out_channels*self.expansion,kernel_size=1,stride=1,padding=0)  # doesn't affect number of channels
        self.bn3=nn.BatchNorm2d(out_channels*self.expansion)
        self.relu=nn.ReLU(inplace=True)
        self.identity_downsample=identity_downsample

    def forward(self,x):

        identity=x
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.conv2(x)
        x=self.bn2(x)
        x=self.relu(x)
        x=self.conv3(x)
        x=self.bn3(x)

        if self.identity_downsample is not None:
            identity=self.identity_downsample(identity)

        x+=identity  # residual connection
        x=self.relu(x)

        return x
    

################
#### RESNET ####
################

class ResNet(nn.Module):
    def __init__(self, block, layers, image_channels, num_classes):
        """ 
        block: which block we want to use to create our ResNet (18 or 50 in this case) --> class type
        layers: number of times we want to call the ResNet block chosen earlier for each layer --> list type
        image_channels: number of channels of the images that the ResNet will take as input --> int type
        num_classes: number of classes our ResNet will have to deal with --> int type
        """
        super(ResNet, self).__init__()

        self.in_channels=64 # the first conv layer returns 64 channels
        self.conv1=nn.Conv2d(image_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1=nn.BatchNorm2d(64)
        self.relu=nn.ReLU(inplace=True)
        self.maxpool=nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Now we create the 4 layers of the ResNet, each one made up of several blocks
        self.layer1=self._make_layer(block, layers[0], out_channels=64, stride=1)
        self.layer2=self._make_layer(block, layers[1], out_channels=128, stride=2)
        self.layer3=self._make_layer(block, layers[2], out_channels=256, stride=2)
        self.layer4=self._make_layer(block, layers[3], out_channels=512, stride=2)

        self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        self.fc=nn.Linear(512*block.expansion, num_classes) # number of channels times the expansion

    # Support function to create a layer
    def _make_layer(self, block, num_blocks, out_channels, stride):

        identity_downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            identity_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels * block.expansion)
            )

        # "layers" is a list of classes, each element is a basic ResNet block
        layers = [block(self.in_channels, out_channels, identity_downsample, stride)] 
        self.in_channels = out_channels * block.expansion

        for _ in range(num_blocks - 1):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)
        
    def forward(self,x):
        
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.maxpool(x)

        x=self.layer1(x)
        x=self.layer2(x)
        x=self.layer3(x)
        x=self.layer4(x)

        x=self.avgpool(x)
        x=torch.flatten(x,1) # reshape to send it to the fully connected layer
        x=self.fc(x)

        return x
    
def ResNet18(img_channels=3, num_classes=1000):
    return ResNet(block18, [2,2,2,2], img_channels, num_classes)

def ResNet50(img_channels=3, num_classes=1000):
    return ResNet(block50, [3,4,6,3], img_channels, num_classes)