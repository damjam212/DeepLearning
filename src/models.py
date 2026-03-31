import torch
import torch.nn as nn
import torch.nn.functional as F

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, dropout=0.2):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(p=dropout)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNetBaseline(nn.Module):
    """Even smaller ResNet (approx 0.7M params) with Dropout for high regularization"""
    def __init__(self, num_classes=10, dropout=0.2):
        super(ResNetBaseline, self).__init__()
        self.in_planes = 16
        self.conv1 = conv3x3(3, 16)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, 2, stride=1, dropout=dropout)
        self.layer2 = self._make_layer(32, 2, stride=2, dropout=dropout)
        self.layer3 = self._make_layer(64, 2, stride=2, dropout=dropout)
        self.layer4 = self._make_layer(128, 2, stride=2, dropout=dropout)
        self.linear = nn.Linear(128*BasicBlock.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride, dropout):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride, dropout))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1) 
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path=0.):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x

class ConvNeXtModel(nn.Module):
    """ConvNeXt (approx 2.7M params) to match WideResNet-16-4 complexity"""
    def __init__(self, num_classes=10, drop_path_rate=0.4):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        # Initial channels set to 40 to match target parameter count
        base_dims = [40, 80, 160, 320]
        
        stem = nn.Sequential(
            nn.Conv2d(3, base_dims[0], kernel_size=3, stride=1, padding=1),
            LayerNorm(base_dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        
        for i in range(3):
            downsample_layer = nn.Sequential(
                    LayerNorm(base_dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(base_dims[i], base_dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, 4)] 
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXtBlock(dim=base_dims[i], drop_path=dp_rates[i]) for j in range(2)]
            )
            self.stages.append(stage)

        self.norm = nn.LayerNorm(base_dims[-1], eps=1e-6)
        self.head = nn.Linear(base_dims[-1], num_classes)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = self.norm(x.mean([-2, -1])) 
        x = self.head(x)
        return x

class WideBasicBlock(nn.Module):
    def __init__(self, in_planes, planes, dropout_rate, stride=1):
        super(WideBasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
            )

    def forward(self, x):
        out = self.dropout(self.conv1(self.relu1(self.bn1(x))))
        out = self.conv2(self.relu2(self.bn2(out)))
        out += self.shortcut(x)
        return out

class WideResNet(nn.Module):
    """Wide ResNet for 32x32 images (approx 36.5M params for WRN-28-10)"""
    def __init__(self, depth=28, widen_factor=10, num_classes=10, dropout_rate=0.3):
        super(WideResNet, self).__init__()
        self.in_planes = 16

        assert ((depth - 4) % 6 == 0), 'Wide-resnet depth should be 6n+4'
        n = (depth - 4) // 6
        k = widen_factor

        nStages = [16, 16*k, 32*k, 64*k]

        self.conv1 = nn.Conv2d(3, nStages[0], kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.layer1 = self._wide_layer(WideBasicBlock, nStages[1], n, dropout_rate, stride=1)
        self.layer2 = self._wide_layer(WideBasicBlock, nStages[2], n, dropout_rate, stride=2)
        self.layer3 = self._wide_layer(WideBasicBlock, nStages[3], n, dropout_rate, stride=2)
        self.bn1 = nn.BatchNorm2d(nStages[3])
        self.relu = nn.ReLU(inplace=True)
        self.linear = nn.Linear(nStages[3], num_classes)

    def _wide_layer(self, block, planes, num_blocks, dropout_rate, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, dropout_rate, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.relu(self.bn1(out))
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

class PrototypicalNet(nn.Module):
    def __init__(self, encoder_type='resnet'):
        super(PrototypicalNet, self).__init__()
        if encoder_type == 'resnet':
            base_model = ResNetBaseline(num_classes=10)
            self.encoder = nn.Sequential(
                base_model.conv1,
                base_model.bn1,
                nn.ReLU(inplace=True),
                base_model.layer1,
                base_model.layer2,
                base_model.layer3,
                base_model.layer4,
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.embed_dim = 128
        elif encoder_type == 'wideresnet':
            base_model = WideResNet(depth=28, widen_factor=10, num_classes=10)
            self.encoder = nn.Sequential(
                base_model.conv1,
                base_model.layer1,
                base_model.layer2,
                base_model.layer3,
                base_model.bn1,
                base_model.relu,
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.embed_dim = 640
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
            
    def forward(self, x):
        features = self.encoder(x)
        return features.view(features.size(0), -1)

def compute_prototypes(support_features, support_labels, num_classes):
    prototypes = []
    for i in range(num_classes):
        class_features = support_features[support_labels == i]
        if len(class_features) > 0:
            prototypes.append(class_features.mean(dim=0))
        else:
            prototypes.append(torch.zeros(support_features.size(1), device=support_features.device))
    return torch.stack(prototypes)

def get_euclidean_distances(query_features, prototypes):
    n_queries = query_features.size(0)
    n_prototypes = prototypes.size(0)
    distances = (
        torch.pow(query_features, 2).sum(dim=1, keepdim=True).expand(n_queries, n_prototypes) +
        torch.pow(prototypes, 2).sum(dim=1, keepdim=True).expand(n_prototypes, n_queries).t() -
        2 * torch.mm(query_features, prototypes.t())
    )
    return distances
