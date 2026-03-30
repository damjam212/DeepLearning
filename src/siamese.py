import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import random
import numpy as np

class SiameseDataset(Dataset):
    """Dataset zwracający pary zdjęć: 50% tej samej klasy, 50% różnych klas."""
    def __init__(self, dataset, num_pairs=10000):
        self.dataset = dataset
        self.num_pairs = num_pairs
        self.labels = np.array(dataset.targets)
        self.classes = np.unique(self.labels)
        self.indices_per_class = {c: np.where(self.labels == c)[0] for c in self.classes}

    def __getitem__(self, index):
        # 50% szans na parę tej samej klasy, 50% na różne
        is_same_class = random.randint(0, 1)
        
        if is_same_class:
            target = 1.0
            category = random.choice(self.classes)
            idx1, idx2 = np.random.choice(self.indices_per_class[category], 2, replace=True)
        else:
            target = 0.0
            cat1, cat2 = np.random.choice(self.classes, 2, replace=False)
            idx1 = np.random.choice(self.indices_per_class[cat1])
            idx2 = np.random.choice(self.indices_per_class[cat2])

        img1, _ = self.dataset[idx1]
        img2, _ = self.dataset[idx2]
        
        return img1, img2, torch.tensor(target, dtype=torch.float32)

    def __len__(self):
        return self.num_pairs

class ContrastiveLoss(nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """
    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        # Obliczamy odległość euklidesową między embeddingami
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
        
        # Jeśli label=1 (ta sama klasa): minimalizujemy d^2
        # Jeśli label=0 (inna klasa): maksymalizujemy d^2 (aż do osiągnięcia marginesu)
        loss_contrastive = torch.mean(
            (label) * torch.pow(euclidean_distance, 2) +
            (1-label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )

        return loss_contrastive
