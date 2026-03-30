import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
import os
import pandas as pd
from datetime import datetime
from tqdm import tqdm

from src.dataset import get_transforms
from src.models import ResNetBaseline
from src.few_shot import EpisodicSampler

class MatchingNetwork(nn.Module):
    def __init__(self, encoder):
        super(MatchingNetwork, self).__init__()
        self.encoder = encoder

    def forward(self, support_images, support_labels, query_images, n_way):
        support_embeddings = self.encoder(support_images)
        query_embeddings = self.encoder(query_images)
        
        support_norm = F.normalize(support_embeddings, p=2, dim=1)
        query_norm = F.normalize(query_embeddings, p=2, dim=1)
        
        similarities = torch.mm(query_norm, support_norm.t())
        attention_weights = F.softmax(similarities, dim=1)
        
        unique_labels = torch.unique(support_labels)
        label_to_local = {label.item(): i for i, label in enumerate(unique_labels)}
        local_labels = torch.tensor([label_to_local[l.item()] for l in support_labels], device=support_images.device)
        
        support_labels_one_hot = F.one_hot(local_labels, num_classes=n_way).float()
        logits = torch.mm(attention_weights, support_labels_one_hot)
        
        return torch.log(logits + 1e-10)

def train_one_epoch(model, loader, optimizer, n_way, k_shot, device):
    model.train()
    total_loss = 0
    total_acc = 0
    
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        
        num_support = n_way * k_shot
        support_data = data[:num_support]
        support_labels = target[:num_support]
        query_data = data[num_support:]
        query_labels = target[num_support:]
        
        unique_labels = torch.unique(support_labels)
        label_to_local = {label.item(): i for i, label in enumerate(unique_labels)}
        mapped_query_labels = torch.tensor([label_to_local[l.item()] for l in query_labels], device=device)
        
        optimizer.zero_grad()
        log_probs = model(support_data, support_labels, query_data, n_way)
        
        loss = F.nll_loss(log_probs, mapped_query_labels)
        loss.backward()
        optimizer.step()
        
        acc = (log_probs.argmax(dim=1) == mapped_query_labels).float().mean()
        total_loss += loss.item()
        total_acc += acc.item()
        
    return total_loss / len(loader), total_acc / len(loader)

def run_experiment(config, args):
    print(f"\n>>> TEST KONFIGURACJI: {config['n_way']}-way {config['k_shot']}-shot")
    
    # 1. Data
    train_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'train'), transform=get_transforms('none'))
    sampler = EpisodicSampler(
        labels=train_dataset.targets,
        num_episodes=args.episodes,
        num_classes=config['n_way'],
        num_support=config['k_shot'],
        num_query=args.n_query
    )
    loader = DataLoader(train_dataset, batch_sampler=sampler)

    # 2. Model
    base_resnet = ResNetBaseline(num_classes=10)
    encoder = nn.Sequential(
        base_resnet.conv1, base_resnet.bn1, nn.ReLU(inplace=True),
        base_resnet.layer1, base_resnet.layer2, base_resnet.layer3, base_resnet.layer4,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten()
    )
    model = MatchingNetwork(encoder).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 3. Training
    best_acc = 0
    for epoch in range(args.epochs):
        loss, acc = train_one_epoch(model, loader, optimizer, config['n_way'], config['k_shot'], args.device)
        if acc > best_acc: best_acc = acc
        print(f"  Epoka {epoch+1}/{args.epochs} - Loss: {loss:.4f}, Acc: {acc*100:.2f}%")
        
    return best_acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='.')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--n_query', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # Lista konfiguracji do przetestowania
    test_configs = [
        {'n_way': 5, 'k_shot': 1},
        {'n_way': 5, 'k_shot': 5},
        {'n_way': 10, 'k_shot': 1},
        {'n_way': 10, 'k_shot': 5},
    ]

    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"matching_results_{timestamp}.csv"

    for config in test_configs:
        best_accuracy = run_experiment(config, args)
        
        res_row = {
            'n_way': config['n_way'],
            'k_shot': config['k_shot'],
            'best_accuracy': f"{best_accuracy*100:.2f}%",
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        results.append(res_row)
        pd.DataFrame(results).to_csv(output_file, index=False)

    print(f"\n{'='*50}")
    print(f"WSZYSTKIE TESTY ZAKOŃCZONE. WYNIKI ZAPISANO DO: {output_file}")
    print(pd.DataFrame(results).to_string(index=False))
    print(f"{'='*50}")

if __name__ == '__main__':
    main()
