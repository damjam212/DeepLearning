import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
import os
from tqdm import tqdm

from src.dataset import get_transforms
from src.models import PrototypicalNet
from src.few_shot import EpisodicSampler

def get_args():
    parser = argparse.ArgumentParser(description="Few-Shot Learning with Prototypical Networks on CINIC-10")
    parser.add_argument('--data_dir', type=str, default='.', help="Path to CINIC-10 dataset")
    parser.add_argument('--n_way', type=int, default=5, help="Number of classes per episode")
    parser.add_argument('--k_shot', type=int, default=5, help="Number of support samples per class")
    parser.add_argument('--n_query', type=int, default=10, help="Number of query samples per class")
    parser.add_argument('--episodes', type=int, default=100, help="Number of episodes per epoch")
    parser.add_argument('--epochs', type=int, default=10, help="Number of epochs")
    parser.add_argument('--lr', type=float, default=0.001, help="Learning rate")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def train_one_epoch(model, loader, optimizer, n_way, k_shot, n_query, device):
    model.train()
    total_loss = 0
    total_acc = 0
    
    pbar = tqdm(loader, desc="Training Episodes")
    for data, target in pbar:
        data, target = data.to(device), target.to(device)
        
        # Split support and query
        num_support = n_way * k_shot
        support_data = data[:num_support]
        support_labels = target[:num_support]
        query_data = data[num_support:]
        query_labels = target[num_support:]
        
        # Extract features
        support_embeddings = model(support_data)
        query_embeddings = model(query_data)
        
        # Map labels to 0..N_WAY-1 for the episode
        unique_labels = torch.unique(support_labels)
        local_label_map = {label.item(): i for i, label in enumerate(unique_labels)}
        mapped_query_labels = torch.tensor([local_label_map[l.item()] for l in query_labels], device=device)
        
        # Compute Prototypes
        prototypes = []
        for i in range(n_way):
            # We assume support_labels are ordered by the sampler
            p = support_embeddings[i*k_shot : (i+1)*k_shot].mean(dim=0)
            prototypes.append(p)
        prototypes = torch.stack(prototypes)
        
        # Distances and Loss
        dists = torch.cdist(query_embeddings, prototypes)
        log_p_y = F.log_softmax(-dists, dim=1)
        
        loss = F.nll_loss(log_p_y, mapped_query_labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        acc = (log_p_y.argmax(dim=1) == mapped_query_labels).float().mean()
        
        total_loss += loss.item()
        total_acc += acc.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{acc.item()*100:.2f}%'})
        
    return total_loss / len(loader), total_acc / len(loader)

def main():
    args = get_args()
    print(f"\nUruchamianie Few-Shot Learning ({args.n_way}-way {args.k_shot}-shot)")
    print(f"Urządzenie: {args.device}\n")

    # 1. Dataset & Sampler
    train_dir = os.path.join(args.data_dir, 'train')
    train_dataset = datasets.ImageFolder(train_dir, transform=get_transforms('none'))
    
    sampler = EpisodicSampler(
        labels=train_dataset.targets,
        num_episodes=args.episodes,
        num_classes=args.n_way,
        num_support=args.k_shot,
        num_query=args.n_query
    )
    
    loader = DataLoader(train_dataset, batch_sampler=sampler)

    # 2. Model & Optimizer
    model = PrototypicalNet(encoder_type='resnet').to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 3. Training Loop
    for epoch in range(args.epochs):
        avg_loss, avg_acc = train_one_epoch(
            model, loader, optimizer, 
            args.n_way, args.k_shot, args.n_query, 
            args.device
        )
        print(f"Epoch {epoch+1}/{args.epochs} - Avg Loss: {avg_loss:.4f}, Avg Acc: {avg_acc*100:.2f}%")

    print("\nTrening zakończony!")
    # Tutaj można dodać zapisywanie modelu: torch.save(model.state_dict(), 'few_shot_model.pth')

if __name__ == '__main__':
    main()
