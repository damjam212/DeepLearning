import torch
from torch.utils.data import Sampler
import numpy as np
from src.models import compute_prototypes, get_euclidean_distances

class EpisodicSampler(Sampler):
    def __init__(self, labels, num_episodes, num_classes, num_support, num_query):
        self.labels = np.array(labels)
        self.num_episodes = num_episodes
        self.num_classes = num_classes
        self.num_support = num_support
        self.num_query = num_query
        
        self.classes = np.unique(self.labels)
        self.indices_per_class = {c: np.where(self.labels == c)[0] for c in self.classes}
        
    def __iter__(self):
        for _ in range(self.num_episodes):
            episode_classes = np.random.choice(self.classes, self.num_classes, replace=False)
            support_indices = []
            query_indices = []
            
            for c in episode_classes:
                indices = np.random.choice(self.indices_per_class[c], self.num_support + self.num_query, replace=False)
                support_indices.extend(indices[:self.num_support])
                query_indices.extend(indices[self.num_support:])
                
            yield np.concatenate([support_indices, query_indices])
            
    def __len__(self):
        return self.num_episodes

def train_prototypical_network(model, dataloader, num_classes, num_support, num_query, epochs=1, lr=1e-3, device='cpu'):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(dataloader):
            data, target = data.to(device), target.to(device)
            # data shape: [(num_classes * num_support) + (num_classes * num_query), 3, 32, 32]
            
            # Split support and query
            num_support_samples = num_classes * num_support
            
            support_data = data[:num_support_samples]
            support_labels = target[:num_support_samples]
            
            query_data = data[num_support_samples:]
            query_labels = target[num_support_samples:]
            
            # Extract features
            support_features = model(support_data)
            query_features = model(query_data)
            
            # Compute prototypes
            prototypes = compute_prototypes(support_features, support_labels, num_classes)
            
            # Compute distances and loss
            dists = get_euclidean_distances(query_features, prototypes)
            log_p_y = torch.nn.functional.log_softmax(-dists, dim=1)
            
            loss = -log_p_y.gather(1, query_labels.view(-1, 1)).squeeze().mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        print(f"Epoch {epoch+1} - Prototypical Loss: {loss.item():.4f}")
        
    return model

if __name__ == "__main__":
    print("Testing few shot script logic locally...")
