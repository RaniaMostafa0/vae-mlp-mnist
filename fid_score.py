import torch
import torch.nn.functional as F
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import MLPVAE
from tqdm import tqdm
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
latent_dim = 20

vae = MLPVAE().to(device)
vae.load_state_dict(torch.load('best_mlp_vae_weights.pth'))
vae.eval()

def preprocess_for_fid(images):
    images = images.repeat(1, 3, 1, 1)
    images = F.interpolate(images, size=(75, 75), mode='bilinear', align_corners=False)
    images = (images * 255).to(torch.uint8)
    return images

fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(device)
        fid.update(preprocess_for_fid(images), real=True)

with torch.no_grad():
    for _ in tqdm(range(40), desc='Generating for FID'):
        z = torch.randn(256, latent_dim).to(device)
        gen = vae.decoder(z)
        gen = gen.view(-1, 1, 28, 28)
        fid.update(preprocess_for_fid(gen), real=False)

fid_value = fid.compute().item()
print(f'MLP VAE FID Score: {fid_value:.4f}')

with open('results/mlp_fid_score.json', 'w') as f:
    json.dump({'model': 'MLP VAE', 'fid_score': fid_value}, f)
print('FID score saved.')