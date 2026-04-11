import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import torchvision.utils
import glob

# --- 1. Latent Variable Model (LVM) Components ---
class LatentEncoder(nn.Module):
    """Encodes an image into a latent vector z."""
    def __init__(self, input_nc=3, latent_dim=8):
        super(LatentEncoder, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(input_nc, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, latent_dim)
        )
    def forward(self, x): return self.model(x)

class ResNetBlock(nn.Module):
    def __init__(self, dim):
        super(ResNetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.InstanceNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.InstanceNorm2d(dim)
        )
    def forward(self, x): return x + self.conv_block(x)

class AugmentedGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, latent_dim=8, n_blocks=6):
        super(AugmentedGenerator, self).__init__()
        # Initial Convolution with Latent concatenation
        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc + latent_dim, 64, 7),
                 nn.InstanceNorm2d(64),
                 nn.ReLU(inplace=True)]
        
        # Downsampling
        model += [nn.Conv2d(64, 128, 3, stride=2, padding=1),
                  nn.InstanceNorm2d(128),
                  nn.ReLU(inplace=True)]
        
        # Residual Blocks (The "Brain")
        for _ in range(n_blocks):
            model += [ResNetBlock(128)]
            
        # Upsampling
        model += [nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
                  nn.InstanceNorm2d(64),
                  nn.ReLU(inplace=True)]
        
        # Output
        model += [nn.ReflectionPad2d(3), nn.Conv2d(64, output_nc, 7), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x, z):
        z = z.view(z.size(0), z.size(1), 1, 1).expand(-1, -1, x.size(2), x.size(3))
        combined = torch.cat([x, z], dim=1)
        return self.model(combined)

# --- 2. Data Loading & Trimming ---
class DisasterDataset(Dataset):
    def __init__(self, root_dir, mode='train', transform=None):
        self.transform = transform
        # Define extensions to look for
        exts = ["*.jpg", "*.jpeg", "*.png"]
        
        def get_images(path):
            files = []
            for ext in exts:
                files.extend(glob.glob(os.path.join(path, ext)))
                # Also check uppercase just in case
                files.extend(glob.glob(os.path.join(path, ext.upper())))
            return sorted(files) # Sorting ensures consistent trimming/slicing

        fire_urban = get_images(os.path.join(root_dir, "Fire_Disaster/Urban_Fire"))
        fire_wild = get_images(os.path.join(root_dir, "Fire_Disaster/Wild_Fire"))
        norm_urban = get_images(os.path.join(root_dir, "Non_Damage/Non_Damage_Buildings_Street"))
        norm_wild = get_images(os.path.join(root_dir, "Non_Damage/Non_Damage_Wildlife_Forest"))

        # Trimming logic: Urban vs Urban, Wild vs Wild
        u_len = min(len(fire_urban), len(norm_urban))
        w_len = min(len(fire_wild), len(norm_wild))
        
        # Slicing: Latter half for train, 2nd quarter for test
        if mode == 'train':
            self.files_A = norm_urban[u_len//2:u_len] + norm_wild[w_len//2:w_len]
            self.files_B = fire_urban[u_len//2:u_len] + fire_wild[w_len//2:w_len]
        else: # Test (2nd quarter: 25% to 50%)
            self.files_A = norm_urban[u_len//4:u_len//2] + norm_wild[w_len//4:w_len//2]
            self.files_B = fire_urban[u_len//4:u_len//2] + fire_wild[w_len//4:w_len//2]

    def __len__(self): return len(self.files_A)

    def __getitem__(self, idx):
        img_A = self.transform(Image.open(self.files_A[idx]).convert('RGB'))
        img_B = self.transform(Image.open(self.files_B[idx]).convert('RGB'))
        return {'A': img_A, 'B': img_B}

# --- 3. Training Logic (Simplified) ---

class Discriminator(nn.Module):
    def __init__(self, input_nc=3):
        super(Discriminator, self).__init__()
        def filter_block(in_filters, out_filters, normalization=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalization:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *filter_block(input_nc, 64, normalization=False),
            *filter_block(64, 128),
            *filter_block(128, 256),
            *filter_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1)
        )

    def forward(self, img):
        return self.model(img)
    

def train():
    # --- Configuration ---
    root_path = r"C:\Users\natha\Coding\CS4990\Comprehensive Disaster Dataset(CDD)"
    lr = 0.0002
    latent_dim = 8
    lambda_cycle = 10.0
    lambda_latent = 0.5 # New hyperparameter for LVM
    epochs = 150
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Models & Optimizers ---
    G_AB = AugmentedGenerator(latent_dim=latent_dim).to(device) # Normal -> Fire
    G_BA = AugmentedGenerator(latent_dim=latent_dim).to(device) # Fire -> Normal
    D_A = Discriminator().to(device)
    D_B = Discriminator().to(device)
    E_B = LatentEncoder(latent_dim=latent_dim).to(device) # Encodes fire style

    optimizer_G = optim.Adam(list(G_AB.parameters()) + list(G_BA.parameters()) + list(E_B.parameters()), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(list(D_A.parameters()) + list(D_B.parameters()), lr=lr, betas=(0.5, 0.999))
    
    criterion_GAN = nn.MSELoss()
    criterion_Cycle = nn.L1Loss()
    criterion_Latent = nn.L1Loss()

    # --- Data ---
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    dataset = DisasterDataset(root_path, mode='train', transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # ---- Check for existing model ---
    model_path_A = "G_AB_fire_model.pth"
    model_path_B = "G_BA_normal_model.pth"

    if os.path.exists(model_path_A) and os.path.exists(model_path_B):
        G_AB.load_state_dict(torch.load(model_path_A, map_location=device))
        G_BA.load_state_dict(torch.load(model_path_B, map_location=device))
        print(f"Successfully loaded {model_path_A} and {model_path_B}. Resuming training...")
    else:
        print("No existing models found. Starting training from scratch.")


    # --- Training ---
    for epoch in range(epochs):
        for i, batch in enumerate(dataloader):
            real_A = batch['A'].to(device)
            real_B = batch['B'].to(device)

            # 1. Train Generators
            optimizer_G.zero_grad()
            
            # Latent code for diversity
            z_random = torch.randn(real_A.size(0), latent_dim).to(device)
            
            # GAN Loss
            fake_B = G_AB(real_A, z_random)
            loss_GAN_AB = criterion_GAN(D_B(fake_B), torch.ones_like(D_B(fake_B)))
            
            # Cycle Loss
            z_recon_A = torch.zeros(real_A.size(0), latent_dim).to(device) # Default z for reconstruction
            rec_A = G_BA(fake_B, z_recon_A)
            loss_cycle = criterion_Cycle(rec_A, real_A) * lambda_cycle

            # Latent Reconstruction Loss (LVM Extension)
            # This forces the generator to actually use the latent code z
            z_predicted = E_B(fake_B)
            loss_latent = criterion_Latent(z_predicted, z_random) * lambda_latent

            total_loss_G = loss_GAN_AB + loss_cycle + loss_latent
            total_loss_G.backward()
            optimizer_G.step()

            # 2. Train Discriminators
            optimizer_D.zero_grad()
            loss_D_B = (criterion_GAN(D_B(real_B), torch.ones_like(D_B(real_B))) + 
                        criterion_GAN(D_B(fake_B.detach()), torch.zeros_like(D_B(fake_B.detach())))) / 2
            loss_D_B.backward()

            z_zero = torch.zeros(real_B.size(0), latent_dim).to(device)
            fake_A = G_BA(real_B, z_zero)
            
            loss_D_A = (criterion_GAN(D_A(real_A), torch.ones_like(D_A(real_A))) + 
                        criterion_GAN(D_A(fake_A.detach()), torch.zeros_like(D_A(fake_A.detach())))) / 2
            loss_D_A.backward()

            optimizer_D.step()

            if i % 100 == 0:
                print(f"Epoch {epoch} Batch {i} Loss G: {total_loss_G.item():.4f} Loss D: {loss_D_B.item():.4f}")

        # --- Inside the Epoch Loop (after the batch loop) ---
        G_AB.eval() # Set to evaluation mode for a clean sample
        with torch.no_grad():
            # Take the last 'real_A' from the batch loop
            z_sample = torch.randn(1, latent_dim).to(device)
            sample_fake_B = G_AB(real_A, z_sample)
            
            # De-normalize and save
            sample_output = torch.cat([real_A, sample_fake_B], dim=3) # Compare side-by-side
            sample_output = (sample_output + 1) / 2
            torchvision.utils.save_image(sample_output, f"epoch_{epoch}_sample.png")
        G_AB.train() # Set back to training mode

        if (epoch + 1) % 5 == 0:
            checkpoint_name = f"G_AB_epoch_{epoch + 41}.pth"
            torch.save(G_AB.state_dict(), checkpoint_name)
            torch.save(G_BA.state_dict(), f"G_BA_epoch_{epoch + 1}.pth")
            print(f"Checkpoint saved: {checkpoint_name}")

            
    # Save the models after training
    torch.save(G_AB.state_dict(), "G_AB_fire_model.pth")
    torch.save(G_BA.state_dict(), "G_BA_normal_model.pth")
    print("Training complete. Models saved.")

if __name__ == "__main__":
    train()