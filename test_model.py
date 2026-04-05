import torch
from torchvision import transforms
import torchvision.utils
from PIL import Image
# Import the architecture from your training file
from train_cyclegan import AugmentedGenerator 

def generate_fire(image_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model using the class imported from train_cyclegan
    model = AugmentedGenerator(latent_dim=8).to(device)
    
    # map_location ensures it loads correctly even if trained on GPU and tested on CPU
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    img = transform(Image.open(image_path).convert('RGB')).unsqueeze(0).to(device)

    with torch.no_grad():
        for i in range(3):
            z = torch.randn(1, 8).to(device) 
            output = model(img, z)
            output = (output + 1) / 2 # De-normalize
            torchvision.utils.save_image(output, f"result_fire_style_{i}.png")

if __name__ == "__main__":
    # Ensure this path points to a valid image in your dataset
    input_img = r"C:\Users\natha\Coding\CS4990\Comprehensive Disaster Dataset(CDD)\Non_Damage\Non_Damage_Buildings_Street\06_02_0003.png"
    model_path = "G_AB_fire_model.pth"

    try:
        generate_fire(input_img, model_path)
        print("Inference complete. Check your folder for result_fire_style images.")
    except FileNotFoundError:
        print(f"Error: Could not find the model file '{model_path}'. Did you run training first?")
    except Exception as e:
        print(f"An error occurred: {e}")