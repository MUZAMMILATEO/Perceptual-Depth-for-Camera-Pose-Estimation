import lpips
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Function to load and preprocess images
def load_image(image_path, transform=None):
    try:
        image = Image.open(image_path).convert('RGB')
        if transform:
            image = transform(image)
        return image
    except FileNotFoundError:
        print(f"File not found: {image_path}")
        raise

# Function to compute LPIPS distance for patches and generate pixel-wise map
def compute_lpips_map(image1, image2, model, patch_size=32, stride=16):
    _, _, h, w = image1.shape

    lpips_map = np.zeros((h, w))

    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            patch1 = image1[:, :, i:i+patch_size, j:j+patch_size]
            patch2 = image2[:, :, i:i+patch_size, j:j+patch_size]
            with torch.no_grad():
                lpips_value = model(patch1, patch2).item()
            lpips_map[i:i+patch_size, j:j+patch_size] = lpips_value

    return lpips_map

# Main script
if __name__ == "__main__":
    # Paths to the input images
    image1_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track2/000000.png'
    image2_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track2/000216.png'

    # Define image transformations
    common_size = (256, 256)  # Define the size you want to resize the images to
    transform = transforms.Compose([
        transforms.Resize(common_size),
        transforms.ToTensor()
    ])

    # Load and preprocess images
    image1 = load_image(image1_path, transform)
    image2 = load_image(image2_path, transform)

    # Print the dimensions of the loaded images
    print(f"Dimensions of image1: {image1.size()}")
    print(f"Dimensions of image2: {image2.size()}")

    # Convert images to PyTorch tensors and add batch dimension
    image1 = image1.unsqueeze(0)
    image2 = image2.unsqueeze(0)

    # Initialize the LPIPS model
    lpips_model = lpips.LPIPS(net='alex')

    # Compute LPIPS map
    lpips_map = compute_lpips_map(image1, image2, lpips_model)

    # Display LPIPS map
    plt.imshow(lpips_map, cmap='viridis')
    plt.colorbar()
    plt.title('Pixel-wise LPIPS Map')
    plt.show()