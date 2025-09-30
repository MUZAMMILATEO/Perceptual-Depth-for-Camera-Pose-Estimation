import argparse
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
import cv2

# Function to apply the segmentation model to an input image
def apply_model(image_path):
    # Define the model
    model = smp.Unet(
        encoder_name="resnet34",        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
        encoder_weights="imagenet",     # use `imagenet` pre-trained weights for encoder initialization
        in_channels=3,                  # model input channels (1 for grayscale images, 3 for RGB, etc.)
        classes=1,                      # model output channels (binary segmentation)
    )
    model.eval()

    # Load the image
    input_image = Image.open(image_path).convert("RGB")
    
    # Define the transformation to be applied to the input image
    preprocess = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Apply the transformation to the input image
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0)  # Create a mini-batch as expected by the model

    # Perform inference
    with torch.no_grad():
        output = model(input_batch)
    
    # Get the predicted classes for each pixel
    output_predictions = torch.sigmoid(output).squeeze().cpu().numpy()
    
    return input_image, output_predictions

# Function to visualize the segmentation results
def visualize_segmentation(input_image, output_predictions):
    # Convert the input image and the segmentation result to numpy arrays
    input_image = np.array(input_image)
    
    # Resize predictions to match input image size
    output_predictions = cv2.resize(output_predictions, (input_image.shape[1], input_image.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Apply a threshold to clean up the segmentation
    binary_mask = output_predictions > 0.5
    seg_image = np.zeros_like(input_image)
    seg_image[binary_mask] = [255, 0, 0]  # Red color for the segmented area
    
    # Overlay the segmentation result on the input image
    overlay = input_image * 0.5 + seg_image * 0.5
    overlay = overlay.astype(np.uint8)
    
    # Save the segmented image
    segmented_output_path = "segmented_output.png"
    cv2.imwrite(segmented_output_path, overlay)
    print(f"Segmented image saved to {segmented_output_path}")

    # Plot the input image and the segmentation result
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(input_image)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title("Segmentation")
    plt.axis("off")
    
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segment a medical image using U-Net with ResNet-34 encoder")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image file")
    
    args = parser.parse_args()
    
    input_image, output_predictions = apply_model(args.image)
    visualize_segmentation(input_image, output_predictions)
