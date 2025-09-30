import os
import cv2
import numpy as np
import pycrfsuite

def extract_features(color_image, depth_map):
    """Extract features from a color image and its corresponding depth map."""
    # Example features: mean intensity, standard deviation, gradients, etc.
    color_features = [
        np.mean(color_image), np.std(color_image),
        np.mean(cv2.Sobel(color_image, cv2.CV_64F, 1, 0)),  # Horizontal gradient
        np.mean(cv2.Sobel(color_image, cv2.CV_64F, 0, 1))   # Vertical gradient
    ]
    depth_features = [
        np.mean(depth_map), np.std(depth_map)
        # You can add more features such as texture features, edge features, etc.
    ]
    return color_features + depth_features

def prepare_data(color_folder, depth_folder):
    """Prepare data for training the CRF model."""
    X = []
    y = []
    for filename in os.listdir(color_folder):
        color_path = os.path.join(color_folder, filename)
        depth_path = os.path.join(depth_folder, filename)
        if os.path.isfile(color_path) and os.path.isfile(depth_path):
            color_img = cv2.imread(color_path, cv2.IMREAD_GRAYSCALE)  # Convert to grayscale
            depth_img = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
            features = extract_features(color_img, depth_img)
            X.append(features)
            y.append(depth_img.flatten())  # Use the original depth map as ground truth
    return X, y

def train_crf(X_train, y_train):
    """Train a CRF model using the prepared data."""
    trainer = pycrfsuite.Trainer(verbose=True)
    for features, labels in zip(X_train, y_train):
        labels2bytes = labels.tobytes()
        trainer.append(features, labels2bytes)
    trainer.set_params({
        'c1': 0.1,
        'c2': 0.1,
        'max_iterations': 100,
        'feature.possible_transitions': True
    })
    trainer.train('depth_crf_model')

def optimize_depth_map(color_image, crf_model):
    """Optimize a depth map for a given color image using a trained CRF model."""
    features = extract_features(color_image, np.zeros_like(color_image))  # Use dummy depth map
    optimized_depth_map = crf_model.tag(features)
    return np.array(optimized_depth_map).reshape(color_image.shape)

def main():
    # Paths to color and depth map folders
    color_folder = "/home/khanm/workfolder/Muzammil_SLAM/output/track14/color"
    depth_folder = "/home/khanm/workfolder/Muzammil_SLAM/output/track14/depth"

    # Prepare data
    X_train, y_train = prepare_data(color_folder, depth_folder)

    # Train CRF model
    train_crf(X_train, y_train)

    # Load trained CRF model
    crf_model = pycrfsuite.Tagger()
    crf_model.open('depth_crf_model')

    # Test optimization on a sample image (replace with your own logic)
    sample_color_image = cv2.imread("/home/khanm/workfolder/Muzammil_SLAM/output/track14/color/000000.png", cv2.IMREAD_GRAYSCALE)
    optimized_depth_map = optimize_depth_map(sample_color_image, crf_model)

    # Save or visualize the optimized depth map
    cv2.imwrite("/home/khanm/workfolder/Muzammil_SLAM/output/track14/output/000000.png", optimized_depth_map)
    # or: plt.imshow(optimized_depth_map, cmap='gray'); plt.show()

if __name__ == "__main__":
    main()
