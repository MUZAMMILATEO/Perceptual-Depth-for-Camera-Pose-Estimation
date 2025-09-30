import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt

# Load the binary mask
binary_mask_path = '/home/khanm/workfolder/bps/Kvasir/renamed_masks/000590.png'  # Update with your uploaded file path
binary_mask = cv2.imread(binary_mask_path, cv2.IMREAD_GRAYSCALE)

# Ensure binary image (0 and 255)
binary_mask = cv2.threshold(binary_mask, 127, 255, cv2.THRESH_BINARY)[1]

# Convert to boolean array for skeletonization (1s and 0s)
binary_mask_bool = binary_mask > 0

# Perform skeletonization
skeleton = skeletonize(binary_mask_bool)

# Label connected components in the skeleton
labeled_skeleton = label(skeleton)

# Find the largest connected component
largest_component = None
max_area = 0

for region in regionprops(labeled_skeleton):
    if region.area > max_area:
        max_area = region.area
        largest_component = region

# Create a binary mask for the largest connected component
largest_branch = np.zeros_like(skeleton, dtype=bool)
if largest_component:
    coords = largest_component.coords
    for coord in coords:
        largest_branch[coord[0], coord[1]] = True

# Convert back to 0 and 255 for visualization
largest_branch_image = (largest_branch * 255).astype(np.uint8)

# Save and display the result
largest_branch_output_path = '/mnt/data/largest_branch_tool.png'
cv2.imwrite(largest_branch_output_path, largest_branch_image)

# Plot the original, skeletonized, and largest branch images
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.title('Original Binary Mask')
plt.imshow(binary_mask, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title('Skeletonized Tool')
plt.imshow((skeleton * 255).astype(np.uint8), cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title('Largest Branch')
plt.imshow(largest_branch_image, cmap='gray')
plt.axis('off')

plt.show()

print(f"Largest branch image saved at: {largest_branch_output_path}")
