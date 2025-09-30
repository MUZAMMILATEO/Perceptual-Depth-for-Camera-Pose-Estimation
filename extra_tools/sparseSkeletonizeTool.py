import cv2
import numpy as np
from skimage.morphology import skeletonize
import matplotlib.pyplot as plt

# Load the binary mask
binary_mask_path = "/home/khanm/workfolder/bps/Kvasir/renamed_masks/000000.png"  # Update with your binary mask file path
binary_mask = cv2.imread(binary_mask_path, cv2.IMREAD_GRAYSCALE)

# Ensure binary image (0 and 255)
binary_mask = cv2.threshold(binary_mask, 127, 255, cv2.THRESH_BINARY)[1]

# Compute Canny edges
lower_threshold = 50  # Adjust based on the mask intensity
upper_threshold = 150  # Adjust based on the mask intensity
canny_edges = cv2.Canny(binary_mask, lower_threshold, upper_threshold)

# Function to check adjacency
def is_adjacent(pixel1, pixel2):
    x1, y1 = pixel1
    x2, y2 = pixel2
    return abs(x1 - x2) <= 1 and abs(y1 - y2) <= 1

# Function to search for white points along the boundary
def find_white_points_on_boundary(edge_map):
    height, width = edge_map.shape
    white_pixels = []
    direction = "clockwise"

    for margin in range(min(height, width) // 2):
        if direction == "clockwise":
            # Top edge
            for x in range(margin, width - margin):
                if edge_map[margin, x] == 255:
                    white_pixels.append((x, margin))
                    direction = "counterclockwise"  # Switch direction after finding the first point
                    break

            # Right edge
            if len(white_pixels) == 0:
                for y in range(margin, height - margin):
                    if edge_map[y, width - margin - 1] == 255:
                        white_pixels.append((width - margin - 1, y))
                        direction = "counterclockwise"
                        break

            # Bottom edge
            if len(white_pixels) == 0:
                for x in range(width - margin - 1, margin - 1, -1):
                    if edge_map[height - margin - 1, x] == 255:
                        white_pixels.append((x, height - margin - 1))
                        direction = "counterclockwise"
                        break

            # Left edge
            if len(white_pixels) == 0:
                for y in range(height - margin - 1, margin - 1, -1):
                    if edge_map[y, margin] == 255:
                        white_pixels.append((margin, y))
                        direction = "counterclockwise"
                        break
        elif direction == "counterclockwise":
            # Reverse direction for second point on the same boundary
            # Bottom edge
            for x in range(width - margin - 1, margin - 1, -1):
                if edge_map[height - margin - 1, x] == 255 and (len(white_pixels) == 0 or not is_adjacent(white_pixels[0], (x, height - margin - 1))):
                    white_pixels.append((x, height - margin - 1))
                    if len(white_pixels) == 2:
                        return white_pixels

            # Left edge
            for y in range(height - margin - 1, margin - 1, -1):
                if edge_map[y, margin] == 255 and (len(white_pixels) == 0 or not is_adjacent(white_pixels[0], (margin, y))):
                    white_pixels.append((margin, y))
                    if len(white_pixels) == 2:
                        return white_pixels

            # Top edge
            for x in range(margin, width - margin):
                if edge_map[margin, x] == 255 and (len(white_pixels) == 0 or not is_adjacent(white_pixels[0], (x, margin))):
                    white_pixels.append((x, margin))
                    if len(white_pixels) == 2:
                        return white_pixels

            # Right edge
            for y in range(margin, height - margin):
                if edge_map[y, width - margin - 1] == 255 and (len(white_pixels) == 0 or not is_adjacent(white_pixels[0], (width - margin - 1, y))):
                    white_pixels.append((width - margin - 1, y))
                    if len(white_pixels) == 2:
                        return white_pixels

    return white_pixels

# Function to find skeleton endpoints
def find_skeleton_endpoints(skeleton):
    endpoints = []
    rows, cols = skeleton.shape
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            if skeleton[y, x]:
                # Count neighbors
                neighbors = np.sum(skeleton[y - 1 : y + 2, x - 1 : x + 2]) - skeleton[y, x]
                if neighbors == 1:  # Endpoint has exactly one neighbor
                    endpoints.append((x, y))
    return endpoints

# Search for white points
white_pixels = find_white_points_on_boundary(canny_edges)

# Check if two white pixels are found
if len(white_pixels) != 2:
    raise ValueError("Could not find two white pixels on the same boundary in the Canny edge map.")

# Compute the mean point
mean_pixel = np.mean(white_pixels, axis=0).astype(int)
print(f"First white pixel: {white_pixels[0]}")
print(f"Second white pixel: {white_pixels[1]}")
print(f"Mean pixel: {tuple(mean_pixel)}")

# Skeletonize the binary mask
binary_mask_bool = binary_mask > 0  # Convert to boolean
skeleton = skeletonize(binary_mask_bool)

# Find endpoints of the skeleton
skeleton_endpoints = find_skeleton_endpoints(skeleton)
print(f"Skeleton endpoints: {skeleton_endpoints}")

# Compute distances between mean point and skeleton endpoints
distances = []
for endpoint in skeleton_endpoints:
    distance = np.linalg.norm(np.array(mean_pixel) - np.array(endpoint))
    distances.append((endpoint, distance))
    print(f"Distance from mean point {tuple(mean_pixel)} to endpoint {endpoint}: {distance:.2f}")

# Find the farthest endpoint
farthest_endpoint, max_distance = max(distances, key=lambda x: x[1])
print(f"Farthest endpoint: {farthest_endpoint}, Distance: {max_distance:.2f}")

# Visualize results
canny_overlay = cv2.cvtColor(canny_edges, cv2.COLOR_GRAY2BGR)
skeleton_overlay = cv2.cvtColor((skeleton * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
binary_overlay = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

# Draw features
cv2.circle(canny_overlay, white_pixels[0], 5, (255, 0, 0), -1)  # Blue for first point
cv2.circle(canny_overlay, white_pixels[1], 5, (0, 255, 0), -1)  # Green for second point
cv2.circle(canny_overlay, tuple(mean_pixel), 5, (0, 0, 255), -1)  # Red for mean

for endpoint, distance in distances:
    cv2.circle(skeleton_overlay, endpoint, 5, (255, 0, 255), -1)
    cv2.putText(
        skeleton_overlay,
        f"{distance:.1f}",
        (endpoint[0] + 5, endpoint[1] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 255, 255),
        1,
    )

cv2.line(skeleton_overlay, tuple(mean_pixel), farthest_endpoint, (0, 255, 0), 2)  # Green line
cv2.line(binary_overlay, tuple(mean_pixel), farthest_endpoint, (0, 255, 0), 2)  # Line on binary mask

# Save all overlays
canny_path = "/mnt/data/canny_with_white_points.png"
skeleton_path = "/mnt/data/skeleton_with_distances_and_line.png"
binary_path = "/mnt/data/binary_mask_with_line.png"
cv2.imwrite(canny_path, canny_overlay)
cv2.imwrite(skeleton_path, skeleton_overlay)
cv2.imwrite(binary_path, binary_overlay)

# Display results
plt.figure(figsize=(15, 10))
plt.subplot(2, 2, 1)
plt.title("Binary Mask with Line")
plt.imshow(binary_overlay[:, :, ::-1])
plt.axis("off")

plt.subplot(2, 2, 2)
plt.title("Canny Edge Map with White Points")
plt.imshow(canny_overlay[:, :, ::-1])
plt.axis("off")

plt.subplot(2, 2, 3)
plt.title("Skeleton with Endpoints and Line")
plt.imshow(skeleton_overlay[:, :, ::-1])
plt.axis("off")

plt.tight_layout()
plt.show()
