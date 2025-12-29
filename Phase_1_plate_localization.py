import numpy as np
from utils import *
# step 1: Preproessing
def apply_grayscale(img_array):
    gray = 0.299*img_array[:,:,0] + 0.587*img_array[:,:,1] + 0.114*img_array[:,:,2]
    gray = gray.astype(np.uint8)
    return gray

def apply_histogram_equalization(img):
    """
    Perform histogram equalization on a grayscale image.
    gray: 2D uint8 NumPy array
    """
    # 1. Histogram
    hist = np.zeros(256)
    for value in img.flatten():
        hist[value] += 1

    # 2. Normalize to PDF
    pdf = hist / img.size

    # 3. CDF
    cdf = np.cumsum(pdf)

    # 4. Create mapping (lookup table)
    lut = np.floor(255 * cdf).astype(np.uint8)

    # 5. Apply mapping
    equalized = lut[img]

    return equalized

def gaussian_kernel(size, sigma):
    """
    Generate a 2D Gaussian kernel.
    size: odd integer (e.g. 3, 5, 7)
    sigma: standard deviation
    """
    k = size // 2
    kernel = np.zeros((size, size), dtype=np.float64)

    for i in range(-k, k+1):
        for j in range(-k, k+1):
            kernel[i+k, j+k] = np.exp(-(i**2 + j**2) / (2 * sigma**2))

    kernel /= kernel.sum()  # normalize
    return kernel

# step 2: Edge Detection
def edge_detection(img):
    # ---- Sobel kernels ----
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)

    sobel_y = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float64)

    # ---- Apply Sobel filters ----
    Gx = convolve2d(img, sobel_x)
    Gy = convolve2d(img, sobel_y)

    # ---- Gradient magnitude ----
    gradient_magnitude = np.sqrt(Gx**2 + Gy**2)

    # Normalize to 0–255 for display
    gradient_magnitude = gradient_magnitude / gradient_magnitude.max() * 255
    gradient_magnitude = gradient_magnitude.astype(np.uint8)

    return gradient_magnitude

def edge_threshold(image, threshold):
    """
    image: 2D numpy array (edge magnitude)
    threshold: scalar value

    returns: binary edge image (uint8)
    """
    binary = np.zeros_like(image, dtype=np.uint8)
    binary[image >= threshold] = 255
    return binary

# Optional : 

def dilate(binary, se_size=3):
    pad = se_size // 2
    padded = np.pad(binary, pad, mode='constant', constant_values=0)
    output = np.zeros_like(binary, dtype=np.uint8)

    for i in range(binary.shape[0]):
        for j in range(binary.shape[1]):
            region = padded[i:i+se_size, j:j+se_size]
            if np.any(region):
                output[i, j] = 255

    return output

def erode(binary, se_size=3):
    pad = se_size // 2
    padded = np.pad(binary, pad, mode='constant', constant_values=0)
    output = np.zeros_like(binary, dtype=np.uint8)

    for i in range(binary.shape[0]):
        for j in range(binary.shape[1]):
            region = padded[i:i+se_size, j:j+se_size]
            if np.all(region == 255):
                output[i, j] = 255

    return output

def morphological_closing(binary, se_size=3):
    dilated = dilate(binary, se_size)
    closed = erode(dilated, se_size)
    return closed

import numpy as np

def connected_components(binary):
    """
    binary: 2D numpy array with values {0,255}
    
    returns:
    - labels: 2D array of component labels (0 = background)
    - components: list of dicts with area and bounding box
    """
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    visited = np.zeros((h, w), dtype=bool)

    components = []
    label = 0

    # 8-connected neighbors
    neighbors = [(-1,-1), (-1,0), (-1,1),
                 ( 0,-1),         ( 0,1),
                 ( 1,-1), ( 1,0), ( 1,1)]

    for i in range(h):
        for j in range(w):
            if binary[i, j] == 255 and not visited[i, j]:
                label += 1
                stack = [(i, j)]
                visited[i, j] = True
                labels[i, j] = label

                min_r, max_r = i, i
                min_c, max_c = j, j
                area = 0

                while stack:
                    r, c = stack.pop()
                    area += 1

                    min_r = min(min_r, r)
                    max_r = max(max_r, r)
                    min_c = min(min_c, c)
                    max_c = max(max_c, c)

                    for dr, dc in neighbors:
                        nr, nc = r + dr, c + dc
                        if (0 <= nr < h and 0 <= nc < w and
                            binary[nr, nc] == 255 and not visited[nr, nc]):
                            visited[nr, nc] = True
                            labels[nr, nc] = label
                            stack.append((nr, nc))

                components.append({
                    "label": label,
                    "area": area,
                    "bbox": (min_r, min_c, max_r, max_c)
                })

    return labels, components

def select_plate_candidates(
    components,
    min_area=500, # 0.005 * image_area
    min_aspect=2.0,
    max_aspect=8.0
):
    """
    components: list of dicts with keys ['label', 'area', 'bbox']
    
    returns:
    list of components that match plate-like geometry
    """
    candidates = []

    for c in components:
        min_r, min_c, max_r, max_c = c["bbox"]
        height = max_r - min_r + 1
        width = max_c - min_c + 1

        aspect = width / height if height > 0 else 0

        if (
            c["area"] >= min_area and
            min_aspect <= aspect <= max_aspect
        ):
            c_filtered = c.copy()
            c_filtered["aspect"] = aspect
            candidates.append(c_filtered)

    return candidates

