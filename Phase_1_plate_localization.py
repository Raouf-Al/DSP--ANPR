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
    
    # neighbors = [(-1,0),
    #          ( 0,-1), (0,1),
    #          ( 1,0)]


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
    # max_area = 20000,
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
            # c["area"] <= max_area and
            min_aspect <= aspect <= max_aspect
        ):
            c_filtered = c.copy()
            c_filtered["aspect"] = aspect
            candidates.append(c_filtered)

    return candidates

def crop_plate_roi(image, candidates, margin=0.08):
    """
    image: original image (H,W) or (H,W,3)
    candidates: list from select_plate_candidates
    margin: fractional padding around bbox

    returns: cropped plate ROI (numpy array)
    """
    if not candidates:
        return None

    H, W = image.shape[:2]

    # Typical plate aspect ratio (rough average)
    target_aspect = 4.0

    best_score = -1
    best = None

    for c in candidates:
        min_r, min_c, max_r, max_c = c["bbox"]

        height = max_r - min_r + 1
        width  = max_c - min_c + 1

        bbox_area = width * height
        edge_area = c["area"]

        # ---- 1. edge density (key improvement) ----
        edge_density = edge_area / bbox_area

        # ---- 2. aspect ratio closeness ----
        aspect = width / height
        aspect_score = 1 - abs(aspect - target_aspect) / target_aspect
        aspect_score = max(aspect_score, 0)

        # ---- 3. size prior (avoid huge background regions) ----
        size_score = min(bbox_area / (0.15 * H * W), 1.0)

        # ---- combined score ----
        score = (
            0.5 * edge_density +
            0.3 * aspect_score +
            0.2 * size_score
        )

        if score > best_score:
            best_score = score
            best = c

    # ---- crop using best candidate ----
    min_r, min_c, max_r, max_c = best["bbox"]

    h = max_r - min_r + 1
    w = max_c - min_c + 1

    pad_r = int(margin * h)
    pad_c = int(margin * w)

    min_r = max(0, min_r - pad_r)
    min_c = max(0, min_c - pad_c)
    max_r = min(H - 1, max_r + pad_r)
    max_c = min(W - 1, max_c + pad_c)

    roi = image[min_r:max_r + 1, min_c:max_c + 1]

    return roi


import cv2
from matplotlib import pyplot as plt
import numpy as np
import imutils

def find_countours(img_edged,k=10):
    'Return 2'
    keypoints = cv2.findContours(img_edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(keypoints)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:k]
    location = None
    for contour in contours:
        approx = cv2.approxPolyDP(contour, 15, True)
        if len(approx) == 4:
            location = approx
            break
    return contours,location

def crop_from_contour(image, contour, margin=0.05):
    """
    image: original image
    contour: output of find_contours (4 points)
    margin: fractional padding
    """

    if contour is None:
        return None

    # reshape to (4,2)
    pts = contour.reshape(-1, 2)

    xs = pts[:, 0]
    ys = pts[:, 1]

    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()

    h, w = image.shape[:2]

    # add margin
    box_w = max_x - min_x
    box_h = max_y - min_y

    pad_x = int(margin * box_w)
    pad_y = int(margin * box_h)

    min_x = max(0, min_x - pad_x)
    min_y = max(0, min_y - pad_y)
    max_x = min(w - 1, max_x + pad_x)
    max_y = min(h - 1, max_y + pad_y)

    # crop
    roi = image[min_y:max_y+1, min_x:max_x+1]

    return roi
