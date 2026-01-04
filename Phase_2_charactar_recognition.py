# from Phase_1_plate_localization import connected_components
import numpy as np

def remove_small_components(binary_plate, min_area):
    """
    binary_plate: (H,W) binary image
    min_area: minimum pixel count to keep

    returns: cleaned binary image
    """
    labels, components = connected_components(binary_plate)
    cleaned = np.zeros_like(binary_plate)

    for c in components:
        if c["area"] >= min_area:
            label = c["label"]
            cleaned[labels == label] = 255

    return cleaned

import numpy as np
from scipy import ndimage

def connected_components(binary_image):
    """
    binary_image: 2D numpy array
                  foreground = 255 (or >0), background = 0

    returns:
        labels: 2D array with component labels
        components: list of dicts with keys:
            - label
            - area
            - bbox (min_r, min_c, max_r, max_c)
    """
    # Ensure binary: foreground = 1, background = 0
    binary = (binary_image > 0).astype(np.uint8)

    # 8-connectivity structure
    structure = np.ones((3, 3), dtype=np.uint8)

    labels, num_labels = ndimage.label(binary, structure=structure)

    components = []

    for label in range(1, num_labels + 1):
        coords = np.where(labels == label)
        area = len(coords[0])

        min_r = coords[0].min()
        max_r = coords[0].max()
        min_c = coords[1].min()
        max_c = coords[1].max()

        components.append({
            "label": label,
            "area": area,
            "bbox": (min_r, min_c, max_r, max_c)
        })

    return labels, components


def extract_character_components(binary_plate):
    """
    returns: list of connected components (character candidates)
    """
    _, components = connected_components(binary_plate)
    return components

def filter_character_components(components, plate_shape):
    """
    components: list from connected_components
    plate_shape: (H,W)

    returns: filtered character components
    """
    H, W = plate_shape
    chars = []



    for c in components:
        min_r, min_c, max_r, max_c = c["bbox"]
        h = max_r - min_r + 1
        w = max_c - min_c + 1
        area = c["area"]

        height_ratio = h / H
        width_ratio  = w / W
        aspect_ratio = h / max(w, 1)
        fill_ratio   = area / (h * w)
        
        if (
            0.25 < height_ratio < 0.85 and     # allow shorter letters
            0.01 < width_ratio  < 0.18 and     # avoid plate-wide blobs
            aspect_ratio > 1.2 and             # characters are tall
            0.15 < fill_ratio < 0.9             # reject hollow frames / noise
        ):
            chars.append(c)

    return chars


