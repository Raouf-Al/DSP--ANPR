from PIL import Image
import numpy as np
# Let's start with the processing steps
import matplotlib.pyplot as plt
# Utility functions
def load_image(path):
    '''Return np array of image'''
    img = Image.open(path)
    return np.array(img)

def display_image(ima_array, accurate = False):
    '''Display image from numpay array'''
    if accurate:
        plt.imshow(ima_array, cmap='gray')
    else:
        plt.imshow(ima_array)
    plt.axis('off')
    plt.show()
def display_two_images(img1, img2, title1="Image 1", title2="Image 2", accurate=False):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.title(title1)
    if accurate:
        plt.imshow(img1, cmap='gray', vmin=0, vmax=255)
    else:
        plt.imshow(img1, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(title2)
    if accurate:
        plt.imshow(img2, cmap='gray', vmin=0, vmax=255)
    else:
        plt.imshow(img2, cmap='gray')
    plt.axis('off')

    plt.show()

def generate_image(pixels_h, pixels_v, gray = False):
    "Returns a numpay array of image with specific dimensions"
    if gray:
        return np.random.randint(0,256, size = (pixels_h,pixels_v))
    else:
        return np.random.randint(0,256, size = (pixels_h,pixels_v, 3))

def convolve2d(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    output = np.zeros_like(image, dtype=np.float64)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output

def highlight_candidates(image, candidates, color=(255, 0, 0)):
    """
    image: numpy array (H,W) or (H,W,3)
    candidates: list of dicts with key 'bbox' = (min_r, min_c, max_r, max_c)
    color: RGB tuple for bounding box

    returns: image with bounding boxes drawn
    """
    vis = image.copy()

    # Ensure RGB
    if vis.ndim == 2:
        vis = np.stack([vis, vis, vis], axis=2)

    plt.figure(figsize=(8, 6))
    plt.imshow(vis)
    plt.axis("off")

    for c in candidates:
        min_r, min_c, max_r, max_c = c["bbox"]
        label = c["label"]

        # Draw bounding box
        plt.plot(
            [min_c, max_c, max_c, min_c, min_c],
            [min_r, min_r, max_r, max_r, min_r],
            color=np.array(color) / 255,
            linewidth=2
        )

        # Draw label text (top-left corner)
        plt.text(
            min_c,
            min_r - 5,
            f"Label {label}",
            color="yellow",
            fontsize=10,
            weight="bold"
        )

    plt.show()