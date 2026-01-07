import easyocr

import cv2
import numpy as np

def erode_characters(binary_image, kernel_size=(3, 3), iterations=1):
    """
    binary_image: 2D numpy array (0 / 255), characters = white
    kernel_size: size of erosion kernel
    iterations: number of erosion passes

    returns: eroded binary image
    """
    kernel = np.ones(kernel_size, dtype=np.uint8)
    eroded = cv2.erode(binary_image, kernel, iterations=iterations)
    return eroded



def smart_resize_to_28(img):
    """
    Resize image to 28x28 while preserving aspect ratio
    and padding with white pixels.

    img: numpy array (H,W) or (H,W,1)
    returns: (28,28) numpy array
    """

    if img.ndim == 3:
        img = img.squeeze()

    h, w = img.shape

    # Scale so the largest side becomes 28
    scale = 28 / max(h, w)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create white canvas
    canvas = np.ones((28, 28), dtype=resized.dtype) * 255

    # Center the resized image
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


reader = easyocr.Reader(
    ['en'],        # language
    gpu=False      # True if you have CUDA
)

def recognize_character_easyocr(char_img):
    result = reader.readtext(
        char_img,
        detail=0,       # only text
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    if len(result) == 0:
        return "?"

    return result[0]

def recognize_plate_easyocr(character_images):
    plate = ""
    for img in character_images:
        plate += recognize_character_easyocr(img)
    return plate
