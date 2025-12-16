from PIL import Image
import numpy as np
# Let's start with the processing steps
import matplotlib.pyplot as plt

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

def generate_image(pixels_h, pixels_v, gray = False):
    "Returns a numpay array of image with specific dimensions"
    if gray:
        return np.random.randint(0,256, size = (pixels_h,pixels_v))
    else:
        return np.random.randint(0,256, size = (pixels_h,pixels_v, 3))

def turn_gray(img_array):
    gray = 0.299*img_array[:,:,0] + 0.587*img_array[:,:,1] + 0.114*img_array[:,:,2]
    gray = gray.astype(np.uint8)
    return gray

if __name__ == "__main__":
    img = generate_image(64, 64)
    display_image(img,)
    
    gray_img = turn_gray(img)
    display_image(gray_img,accurate=True)