from utils import * 
from Phase_1_plate_localization import * 

if __name__ == "__main__":
    img = generate_image(16, 16)
    img_loaded = load_image('image_samples/TEST.jpeg')
    # display_image(img_loaded)
    
    img_loaded_gray = apply_grayscale(img_loaded)
    # display_image(img_loaded_gray, accurate=True)

    img_loaded_gray_equalized = apply_histogram_equalization(img_loaded_gray)
    # display_image(img_loaded_gray_equalized,accurate=True)

    kernal = gaussian_kernel(size = 5, sigma=1)
    img_loaded_gray_equalized_filtered = convolve2d(img_loaded_gray_equalized,kernal)
    # display_image(img_loaded_gray_equalized_filtered,accurate=True)

    # # ---- Display side by side ----
    # display_two_images(
    #     img_loaded_gray_equalized,
    #     img_loaded_gray_equalized_filtered,
    #     title1="Histogram Equalized",
    #     title2="Gaussian Denoised",
    #     accurate=True
    # )

    edge_detected = edge_detection(img_loaded_gray_equalized_filtered)
    # display_two_images(img_loaded_gray_equalized_filtered, edge_detected, 'Before Detection', 'After Detection')
    # T = np.percentile(edge_detected, 90)
    # T = edge_detected.mean() + 0.5 * edge_detected.std()
    T = 0.3 * edge_detected.max()
    print(T)
    binary_edge_threshold = edge_threshold(edge_detected, threshold=T)
    display_two_images(edge_detected, binary_edge_threshold, 'Before', 'After')
    
