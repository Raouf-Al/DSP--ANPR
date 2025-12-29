from utils import * 
from Phase_1_plate_localization import * 

if __name__ == "__main__":
    img_loaded = load_image('image_samples/archive/TEST/N3.jpeg')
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
    display_two_images(img_loaded, binary_edge_threshold, 'Before', 'After')

    labels, components = connected_components(binary_edge_threshold)

    print(f"Number of components: {len(components)}")


    image_height, image_width = binary_edge_threshold.shape[:2]
    image_area = image_height * image_width

    print(0.01*image_area)
    # candidates = select_plate_candidates(components,min_area=0.1*image_area)
    candidates = select_plate_candidates(components,min_area=500)

    print(f"Number of candidates: {len(candidates)}")

    for c in candidates:
        print(
            f"Label={c['label']}, "
            f"Area={c['area']}, "
            f"Aspect={c['aspect']:.2f}"
        )
    img_candidates = highlight_candidates(img_loaded, candidates)
    display_image(img_candidates)
