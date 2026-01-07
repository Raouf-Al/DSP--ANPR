from utils import * 
from Phase_1_plate_localization import * 

if __name__ == "__main__":
    img_loaded = load_image('image_samples/archive/TEST/N2.jpeg')
    # display_image(img_loaded)
    ## Phase 1:
    img_loaded_gray = apply_grayscale(img_loaded)
    # display_two_images(img_loaded, img_loaded_gray, 'Original Image', 'Grayscale')
    img_loaded_gray_equalized = apply_histogram_equalization(img_loaded_gray)

    kernal = gaussian_kernel(size = 5, sigma=1)
    img_loaded_gray_equalized_filtered = convolve2d(img_loaded_gray_equalized,kernal)

    edge_detected = edge_detection(img_loaded_gray_equalized_filtered)
    # display_two_images(img_loaded_gray_equalized_filtered, edge_detected, 'Before Edge Detection', 'After Edge Detection')
    # T = np.percentile(edge_detected, 90)
    # T = edge_detected.mean() + 1 * edge_detected.std()
    T = 0.3 * edge_detected.max()
    print(T)
    binary_edge_threshold = edge_threshold(edge_detected, threshold=T)
    display_two_images(img_loaded_gray_equalized, binary_edge_threshold, 'Preprocess Image', 'Edge Detected & Binarized Image')


    labels, components = connected_components(binary_edge_threshold)

    # print(f"Number of components: {len(components)}")


    image_height, image_width = binary_edge_threshold.shape[:2]
    image_area = image_height * image_width

    print(f'The area of image is {image_area}.\nThe minimum area of plate {0.005*image_area}\nThe maximum area of plate {0.3*image_area}')
    candidates = select_plate_candidates(components, min_area=0.001*image_area)
    # candidates = select_plate_candidates(components, min_area=500, min_aspect=2,max_aspect=8)

    print(f"Number of candidates: {len(candidates)}")

    for c in candidates:
        print(
            f"Label={c['label']}, "
            f"Area={c['area']}, "
            f"Aspect={c['aspect']:.2f}"
        )
    img_candidates = highlight_candidates(img_loaded, candidates)
    # display_image(img_candidates)

    roi = crop_plate_roi(img_loaded,candidates,margin=0.8)
    display_image(roi)
    # print('Starting the finding cotours process')
    # _, contours = find_countours(binary_edge_threshold)
    # roi = crop_from_contour(img_loaded, contours)
    # display_image(roi)