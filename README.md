# ANPR (Automatic Number Plate Recognition) — DSP Project

Simple ANPR pipeline implemented in Python (image processing + OCR). The workspace contains notebooks, helper scripts, and a saved MNIST model used for character classification experiments.

## Repo structure
- [main.ipynb](main.ipynb) — end-to-end demo notebook (Phase 1 → Phase 3).  
- [test.py](test.py) — quick script run for Phase 1 (example usage).  
- [Phase_1_plate_localization.py](Phase_1_plate_localization.py) — plate detection / preprocessing. Key symbols:
  - [`Phase_1_plate_localization.apply_grayscale`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.apply_histogram_equalization`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.gaussian_kernel`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.edge_detection`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.edge_threshold`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.connected_components`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.select_plate_candidates`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.crop_plate_roi`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.find_countours`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.crop_from_contour`](Phase_1_plate_localization.py)

- [Phase_2_charactar_recognition.py](Phase_2_charactar_recognition.py) — character segmentation and filtering. Key symbols:
  - [`Phase_2_charactar_recognition.connected_components`](Phase_2_charactar_recognition.py)
  - [`Phase_2_charactar_recognition.remove_small_components`](Phase_2_charactar_recognition.py)
  - [`Phase_2_charactar_recognition.extract_character_components`](Phase_2_charactar_recognition.py)
  - [`Phase_2_charactar_recognition.filter_character_components`](Phase_2_charactar_recognition.py)

- [Phase_3_character_classification.py](Phase_3_character_classification.py) — character postprocessing + OCR. Key symbols:
  - [`Phase_3_character_classification.smart_resize_to_28`](Phase_3_character_classification.py)
  - [`Phase_3_character_classification.erode_characters`](Phase_3_character_classification.py)
  - [`Phase_3_character_classification.recognize_character_easyocr`](Phase_3_character_classification.py)
  - [`Phase_3_character_classification.recognize_plate_easyocr`](Phase_3_character_classification.py)

- [utils.py](utils.py) — utilities (I/O, plotting, convolution). Key symbols:
  - [`utils.load_image`](utils.py)
  - [`utils.display_image`](utils.py)
  - [`utils.display_two_images`](utils.py)
  - [`utils.convolve2d`](utils.py)
  - [`utils.highlight_candidates`](utils.py)

- [keras_example.ipynb](keras_example.ipynb) — MNIST training example (used to produce `my_mnist_model.keras`).  
- `my_mnist_model.keras` — saved Keras model (MNIST).  
- [image_samples/](image_samples/) — example images and annotations.

## Quick start

1. Create virtualenv and install requirements:
```sh
python -m venv venv
venv\Scripts\activate   # or: source venv/bin/activate
pip install -r requirements.txt
```
(If `requirements.txt` is not present, typical packages: numpy, opencv-python, matplotlib, scipy, easyocr, pillow, tensorflow.)

2. Open the demo notebook:
- Open [main.ipynb](main.ipynb) in Jupyter / VS Code and run cells.

3. Or run the test script:
```sh
python test.py
```
`test.py` uses:
- [`utils.load_image`](utils.py)
- functions from [`Phase_1_plate_localization.py`](Phase_1_plate_localization.py).

## Pipeline overview
- Phase 1 — preprocessing & plate localization: grayscale, histogram equalization, Gaussian smoothing, Sobel edge detection, thresholding, connected components and contour-based plate cropping. See [`Phase_1_plate_localization.py`](Phase_1_plate_localization.py).
- Phase 2 — character segmentation: remove small components, extract connected components from plate ROI and filter by geometric heuristics. See [`Phase_2_charactar_recognition.py`](Phase_2_charactar_recognition.py).
- Phase 3 — classification: resize/pad character images to 28×28, morphological cleanup, OCR via EasyOCR (or replace with the saved model). See [`Phase_3_character_classification.py`](Phase_3_character_classification.py).

## Notes & tips
- Contour-based detection uses [`Phase_1_plate_localization.find_countours`](Phase_1_plate_localization.py) and [`Phase_1_plate_localization.crop_from_contour`](Phase_1_plate_localization.py). If plates are missed, tune thresholding and the candidate filters: [`Phase_1_plate_localization.select_plate_candidates`](Phase_1_plate_localization.py).
- Visualization helpers: [`utils.display_two_images`](utils.py) and [`utils.highlight_candidates`](utils.py).
- The notebook [keras_example.ipynb](keras_example.ipynb) demonstrates training and saving `my_mnist_model.keras`.

## Contact / Attribution
Project created for a university DSP ANPR assignment. Use and modify as needed.

```// filepath: README.md
# ANPR (Automatic Number Plate Recognition) — DSP Project

Simple ANPR pipeline implemented in Python (image processing + OCR). The workspace contains notebooks, helper scripts, and a saved MNIST model used for character classification experiments.

## Repo structure
- [main.ipynb](main.ipynb) — end-to-end demo notebook (Phase 1 → Phase 3).  
- [test.py](test.py) — quick script run for Phase 1 (example usage).  
- [Phase_1_plate_localization.py](Phase_1_plate_localization.py) — plate detection / preprocessing. Key symbols:
  - [`Phase_1_plate_localization.apply_grayscale`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.apply_histogram_equalization`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.gaussian_kernel`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.edge_detection`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.edge_threshold`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.connected_components`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.select_plate_candidates`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.crop_plate_roi`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.find_countours`](Phase_1_plate_localization.py)
  - [`Phase_1_plate_localization.crop_from_contour`](Phase_1_plate_localization.py)

- [Phase_2_charactar_recognition.py](Phase_2_charactar_recognition.py) — character segmentation and filtering. Key symbols:
  - [`Phase_2_charactar_recognition.connected_components`](Phase_2_charactar_recognition.py)
  - [`Phase_2_charactar_recognition.remove_small_components`](Phase_2_charactar_recognition.py)
  - [`Phase_2_charactar_recognition.extract_character_components`](Phase_2_charactar_recognition.py)
  - [`Phase_2_charactar_recognition.filter_character_components`](Phase_2_charactar_recognition.py)

- [Phase_3_character_classification.py](Phase_3_character_classification.py) — character postprocessing + OCR. Key symbols:
  - [`Phase_3_character_classification.smart_resize_to_28`](Phase_3_character_classification.py)
  - [`Phase_3_character_classification.erode_characters`](Phase_3_character_classification.py)
  - [`Phase_3_character_classification.recognize_character_easyocr`](Phase_3_character_classification.py)
  - [`Phase_3_character_classification.recognize_plate_easyocr`](Phase_3_character_classification.py)

- [utils.py](utils.py) — utilities (I/O, plotting, convolution). Key symbols:
  - [`utils.load_image`](utils.py)
  - [`utils.display_image`](utils.py)
  - [`utils.display_two_images`](utils.py)
  - [`utils.convolve2d`](utils.py)
  - [`utils.highlight_candidates`](utils.py)

- [keras_example.ipynb](keras_example.ipynb) — MNIST training example (used to produce `my_mnist_model.keras`).  
- `my_mnist_model.keras` — saved Keras model (MNIST).  
- [image_samples/](image_samples/) — example images and annotations.

## Quick start

1. Create virtualenv and install requirements:
```sh
python -m venv venv
venv\Scripts\activate   # or: source venv/bin/activate
pip install -r requirements.txt
```
(If `requirements.txt` is not present, typical packages: numpy, opencv-python, matplotlib, scipy, easyocr, pillow, tensorflow.)

2. Open the demo notebook:
- Open [main.ipynb](main.ipynb) in Jupyter / VS Code and run cells.

3. Or run the test script:
```sh
python test.py
```
`test.py` uses:
- [`utils.load_image`](utils.py)
- functions from [`Phase_1_plate_localization.py`](Phase_1_plate_localization.py).

## Pipeline overview
- Phase 1 — preprocessing & plate localization: grayscale, histogram equalization, Gaussian smoothing, Sobel edge detection, thresholding, connected components and contour-based plate cropping. See [`Phase_1_plate_localization.py`](Phase_1_plate_localization.py).
- Phase 2 — character segmentation: remove small components, extract connected components from plate ROI and filter by geometric heuristics. See [`Phase_2_charactar_recognition.py`](Phase_2_charactar_recognition.py).
- Phase 3 — classification: resize/pad character images to 28×28, morphological cleanup, OCR via EasyOCR (or replace with the saved model). See [`Phase_3_character_classification.py`](Phase_3_character_classification.py).

## Notes & tips
- Contour-based detection uses [`Phase_1_plate_localization.find_countours`](Phase_1_plate_localization.py) and [`Phase_1_plate_localization.crop_from_contour`](Phase_1_plate_localization.py). If plates are missed, tune thresholding and the candidate filters: [`Phase_1_plate_localization.select_plate_candidates`](Phase_1_plate_localization.py).
- Visualization helpers: [`utils.display_two_images`](utils.py) and [`utils.highlight_candidates`](utils.py).
- The notebook [keras_example.ipynb](keras_example.ipynb) demonstrates training and saving `my_mnist_model.keras`.

## Contact / Attribution
Project created for a university DSP ANPR assignment. Use and modify as needed.
