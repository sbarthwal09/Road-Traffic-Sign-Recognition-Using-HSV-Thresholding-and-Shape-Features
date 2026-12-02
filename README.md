# Road Traffic Sign Recognition

A classical computer vision project that detects and categorizes traffic signs in still images using HSV color thresholds and geometric features. It includes a Tkinter desktop interface, a reusable OpenCV detector, and a small annotated image set. No trained model is required.


## Requirements

- Python 3.10 or newer, with Tkinter installed and a graphical desktop session for the GUI.
- OpenCV, NumPy, and Pillow.

From the project root, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the desktop app

```powershell
python gui.py
```

The app automatically loads and processes `assets/testset/T01.jpg` if that file exists. To use another image, click **Open image**, select a JPEG, PNG, or BMP, and click **Run detection**. The output shows bounding boxes and labels; the log shows up to five detections with their color, shape, confidence, and dimensions. Click **Save result** to save the annotated image as JPEG or PNG.


## How it works

1. Resize images wider than 1,000 pixels for processing, then convert from BGR to HSV.
2. Threshold red, blue, and yellow regions and apply morphological opening.
3. Extract contours and filter them by area, position, aspect ratio, circularity, solidity, and color purity.
4. Compare contours with shape templates and polygon approximations. Rules use color, shape, and interior statistics to assign labels, including warning, no entry, speed limit, stop, prohibitory, mandatory, and information signs.
5. Score candidates using shape similarity and area, suppress strongly overlapping boxes, and return coordinates in the original image's scale.

The confidence value is a heuristic score, not a calibrated probability. The detector identifies broad sign categories; it does not read speed-limit numbers or other text. Fixed thresholds and contour rules can be sensitive to lighting, occlusion, perspective, small signs, image borders, and similarly colored objects. Results should not be relied on for safety-critical driving decisions.


## Evaluate the sample set

Run from the project root:

```powershell
python assets/evaluate.py
```

The script reads the 20 cases and ground-truth categories in `assets/testset.json`, prints expected and detected categories and processing times, and writes annotated images to `assets/results/` and detailed records to `assets/results.json`. It reports mean runtime but does not calculate precision or recall. Running it again overwrites those output files. The metadata also contains the source, credit, and license information for each sample image.


## Project files

- `tsr.py` — detection pipeline, configuration, data classes, and annotation helper.
- `gui.py` — Tkinter desktop interface and screenshot option.
- `assets/evaluate.py` — batch evaluation and output generation.
- `assets/testset.json` and `assets/testset/` — sample metadata and images.
- `requirements.txt` — Python dependencies.


## Result

![alt text](image.png)