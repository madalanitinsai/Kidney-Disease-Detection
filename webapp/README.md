# KidneyScan CT Classifier

An educational Flask application for exploring the project's trained kidney CT image classifier. It uses the existing `kidney_classifier_model.h5` in the project root without copying, modifying, or retraining it.

> **Medical disclaimer:** This is an educational classification project, not a medical diagnosis system. It must not replace professional medical evaluation.

## Features

- JPG, JPEG, and PNG selection with drag-and-drop, preview, and upload validation.
- Single-image predictions from the actual trained Keras model.
- Predicted class, confidence, and class-wise probabilities from the model's softmax output.
- Responsive dark dashboard based on the supplied UI reference.
- Command-line evaluation on the existing labeled test split, including accuracy, macro precision/recall/F1, weighted F1, and a confusion matrix.
- Uploaded scan bytes are processed in memory and are not saved to disk.

## Verified model and training details

The accompanying training code and saved H5 model confirm:

- Architecture: MobileNetV2 feature extractor with a four-unit Dense softmax output (`kidney_mobilenetv2`).
- Input: RGB, 160 × 160 pixels; model input tensor shape `(None, 160, 160, 3)`.
- Training input pipeline: TensorFlow image decoding followed by `tf.image.resize(..., antialias=True)`, yielding float pixels in the 0–255 range. The saved model applies MobileNetV2 scaling internally.
- Class index order: `Cyst`, `Normal`, `Stone`, `Tumor`.
- Output: four class probabilities in that same order.
- The H5 was saved with Keras 3.13.2. The runtime loader drops the obsolete `quantization_config` deserialization field from the Dense layer configuration only; model weights and the source model file remain unchanged.

The workspace provides one visual UI reference image. The original prompt mentioned three references, but two were not available, so this implementation follows the available image.

## Project structure

```text
webapp/
├── app.py
├── evaluate.py
├── model_runtime.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── script.js
```

The model stays at `..\kidney_classifier_model.h5`; the test split stays at `..\kidney_dataset_4000\test\`. The app does not persist uploaded images.

## Setup on Windows PowerShell

Run these commands from the project root:

```powershell
cd .\webapp
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The model is loaded once when the server starts. If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current terminal and activate again.

## Predict an image

Choose a JPG/JPEG/PNG file or drop it onto the scan panel, then select **Analyze scan**. The app limits uploads to 16 MB and rejects unsupported, corrupt, or excessively large images. **Reset** clears the preview and displayed result. Scores shown in the interface are taken directly from the loaded model; no placeholder or simulated prediction is used.

## Evaluate the held-out test split

From `webapp/`, run:

```powershell
python .\evaluate.py
```

The default test directory is `..\kidney_dataset_4000\test\`, with labels read from its class subfolders. The command reports actual image count, correct and incorrect predictions, accuracy, macro precision/recall/F1, weighted F1, and the confusion matrix (rows are actual labels; columns are predicted labels). To save the output:

```powershell
python .\evaluate.py --output .\test-evaluation.json
```

To evaluate another class-folder test split:

```powershell
python .\evaluate.py --test-dir "D:\path\to\test" --output .\test-evaluation.json
```

Test images are only read for evaluation. This application does not train the model or modify the dataset.

## Limitations

- Dataset splits are grouped by exact file hashes, not patient identifiers; patient-level separation could not be verified because the supplied data has no patient IDs.
- Evaluation metrics describe only the supplied held-out test split and are not evidence of clinical performance.
- The model and dataset must remain in their current project-root locations for the default paths to work.
