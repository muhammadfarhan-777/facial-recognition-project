# End-to-End Facial Recognition System on LFW

This project uses Python and PyTorch for facial embeddings, a FastAPI backend, and the existing FaceLock HTML/CSS/JavaScript frontend. The LFW dataset, local gallery database, generated outputs, logs, and non-demo model weights are excluded from version control. The YuNet detector and selected demo checkpoint are included so the prototype can start from a clone.

## Backend API

From the project root, install dependencies and start the API:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

`GET /health` reports application status, model-load state, and selected device. `POST /embed` accepts an image as multipart form data under the `file` field and returns its 128-dimensional embedding. YuNet detection is required before any embedding. Inference defaults to one padded crop per detected face, using 25% context padding, RGB conversion, 160×160 resize, tensor conversion, and normalization with mean/std 0.5. Set `FACE_RECOGNITION_FACE_CROPS=false` to use the retained legacy full-image fallback for single-face images; group images are rejected in that mode rather than embedding the whole group repeatedly. The current checkpoint was trained on full LFW images: it accepts the same tensor shape, but crop embeddings are a different input distribution and are not guaranteed to recognize better. Its prior threshold is not calibrated for crops.

At startup, the API loads `models/weights/best_model_semi_hard_margin_0.3_30_epochs.pth` and the bundled CPU-capable YuNet detector from `vision/models/face_detection_yunet_2023mar.onnx`. The detector returns boxes in the decoded image's pixel coordinates. OpenCV Zoo's MIT license is included beside the model; OpenCV 4.8+ is required. YuNet is not perfect; difficult lighting, pose, blur, and occlusion can still cause misses or false detections.

If the checkpoint is missing or invalid, the API remains available in a degraded state; embedding and recognition return a service-unavailable response.

## Enrollment and recognition

- `POST /enroll` accepts `name` and repeated `files` multipart fields (1–20 images). It averages and L2-normalizes their embeddings, then stores the name and aggregate embedding in the ignored local database `gallery/recognition_gallery.sqlite3`; a name can be registered only once, ignoring case and surrounding whitespace.
- `GET /gallery` lists person IDs, names, and registration times without returning embeddings.
- `DELETE /gallery/{person_id}` removes a registration.
- `POST /recognize` accepts an image containing exactly one face and returns the best person only when the configured cosine threshold and best/second-best margin pass.
- `POST /recognize/faces` accepts a group image and returns one result and bounding box per detected face. An empty list means no face was detected.
- Upload recognition and live recognition both use `/recognize/faces`; each box is associated with the recognition result from that face's own crop and embedding. Enrollment uses the same crop pipeline and rejects multi-face enrollment photos rather than assigning one supplied name to several people. A timestamped SQLite backup is made before gallery inserts or deletes; existing backups are not overwritten.

Existing gallery entries may contain full-image embeddings; the schema has no preprocessing-version marker, so do not assume they are compatible with crop embeddings. The database is preserved; re-enroll identities from source photos before relying on crop-mode matches. The existing threshold/margin were selected for full-image preprocessing and are not crop-calibrated. Use `testing.evaluate_lfw_open_set` to select a crop threshold and margin from validation identities only and report held-out test metrics; do not lower thresholds by hand. Similarity is a score, not a probability. The current full-image model has previously shown poor open-set recognition and is not proven reliable on crops.

## FaceLock frontend

Start the API as shown above, then serve the existing frontend from the project root in another terminal:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500` in a browser. The frontend calls the API at `http://127.0.0.1:8000` by default; the API allows these local development origins through CORS. Camera access requires browser permission and localhost or HTTPS. Live recognition submits a resized, unmirrored frame about once per second; upload images and camera JPEG frames use the same EXIF-aware RGB decode and YuNet detector. Returned boxes are in submitted-frame coordinates, then scaled for display. The frontend shows backend-returned face boxes and scores and stops camera tracks when stopped or the page is left. The scanning line is a visual effect, not a detector. Unknown-person enrollment is manual, requires operator consent, and submits 3–5 full camera frames through the existing multi-photo endpoint so the backend applies the same preprocessing as recognition.

## Google Colab face-crop experiment (not run automatically)

In Colab, select **Runtime → Change runtime type → GPU**, then sync the current project source (including its manifests) into `/content/facial-recognition-project`. Colab's preinstalled CUDA-enabled PyTorch should be retained; install the remaining dependencies and verify the GPU:

```python
%cd /content/facial-recognition-project
%pip install fastapi httpx matplotlib numpy Pillow python-multipart scikit-learn "opencv-python>=4.8.0" uvicorn
import torch
import torchvision
assert torch.cuda.is_available(), "Select a GPU runtime before training."
print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))
```

Make sure the YuNet model asset is present (download it only if it was not included when syncing the project):

```python
from pathlib import Path
yunet = Path("vision/models/face_detection_yunet_2023mar.onnx")
if not yunet.is_file():
    !mkdir -p vision/models
    !wget -O vision/models/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

The train and validation manifests refer to `dataset/lfw-deepfunneled/lfw-deepfunneled`. If that data directory is not in the synced project, download and extract the LFW deepfunneled archive without editing either manifest:

```python
!wget -O /tmp/lfw-deepfunneled.tgz https://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz
!mkdir -p dataset/lfw-deepfunneled
!tar -xzf /tmp/lfw-deepfunneled.tgz -C dataset/lfw-deepfunneled
```

The current identity-disjoint training split has 428 identities with at least four detected images, but 1,175 with at least two. The default P=8, K=4 sampler uses 424 identities (53 batches) per epoch; P=16, K=2 uses 1,168 (73 batches) while keeping batch size 32. The latter is the recommended coverage experiment; it gives each identity one positive pair per batch instead of three. Incomplete P-groups are rotated deterministically by epoch in both training and validation. Training-only augmentation runs after face cropping and before resize/tensor conversion: horizontal flip (p=0.5), rotation (±10 degrees), and brightness/contrast jitter (±15%). Validation and testing retain the deterministic preprocessing transform. Semi-hard mining selects the farthest in-batch positive and nearest negative strictly inside the margin band. Compare the new run against an unchanged P=8, K=4 baseline rather than treating this as a guaranteed accuracy improvement.

```python
!python -m training.train --strategy semi_hard --margin 0.3 --p 16 --k 2 --epochs 40 --face-crops --early-stopping-patience 7 --lr-scheduler-patience 3 --artifact-suffix colab_face_crop_p16k2
```

The expected checkpoint is `models/weights/best_model_semi_hard_margin_0.3_colab_face_crop_p16k2.pth`. The unique suffix preserves earlier checkpoints; training refuses to overwrite that checkpoint if it already exists. No training is started by setup or tests.

The existing baseline was trained on full images (`face_crops=False` in its saved training history), whereas the candidate uses face crops. The comparison below intentionally evaluates both under the current crop-input pipeline; this measures the deployment change but puts the baseline outside its training input distribution. Do not interpret it as an isolated architecture comparison. Each checkpoint gets its own threshold selected using validation identities only; test labels are reserved for final metrics. The comparison output refuses to overwrite an existing result:

```python
!python -m testing.compare_checkpoints --baseline models/weights/best_model_semi_hard_margin_0.3_30_epochs.pth --candidate models/weights/best_model_semi_hard_margin_0.3_colab_face_crop_p16k2.pth --output results/metrics/colab_face_crop_p16k2_comparison.csv --face-crops
```

Run a controlled open-set evaluation (the script enrolls one reference image for selected identities and treats other identities as unknown). It selects both score threshold and ambiguity margin using validation identities only, then reports false-accept, false-reject, and known-person misidentification rates on held-out test identities. Face-crop preprocessing is the default; use `--full-images` for the fallback. Result files are never overwritten:

```python
!python -m testing.evaluate_lfw_open_set --checkpoint models/weights/best_model_semi_hard_margin_0.3_colab_face_crop_p16k2.pth --known-identities 100 --calibration-known-identities 100 --seed 43
```

The root `calibrate.py` uses the same application preprocessing and accepts `--checkpoint`; it is a personal-photo threshold suggestion, not a substitute for identity-disjoint validation/test evaluation. These evaluators do not train or modify the persistent application gallery.
