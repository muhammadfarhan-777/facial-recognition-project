# End-to-End Facial Recognition System on LFW

## Project summary

A face recognition system built from raw data to a web app. A Siamese network (one embedding network with shared weights) is designed and trained from scratch in PyTorch with triplet loss on LFW. It is tested by a separate script, served by FastAPI and used from a web frontend with image, video and webcam modes. No pretrained face recognition model or library is used. OpenCV's YuNet detector is used only to find, align and crop faces.

## Folder structure

| Path | Purpose |
|---|---|
| `explore_data.py` | Data exploration and plots |
| `data.py` | Reads the splits, caches aligned face crops, builds verification pairs |
| `core.py` | Embedding network, face detection and alignment, model loading |
| `train.py` | Triplet dataset, easy/semi-hard/hard mining, triplet loss, training |
| `set_threshold.py` | Chooses the identification threshold on validation people |
| `evaluate.py` | Separate testing script: verification, identification, plots |
| `app.py` | FastAPI backend, also serves the frontend |
| `frontend/` | HTML, JavaScript, jQuery, Bootstrap, Tailwind and custom CSS |
| `config/` | Train, validation and test splits |
| `training/create_splits.py` | Script that created the splits |
| `vision/models/` | YuNet face detector |
| `artifacts/face_model.pt` | Weights, configuration, preprocessing settings and thresholds |
| `results/` | Plots, training history and test report |

## Install

Requires Windows, macOS or Linux with 64-bit Python 3.10 to 3.13. Commands below are for Windows PowerShell.

```powershell
git clone https://github.com/muhammadfarhan-777/facial-recognition-project.git
cd facial-recognition-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The trained model is included, so you can go straight to **Run the app**.

## Dataset (needed only for training and testing)

Download the deep-funneled version of LFW (available on Kaggle) and place the person folders in `dataset/lfw-deepfunneled/lfw-deepfunneled/`. The dataset is not stored in this repository.

## Train

A GPU is recommended, for example a T4 on Google Colab.

```bash
python explore_data.py
python train.py --compare
python set_threshold.py
```

- `train.py --compare` trains easy, semi-hard and hard mining and keeps the model with the best validation AUC.
- `python train.py --mining semi-hard --epochs 40 --margin 0.3` trains a single setting.
- Run `set_threshold.py` after every training run.
- Delete the `cache/` folder if you change the dataset or face alignment.

## Test

```bash
python evaluate.py
```

The script loads the saved model and writes `results/test_report.txt` and the plots. It does no training.

## Run the app

```powershell
python -m uvicorn app:app --port 8001
```

Open http://127.0.0.1:8001. An internet connection is needed for the frontend libraries and fonts.

1. **Enrol & Gallery:** type a name, then upload photos or use the webcam (5 shots). The same page lists and removes people.
2. **Image:** choose a photo.
3. **Video:** choose an MP4 or WebM file, wait for processing, then play. The first 2 minutes are processed.
4. **Webcam:** press **Start camera**.
5. **Settings:** run the model on every 2nd, 3rd or 4th frame, and adjust the match distance.

The gallery is stored locally in `gallery/`. Enrol people again after retraining.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Model status and current threshold |
| `POST /api/settings` | Change the threshold |
| `POST /api/recognize` | Recognise all faces in an image (returns latency) |
| `POST /api/video` | Process a video, every Nth frame (returns FPS) |
| `WS /ws` | Live webcam stream (returns latency per frame) |
| `GET /api/gallery` | List enrolled people |
| `POST /api/enroll` | Enrol a person from one or more photos |
| `DELETE /api/gallery/{name}` | Remove a person |

The model is loaded once, when the server starts. Each face is returned with its box, name and distance.

## Method and design choices

- **Splits:** by identity (70/15/15), so test people are never seen in training or threshold selection.
- **Preprocessing:** faces are aligned on five landmarks to 112×112 and scaled to [-1, 1]. Training uses flips, small rotations and shifts, lighting changes and random occlusion.
- **Triplets:** a PyTorch `Dataset` and `DataLoader` supply batches of 32 people with 4 images each. Anchor, positive and negative triplets are mined inside each batch.
- **Network:** a small residual CNN. The same weights process anchor, positive and negative.
- **Embedding size:** 128, L2-normalised. It is compact and fast to compare, and LFW is too small to justify more.
- **Margin:** 0.2 on squared Euclidean distance (range 0 to 4), the value used in FaceNet.
- **Video and webcam smoothness:** between processed frames, video keeps the last boxes. The webcam view moves boxes gradually and takes a vote over the last five names.
- **Identification:** nearest class centroid. It did better than nearest neighbour in our test and averages out a single bad photo.
- **Unknown:** a face farther than the threshold from every centroid is labelled Unknown.

<<<<<<< HEAD
The current identity-disjoint training split has 428 identities with at least four detected images, but 1,175 with at least two. The default P=8, K=4 sampler uses 424 identities (53 batches) per epoch; P=16, K=2 uses 1,168 (73 batches) while keeping batch size 32. The latter is the recommended coverage experiment; it gives each identity one positive pair per batch instead of three. Incomplete P-groups are rotated deterministically by epoch in both training and validation. Training-only augmentation runs after face cropping and before resize/tensor conversion: horizontal flip (p=0.5), rotation (±10 degrees), and brightness/contrast jitter (±15%). Validation and testing retain the deterministic preprocessing transform. Semi-hard mining selects the farthest in-batch positive and nearest negative strictly inside the margin band. Compare the new run against an unchanged P=8, K=4 baseline rather than treating this as a guaranteed accuracy improvement.
=======
## Results
>>>>>>> 382d254 (fixed the issues, the project is now completed)

### Data exploration

LFW has 5,749 people and 13,233 images, all 250×250. It is highly imbalanced: 4,069 people (71%) have one image and the largest has 530.

| Split | People | Images |
|---|---|---|
| Train | 4,023 | 9,264 |
| Validation | 864 | 2,044 |
| Test | 862 | 1,925 |

Training uses the 1,175 training people who have at least two images.

![Data exploration](results/data_exploration.png)

### Triplet mining comparison (60 epochs each)

| Mining | Best validation AUC | Effect on training |
|---|---|---|
| Easy | 0.651 | Triplets already satisfy the margin, so the loss is about 0 and little is learned |
| Semi-hard | 0.985 | Fast, steady improvement |
| Hard | 0.989 | Slower start, best final result (selected) |

![Mining comparison](results/mining_comparison.png)

### Training and validation loss

The validation curve is a margin loss on fixed, randomly paired same/different distances. It is not mined like the training loss, so compare the trends and not the absolute values. Validation AUC is the metric used to select the model.

![Easy](results/loss_easy.png)
![Semi-hard](results/loss_semi-hard.png)
![Hard](results/loss_hard.png)

### Verification on unseen test people

| Metric | Value |
|---|---|
| Accuracy | 93.7% |
| ROC AUC | 0.984 |
| Distance threshold (chosen on validation) | 1.03 |

![ROC curve](results/roc.png)
![Distance histograms](results/distances.png)

### Identification on unseen test people (99-person gallery, 3 photos each)

| Method | Rank-1 | Known accepted | Strangers rejected |
|---|---|---|---|
| Class centroid | 81.5% | 74.1% | 67.0% |
| Nearest neighbour | 76.8% | 68.8% | 64.4% |

The identification threshold is 0.82, chosen on validation people to accept about 5% of strangers with a 10-person gallery. It is stricter than the verification threshold because a stranger is compared with many people.

![t-SNE of embeddings](results/tsne.png)
![Correct and wrong verification examples](results/examples.png)

## Limitations

- With a 99-person gallery, about one stranger in three is given an enrolled name.
- The training set is small, so difficult lighting, pose and occlusion reduce accuracy.
- There is no liveness check, so a photo of an enrolled person can be recognised.