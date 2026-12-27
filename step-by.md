# Run and Push the FaceLock Prototype

These steps run the existing CPU-capable prototype on Windows. No LFW download or training run is needed to start the app.

## 1. Clone the GitHub repository

```powershell
git clone https://github.com/muhammadfarhan-777/facial-recognition-project.git
Set-Location facial-recognition-project
```

The repository includes the YuNet detector and the demo checkpoint. Verify both files exist:

```powershell
Test-Path vision\models\face_detection_yunet_2023mar.onnx
Test-Path models\weights\best_model_semi_hard_margin_0.3_30_epochs.pth
```

Both commands should print `True`.

## 2. Install Python dependencies

Create a virtual environment and install the requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Start the backend

In PowerShell, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Check the API at `http://127.0.0.1:8000/health`; interactive API documentation is at `http://127.0.0.1:8000/docs`. Keep this terminal running.

## 4. Start the frontend

Open a second PowerShell window, change to the repository root, and run:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500` in a browser. Allow camera access if using live recognition; camera access requires localhost or HTTPS. Stop either server with `Ctrl+C`.

## 5. Run automated tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 6. Push later changes to GitHub

Review the worktree and stage only intended project files. Do not add local datasets, gallery databases/backups, logs, generated results, or `Cmd.txt`.

```powershell
git status --short
git add .gitignore README.md step-by.md main.py requirements.txt calibrate.py backend frontend testing training vision tests
git add -f models/weights/best_model_semi_hard_margin_0.3_30_epochs.pth vision/models/face_detection_yunet_2023mar.onnx
git status --short
git commit -m "Document and package runnable FaceLock prototype"
git push origin main
```

Complete GitHub authentication if Git prompts for it. Verify the pushed commit on the repository page.

## Prototype limitations

The demo checkpoint was trained on full LFW images, while current recognition uses padded face crops. The API can run, but recognition accuracy on this changed input distribution is not guaranteed or calibrated. Do not present the prototype as validated recognition. The LFW image dataset is not included in the Git repository; it is only needed for training and evaluation. The SQLite gallery is local and should not be committed.
