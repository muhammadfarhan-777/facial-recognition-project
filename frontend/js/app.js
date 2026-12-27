"use strict";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const MAX_ENROLLMENT_PHOTOS = 20;
const UNKNOWN_ENROLLMENT_MIN_PHOTOS = 3;
const UNKNOWN_ENROLLMENT_MAX_PHOTOS = 5;
const LIVE_FRAME_INTERVAL_MS = 1000;
const LIVE_FRAME_MAX_DIMENSION = 960;

const state = {
  stream: null,
  recognitionFile: null,
  previewUrl: null,
  enrollmentFiles: [],
  recognizing: false,
  embedding: false,
  enrolling: false,
  cameraStarting: false,
  liveStarting: false,
  live: false,
  liveSession: 0,
  liveErrorShown: false,
  liveAbortController: null,
  liveFrameSize: null,
  enrollmentTargetBox: null,
  enrollmentTargetCenter: null,
  unknownPhotos: [],
  unknownPhotoUrls: [],
  unknownEnrolling: false,
  lastUnknownCaptureAt: Number.NEGATIVE_INFINITY,
  toastTimer: null,
  healthTimer: null,
};

const $ = (id) => document.getElementById(id);

function apiBase() {
  return ($("api").value.trim() || DEFAULT_API_BASE).replace(/\/+$/, "");
}

function endpoint(path) {
  return `${apiBase()}${path.startsWith("/") ? path : `/${path}`}`;
}

async function apiRequest(path, options = {}) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  const externalSignal = options.signal;
  const requestOptions = { ...options };
  delete requestOptions.signal;
  const abortFromCaller = () => controller.abort();
  if (externalSignal?.aborted) {
    controller.abort();
  } else {
    externalSignal?.addEventListener("abort", abortFromCaller, { once: true });
  }

  try {
    const response = await fetch(endpoint(path), {
      ...requestOptions,
      signal: controller.signal,
    });
    const responseText = await response.text();
    let payload = null;

    if (responseText) {
      try {
        payload = JSON.parse(responseText);
      } catch {
        payload = null;
      }
    }

    if (!response.ok) {
      const detail = payload?.detail;
      const detailMessage =
        detail && typeof detail === "object" ? detail.message : detail;
      const message = Array.isArray(detail)
        ? detail.map((item) => item.msg).join("; ")
        : detailMessage || `Request failed with HTTP ${response.status}.`;
      const error = new Error(message);
      error.status = response.status;
      error.code = detail && typeof detail === "object" ? detail.code : null;
      throw error;
    }

    return payload;
  } catch (error) {
    if (error.name === "AbortError") {
      if (externalSignal?.aborted) {
        throw error;
      }
      throw new Error("The request timed out. Check that the API is running.");
    }
    if (error instanceof TypeError) {
      throw new Error("Could not reach the API. Check its address and connection.");
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
    externalSignal?.removeEventListener("abort", abortFromCaller);
  }
}

function notify(message, type = "info") {
  const toast = $("toast");
  toast.textContent = message;
  toast.dataset.type = type;
  toast.hidden = false;
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => {
    toast.hidden = true;
  }, 4200);
}

function setHealth(stateName, title, detail) {
  const indicator = $("health-indicator");
  indicator.dataset.state = stateName;
  $("health-text").textContent = title;
  $("health-detail").textContent = detail;
}

function updateDocsLink() {
  try {
    const docsUrl = new URL(`${apiBase()}/docs`);
    $("docs-link").href = docsUrl.href;
    $("docs-link").setAttribute("aria-disabled", "false");
  } catch {
    $("docs-link").href = "#";
    $("docs-link").setAttribute("aria-disabled", "true");
  }
}

async function checkHealth() {
  const button = $("health-refresh");
  button.disabled = true;
  setHealth("checking", "Checking API", apiBase());

  try {
    const health = await apiRequest("/health");
    if (health.model_loaded) {
      setHealth(
        "online",
        "Backend connected",
        `Model ready on ${health.device}.`,
      );
    } else {
      setHealth(
        "degraded",
        "Backend in degraded mode",
        health.model_error || "The embedding model is unavailable.",
      );
    }
  } catch (error) {
    setHealth("offline", "Backend offline", error.message);
  } finally {
    button.disabled = false;
  }
}

function updateRecognitionControls() {
  const hasImage = Boolean(state.recognitionFile);
  $("scan").disabled = !hasImage || state.recognizing || state.live;
  $("embed").disabled = !hasImage || state.embedding || state.live;
  $("capture").disabled = !state.stream || state.cameraStarting || state.live;
  $("cam").disabled = state.cameraStarting || state.liveStarting || state.live;
  $("upload").disabled = state.live || state.cameraStarting;
  $("live-start").disabled = state.live || state.liveStarting || state.cameraStarting;
  $("live-stop").hidden = !state.live;
  $("live-stop").disabled = !state.live;
  $("cam-label").textContent = state.stream ? "Stop camera" : "Start camera";
  $("scan").classList.toggle("is-loading", state.recognizing || state.live);
  $("embed").classList.toggle("is-loading", state.embedding);
  $("scan-spinner").hidden = !state.recognizing;
  $("embed-spinner").hidden = !state.embedding;
  $("scan-label").textContent = state.recognizing
    ? "Recognizing..."
    : "Recognize image";
  $("embed-label").textContent = state.embedding
    ? "Generating..."
    : "Generate embedding";
}

function releasePreviewUrl() {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
}

function setStageMode(text) {
  $("stage-mode").textContent = text;
}

function showImagePreview(file) {
  stopCamera(false);
  clearFaceOverlay();
  clearLiveFaceResults();
  $("live-status").textContent = "Live recognition is stopped.";
  releasePreviewUrl();
  state.recognitionFile = file;
  state.previewUrl = URL.createObjectURL(file);
  $("photo").hidden = false;
  $("video").hidden = true;
  $("empty").hidden = true;
  $("photo").onload = () => {
    if ($("photo").naturalWidth && $("photo").naturalHeight) {
      $("stage").style.aspectRatio =
        `${$("photo").naturalWidth} / ${$("photo").naturalHeight}`;
    }
  };
  $("photo").src = state.previewUrl;
  setStageMode(file.name.startsWith("camera-") ? "CAMERA CAPTURE" : "PHOTO READY");
  $("stage-hint").textContent = file.name;
  $("decision").textContent = "WAITING";
  $("decision").dataset.state = "idle";
  $("name").textContent = "Ready to recognize";
  $("similarity").textContent = "—";
  $("result-note").textContent = "Image ready. Run recognition to compare it with the gallery.";
  updateRecognitionControls();
}

function resetStage() {
  stopCamera(false);
  clearFaceOverlay();
  clearLiveFaceResults();
  if ($("unknown-enroll-dialog").open) {
    $("unknown-enroll-dialog").close();
  }
  releasePreviewUrl();
  state.recognitionFile = null;
  $("photo").removeAttribute("src");
  $("photo").hidden = true;
  $("video").hidden = true;
  $("empty").hidden = false;
  $("stage").classList.remove("is-scanning");
  $("stage").style.aspectRatio = "";
  $("stage-hint").textContent = "Start the camera or choose a photograph.";
  setStageMode("INPUT READY");
  $("decision").textContent = "WAITING";
  $("decision").dataset.state = "idle";
  $("name").textContent = "Waiting for an image";
  $("similarity").textContent = "—";
  $("result-note").textContent =
    "The server decides whether the closest gallery result meets its configured threshold.";
  updateRecognitionControls();
}

function stopCamera(reset = true) {
  state.live = false;
  state.liveAbortController?.abort();
  state.liveAbortController = null;
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  $("video").srcObject = null;
  $("video").hidden = true;
  $("capture").disabled = true;
  $("live-loading").hidden = true;
  if (reset) {
    state.recognitionFile = null;
    $("empty").hidden = false;
    $("photo").hidden = true;
    setStageMode("INPUT READY");
  }
  updateRecognitionControls();
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    notify("Camera access requires localhost or a secure HTTPS page.", "error");
    return false;
  }

  state.cameraStarting = true;
  updateRecognitionControls();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "user" },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    state.stream = stream;
    stream.getTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        if (state.stream === stream) {
          stopLiveRecognition();
        }
      }, { once: true });
    });
    state.recognitionFile = null;
    releasePreviewUrl();
    $("photo").removeAttribute("src");
    $("photo").hidden = true;
    $("empty").hidden = true;
    $("video").srcObject = stream;
    $("video").hidden = false;
    await $("video").play();
    if ($("video").videoWidth && $("video").videoHeight) {
      $("stage").style.aspectRatio =
        `${$("video").videoWidth} / ${$("video").videoHeight}`;
    }
    setStageMode("CAMERA LIVE");
    $("stage-hint").textContent = "Capture a frame when you are ready.";
    $("result-note").textContent = "Capture a frame before running recognition.";
    $("live-status").textContent =
      "Camera ready. Start live recognition or capture a still frame.";
    updateRecognitionControls();
    return true;
  } catch (error) {
    stopCamera(false);
    $("empty").hidden = false;
    notify(`Could not start the camera: ${error.message}`, "error");
    return false;
  } finally {
    state.cameraStarting = false;
    updateRecognitionControls();
  }
}

function clearFaceOverlay() {
  const canvas = $("face-overlay");
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
}

function clearLiveFaceResults() {
  $("live-results").replaceChildren();
  $("live-empty").hidden = false;
  $("live-empty").textContent = "Waiting for a live frame.";
}

function drawFaceBoxes(faces, width, height, mirror = false, scaleX = 1, scaleY = 1) {
  const canvas = $("face-overlay");
  const context = canvas.getContext("2d");
  canvas.width = width;
  canvas.height = height;
  context.clearRect(0, 0, width, height);

  faces.forEach((face) => {
    const box = face.bounding_box;
    if (
      !box ||
      !Number.isFinite(box.x) ||
      !Number.isFinite(box.y) ||
      !Number.isFinite(box.width) ||
      !Number.isFinite(box.height) ||
      box.width <= 0 ||
      box.height <= 0
    ) {
      return;
    }
    const boxWidth = box.width * scaleX;
    const boxHeight = box.height * scaleY;
    const rawX = box.x * scaleX;
    const x = mirror ? width - rawX - boxWidth : rawX;
    const y = box.y * scaleY;
    const matched = face.status === "recognized" || face.matched === true;
    const color = matched ? "#5dffa8" : "#ff3df2";
    const label = face.status === "ambiguous"
      ? "AMBIGUOUS"
      : matched
        ? face.name
        : "UNKNOWN";
    const similarity = Number.isFinite(face.similarity)
      ? ` · ${face.similarity.toFixed(3)}`
      : "";

    context.lineWidth = Math.max(2, width / 500);
    context.strokeStyle = color;
    context.shadowColor = color;
    context.shadowBlur = 12;
    context.strokeRect(x, y, boxWidth, boxHeight);
    context.shadowBlur = 0;
    context.font = `700 ${Math.max(13, width / 55)}px Manrope, sans-serif`;
    const text = `${label}${similarity}`;
    const textWidth = context.measureText(text).width;
    const textHeight = Math.max(21, width / 32);
    const labelY = Math.max(textHeight, y);
    context.fillStyle = "rgba(5, 8, 26, 0.88)";
    context.fillRect(x, labelY - textHeight, textWidth + 12, textHeight);
    context.fillStyle = color;
    context.fillText(text, x + 6, labelY - textHeight / 4);
  });
}

function updateTrackedEnrollmentTarget(faces, frameWidth, frameHeight) {
  if (!state.enrollmentTargetCenter) {
    return;
  }
  const unknownFaces = faces.filter((face) => face.status === "unknown");
  if (!unknownFaces.length) {
    state.enrollmentTargetBox = null;
    updateUnknownEnrollmentControls();
    return;
  }

  let closest = null;
  let closestDistance = Number.POSITIVE_INFINITY;
  for (const face of unknownFaces) {
    const box = face.bounding_box;
    const centerX = (box.x + box.width / 2) / frameWidth;
    const centerY = (box.y + box.height / 2) / frameHeight;
    const distance = Math.hypot(
      centerX - state.enrollmentTargetCenter.x,
      centerY - state.enrollmentTargetCenter.y,
    );
    if (distance < closestDistance) {
      closestDistance = distance;
      closest = { box, centerX, centerY };
    }
  }
  if (closest && closestDistance < 0.3) {
    state.enrollmentTargetBox = closest.box;
    state.enrollmentTargetCenter = {
      x: closest.centerX,
      y: closest.centerY,
    };
  } else {
    state.enrollmentTargetBox = null;
  }
  updateUnknownEnrollmentControls();
}

function updateUnknownEnrollmentControls() {
  const photoCount = state.unknownPhotos.length;
  $("unknown-photo-count").textContent =
    `${photoCount} / ${UNKNOWN_ENROLLMENT_MAX_PHOTOS} photos · need ${UNKNOWN_ENROLLMENT_MIN_PHOTOS}`;
  $("unknown-capture").disabled =
    state.unknownEnrolling ||
    !state.live ||
    !state.enrollmentTargetBox ||
    photoCount >= UNKNOWN_ENROLLMENT_MAX_PHOTOS;
  $("unknown-person").disabled = state.unknownEnrolling;
  $("unknown-consent").disabled = state.unknownEnrolling;
  $("unknown-clear-photos").disabled =
    state.unknownEnrolling || photoCount === 0;
  $("unknown-enroll-submit").disabled =
    state.unknownEnrolling ||
    $("unknown-person").value.trim().length === 0 ||
    !$("unknown-consent").checked ||
    photoCount < UNKNOWN_ENROLLMENT_MIN_PHOTOS ||
    photoCount > UNKNOWN_ENROLLMENT_MAX_PHOTOS;
  $("unknown-enroll-submit").textContent = state.unknownEnrolling
    ? "Enrolling..."
    : "Enroll this person";
  $("unknown-enroll-close").disabled = state.unknownEnrolling;
}

function releaseUnknownPhotoUrls() {
  state.unknownPhotoUrls.forEach((url) => URL.revokeObjectURL(url));
  state.unknownPhotoUrls = [];
}

function renderUnknownPhotos() {
  const list = $("unknown-photo-list");
  list.replaceChildren();
  state.unknownPhotos.forEach((file, index) => {
    const item = document.createElement("li");
    const image = document.createElement("img");
    image.src = state.unknownPhotoUrls[index];
    image.alt = `Captured face photograph ${index + 1}`;
    const label = document.createElement("span");
    label.textContent = file.name;
    item.append(image, label);
    list.append(item);
  });
  updateUnknownEnrollmentControls();
}

function clearUnknownPhotos() {
  state.unknownPhotos = [];
  releaseUnknownPhotoUrls();
  renderUnknownPhotos();
}

function openUnknownEnrollment(face) {
  if (
    !state.live ||
    face.status !== "unknown" ||
    face.matched ||
    !face.bounding_box
  ) {
    notify("Keep live recognition running and select an unknown face.", "warning");
    return;
  }
  const { x, y, width, height } = face.bounding_box;
  const frame = state.liveFrameSize;
  if (!frame?.width || !frame?.height) {
    notify("Wait for a live frame before selecting a face.", "warning");
    return;
  }

  clearUnknownPhotos();
  state.enrollmentTargetBox = face.bounding_box;
  state.enrollmentTargetCenter = {
    x: (x + width / 2) / frame.width,
    y: (y + height / 2) / frame.height,
  };
  $("unknown-person").value = "";
  $("unknown-consent").checked = false;
  if (!$("unknown-enroll-dialog").open) {
    $("unknown-enroll-dialog").showModal();
  }
  updateUnknownEnrollmentControls();
  $("unknown-person").focus();
}

// Send only the selected face, so other people in view do not block enrollment.
async function cropToFace(blob, box) {
  const image = await createImageBitmap(blob);
  const margin = Math.max(box.width, box.height) * 0.75;
  const left = Math.max(0, Math.floor(box.x - margin));
  const top = Math.max(0, Math.floor(box.y - margin));
  const width = Math.min(image.width, Math.ceil(box.x + box.width + margin)) - left;
  const height = Math.min(image.height, Math.ceil(box.y + box.height + margin)) - top;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(image, left, top, width, height, 0, 0, width, height);
  image.close();
  const cropped = await new Promise((resolve) => {
    canvas.toBlob(resolve, "image/jpeg", 0.95);
  });
  if (!cropped) {
    throw new Error("The browser could not crop the selected face.");
  }
  return cropped;
}

async function captureUnknownFace() {
  if (
    !state.live ||
    !state.enrollmentTargetBox ||
    state.unknownPhotos.length >= UNKNOWN_ENROLLMENT_MAX_PHOTOS
  ) {
    notify("Select an unknown face in the live results before capturing.", "warning");
    return;
  }
  if (performance.now() - state.lastUnknownCaptureAt < 900) {
    notify("Wait briefly between captures so the photographs can differ.", "warning");
    return;
  }

  try {
    const frame = await captureLiveFrame();
    if (!state.enrollmentTargetBox) {
      throw new Error("The selected face is no longer available.");
    }

    const photoIndex = state.unknownPhotos.length + 1;
    const file = new File(
      [await cropToFace(frame.blob, state.enrollmentTargetBox)],
      `camera-frame-${photoIndex}-${Date.now()}.jpg`,
      { type: "image/jpeg" },
    );
    state.unknownPhotos.push(file);
    state.unknownPhotoUrls.push(URL.createObjectURL(file));
    state.lastUnknownCaptureAt = performance.now();
    renderUnknownPhotos();
    notify(
      `Captured face photo ${photoIndex}. Capture ${UNKNOWN_ENROLLMENT_MIN_PHOTOS}–${UNKNOWN_ENROLLMENT_MAX_PHOTOS} distinct views.`,
      "success",
    );
  } catch (error) {
    notify(`Could not capture the selected face: ${error.message}`, "error");
  }
}

async function enrollUnknownPerson(event) {
  event.preventDefault();
  if (state.unknownEnrolling) {
    return;
  }
  const name = $("unknown-person").value.trim();
  if (!name || !$("unknown-consent").checked) {
    notify("Enter a name and confirm informed consent before enrollment.", "warning");
    return;
  }
  if (
    state.unknownPhotos.length < UNKNOWN_ENROLLMENT_MIN_PHOTOS ||
    state.unknownPhotos.length > UNKNOWN_ENROLLMENT_MAX_PHOTOS
  ) {
    notify(
      `Capture ${UNKNOWN_ENROLLMENT_MIN_PHOTOS}–${UNKNOWN_ENROLLMENT_MAX_PHOTOS} face photos first.`,
      "warning",
    );
    return;
  }

  state.unknownEnrolling = true;
  updateUnknownEnrollmentControls();
  const body = new FormData();
  body.append("name", name);
  state.unknownPhotos.forEach((file) => body.append("files", file, file.name));
  try {
    const result = await apiRequest("/enroll", { method: "POST", body });
    notify(
      `${result.person.name} enrolled using ${result.photographs_processed} photos.`,
      "success",
    );
    $("unknown-enroll-dialog").close();
    await refreshGallery(false);
    if (state.live) {
      $("live-status").textContent =
        `${result.person.name} enrolled. Recognition will use the refreshed gallery.`;
    }
  } catch (error) {
    notify(`Enrollment failed: ${error.message}`, "error");
  } finally {
    state.unknownEnrolling = false;
    updateUnknownEnrollmentControls();
  }
}

function renderLiveFaces(payload, frame) {
  const faces = Array.isArray(payload.faces) ? payload.faces : [];
  updateTrackedEnrollmentTarget(faces, frame.width, frame.height);
  drawFaceBoxes(
    faces,
    frame.sourceWidth,
    frame.sourceHeight,
    true,
    frame.scaleX,
    frame.scaleY,
  );

  const list = $("live-results");
  list.replaceChildren();
  $("live-empty").hidden = faces.length > 0;
  if (!faces.length) {
    $("live-empty").textContent = "NO FACE DETECTED";
    $("live-status").textContent = "NO FACE DETECTED";
    return;
  }

  $("live-status").textContent =
    `FACE DETECTED · ${faces.map((face) => (
      face.status === "recognized"
        ? `RECOGNIZED: ${face.name}`
        : face.status === "ambiguous"
          ? "AMBIGUOUS MATCH"
          : "UNKNOWN PERSON"
    )).join(" · ")}`;
  faces.forEach((face) => {
    const item = document.createElement("li");
    item.className = "face-result";
    item.dataset.state = face.status === "recognized"
      ? "matched"
      : face.status === "ambiguous"
        ? "ambiguous"
        : "unknown";

    const copy = document.createElement("div");
    copy.className = "face-result-copy";
    const name = document.createElement("strong");
    const score = document.createElement("small");
    name.textContent = face.status === "recognized"
      ? `RECOGNIZED: ${face.name}`
      : face.status === "ambiguous"
        ? "AMBIGUOUS MATCH"
        : "UNKNOWN PERSON";
    score.textContent = Number.isFinite(face.similarity)
      ? `Cosine similarity · ${face.similarity.toFixed(4)}`
      : "Cosine similarity · unavailable";
    copy.append(name, score);
    item.append(copy);

    if (face.status === "unknown" && !face.matched) {
      const enrollButton = document.createElement("button");
      enrollButton.type = "button";
      enrollButton.className = "button button-secondary";
      enrollButton.textContent = "Enroll This Person";
      enrollButton.addEventListener("click", () => openUnknownEnrollment(face));
      item.append(enrollButton);
    }
    list.append(item);
  });
}

async function captureLiveFrame() {
  const video = $("video");
  if (!state.stream || !video.videoWidth || !video.videoHeight) {
    throw new Error("Camera frames are not available yet.");
  }
  const scale = Math.min(
    1,
    LIVE_FRAME_MAX_DIMENSION / Math.max(video.videoWidth, video.videoHeight),
  );
  const width = Math.max(1, Math.round(video.videoWidth * scale));
  const height = Math.max(1, Math.round(video.videoHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("The browser could not prepare a camera frame.");
  }
  context.drawImage(video, 0, 0, width, height);
  const blob = await new Promise((resolve) => {
    canvas.toBlob(resolve, "image/jpeg", 0.92);
  });
  if (!blob) {
    throw new Error("The browser could not encode a camera frame.");
  }
  return {
    blob,
    width,
    height,
    sourceWidth: video.videoWidth,
    sourceHeight: video.videoHeight,
    scaleX: video.videoWidth / width,
    scaleY: video.videoHeight / height,
  };
}

function delay(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function liveRecognitionLoop(session) {
  const active = () => state.live && state.liveSession === session;
  while (active() && state.stream) {
    const iterationStarted = performance.now();
    $("live-loading").hidden = false;
    updateRecognitionControls();
    const controller = new AbortController();
    state.liveAbortController = controller;

    try {
      const frame = await captureLiveFrame();
      const file = new File(
        [frame.blob],
        `live-frame-${Date.now()}.jpg`,
        { type: "image/jpeg" },
      );
      const body = formForSingleImage(file);
      const result = await apiRequest("/recognize/faces", {
        method: "POST",
        body,
        signal: controller.signal,
      });
      if (!active()) {
        break;
      }
      state.liveErrorShown = false;
      state.liveFrameSize = { width: frame.width, height: frame.height };
      renderLiveFaces(result, frame);
    } catch (error) {
      if (!active()) {
        break;
      }
      state.enrollmentTargetBox = null;
      clearFaceOverlay();
      $("live-results").replaceChildren();
      $("live-empty").hidden = false;
      $("live-empty").textContent = error.code === "detection_error"
        ? "DETECTION ERROR"
        : "Live results unavailable.";
      $("live-status").textContent = error.code === "detection_error"
        ? `DETECTION ERROR: ${error.message}`
        : `Live recognition error: ${error.message}`;
      updateUnknownEnrollmentControls();
      if (!state.liveErrorShown) {
        notify(`Live recognition error: ${error.message}`, "error");
        state.liveErrorShown = true;
      }
    } finally {
      // A stopped loop must not touch the controller of a newer one.
      if (state.liveAbortController === controller) {
        state.liveAbortController = null;
        $("live-loading").hidden = true;
      }
      updateRecognitionControls();
    }

    const remainingDelay =
      LIVE_FRAME_INTERVAL_MS - (performance.now() - iterationStarted);
    if (active() && remainingDelay > 0) {
      await delay(remainingDelay);
    }
  }
}

async function startLiveRecognition() {
  if (state.live || state.liveStarting) {
    return;
  }
  state.liveStarting = true;
  updateRecognitionControls();
  try {
    if (!state.stream && !(await startCamera())) {
      return;
    }
    state.live = true;
    state.liveErrorShown = false;
    clearLiveFaceResults();
    $("live-status").textContent =
      "Live recognition is running. Frames are checked no more than once per second.";
    setStageMode("LIVE RECOGNITION");
    updateRecognitionControls();
    state.liveSession += 1;
    void liveRecognitionLoop(state.liveSession);
  } finally {
    state.liveStarting = false;
    updateRecognitionControls();
  }
}

function stopLiveRecognition() {
  state.live = false;
  state.liveAbortController?.abort();
  state.liveAbortController = null;
  stopCamera(false);
  clearFaceOverlay();
  clearLiveFaceResults();
  if ($("unknown-enroll-dialog").open) {
    $("unknown-enroll-dialog").close();
  }
  $("live-status").textContent = "Live recognition stopped; camera tracks released.";
  $("stage-hint").textContent = "Start the camera or choose a photograph.";
  setStageMode("LIVE STOPPED");
  updateRecognitionControls();
}

async function captureFrame() {
  const video = $("video");
  if (!state.stream || !video.videoWidth || !video.videoHeight) {
    notify("Wait for the camera preview before capturing.", "warning");
    return;
  }

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

  const blob = await new Promise((resolve) => {
    canvas.toBlob(resolve, "image/jpeg", 0.92);
  });
  if (!blob) {
    notify("The camera frame could not be captured.", "error");
    return;
  }

  const file = new File([blob], `camera-${Date.now()}.jpg`, {
    type: "image/jpeg",
  });
  showImagePreview(file);
  notify("Camera frame captured. You can now recognize or inspect its embedding.", "success");
}

function formForSingleImage(file) {
  const body = new FormData();
  body.append("file", file, file.name || "face-image");
  return body;
}

function recordActivity(name, matched, similarity) {
  if ($("activity-list").firstElementChild?.classList.contains("empty-message")) {
    $("activity-list").replaceChildren();
  }
  const item = document.createElement("li");
  const label = document.createElement("span");
  const time = document.createElement("time");
  label.textContent = matched ? name : "Unknown";
  time.textContent = similarity === null
    ? new Date().toLocaleTimeString()
    : `${Number(similarity).toFixed(3)} · ${new Date().toLocaleTimeString()}`;
  item.append(label, time);
  $("activity-list").prepend(item);
  while ($("activity-list").children.length > 8) {
    $("activity-list").lastElementChild.remove();
  }
}

async function recognizeImage() {
  if (!state.recognitionFile || state.recognizing) {
    return;
  }

  const requestedFile = state.recognitionFile;
  state.recognizing = true;
  clearFaceOverlay();
  $("stage").classList.add("is-scanning");
  setStageMode("COMPARING");
  $("result-note").textContent = "Comparing the embedding with registered gallery entries...";
  updateRecognitionControls();

  try {
    const result = await apiRequest("/recognize/faces", {
      method: "POST",
      body: formForSingleImage(requestedFile),
    });
    if (state.recognitionFile !== requestedFile) {
      return;
    }
    const faces = Array.isArray(result.faces) ? result.faces : [];
    const photo = $("photo");
    if (!faces.length) {
      $("decision").textContent = "NO FACE DETECTED";
      $("decision").dataset.state = "unknown";
      $("name").textContent = "No face detected";
      $("similarity").textContent = "—";
      $("result-note").textContent =
        "No face was detected; no embedding was generated.";
      setStageMode("NO FACE DETECTED");
      return;
    }
    if (photo.naturalWidth && photo.naturalHeight) {
      drawFaceBoxes(faces, photo.naturalWidth, photo.naturalHeight);
    }

    const recognizedFaces = faces.filter(
      (face) => face.status === "recognized" || face.matched === true,
    );
    const ambiguousFaces = faces.filter(
      (face) => face.status === "ambiguous",
    );
    const unknownFaces = faces.filter(
      (face) => face.status === "unknown" && face.matched !== true,
    );
    const details = faces.map((face, index) => {
      const label = face.status === "recognized"
        ? `RECOGNIZED: ${face.name}`
        : face.status === "ambiguous"
          ? "AMBIGUOUS MATCH"
          : "UNKNOWN PERSON";
      const score = Number.isFinite(face.similarity)
        ? ` (${face.similarity.toFixed(4)})`
        : "";
      return `Face ${index + 1}: ${label}${score}`;
    });

    if (faces.length === 1) {
      const face = faces[0];
      const matched = face.status === "recognized" || face.matched === true;
      $("decision").textContent = matched
        ? `RECOGNIZED: ${face.name}`
        : face.status === "ambiguous"
          ? "AMBIGUOUS MATCH"
          : "UNKNOWN PERSON";
      $("decision").dataset.state = matched ? "matched" : "unknown";
      $("name").textContent = matched ? face.name : "Unknown";
      $("similarity").textContent = Number.isFinite(face.similarity)
        ? face.similarity.toFixed(4)
        : "—";
    } else {
      $("decision").textContent = `${faces.length} FACES PROCESSED`;
      $("decision").dataset.state = recognizedFaces.length
        ? "matched"
        : "unknown";
      $("name").textContent =
        `${recognizedFaces.length} recognized · ` +
        `${ambiguousFaces.length} ambiguous · ${unknownFaces.length} unknown`;
      $("similarity").textContent = "Per-face scores shown on boxes";
    }
    $("result-note").textContent =
      `${details.join(" · ")}. Cosine similarity is a score, not a probability.`;
    faces.forEach((face) => {
      recordActivity(
        face.name,
        face.status === "recognized" || face.matched === true,
        Number.isFinite(face.similarity) ? face.similarity : null,
      );
    });
    notify(
      `${recognizedFaces.length}/${faces.length} faces recognized.`,
      recognizedFaces.length ? "success" : "warning",
    );
    setStageMode("RESULT READY");
  } catch (error) {
    if (state.recognitionFile !== requestedFile) {
      return;
    }
    if (error.code === "no_face_detected") {
      $("decision").textContent = "NO FACE DETECTED";
      $("decision").dataset.state = "unknown";
      $("name").textContent = "No face detected";
      $("similarity").textContent = "—";
      $("result-note").textContent = error.message;
      setStageMode("NO FACE DETECTED");
    } else if (error.code === "detection_error") {
      $("decision").textContent = "DETECTION ERROR";
      $("decision").dataset.state = "unknown";
      $("name").textContent = "Detection unavailable";
      $("similarity").textContent = "—";
      $("result-note").textContent = error.message;
      setStageMode("DETECTION ERROR");
    } else {
      $("result-note").textContent = error.message;
      setStageMode("REQUEST FAILED");
    }
    notify(`${$("decision").textContent}: ${error.message}`, "error");
  } finally {
    state.recognizing = false;
    $("stage").classList.remove("is-scanning");
    updateRecognitionControls();
  }
}

async function generateEmbedding() {
  if (!state.recognitionFile || state.embedding) {
    return;
  }

  const requestedFile = state.recognitionFile;
  state.embedding = true;
  updateRecognitionControls();
  $("embedding-summary").textContent = "Generating embedding...";
  try {
    const result = await apiRequest("/embed", {
      method: "POST",
      body: formForSingleImage(requestedFile),
    });
    if (state.recognitionFile !== requestedFile) {
      return;
    }
    if (!Array.isArray(result.embedding)) {
      throw new Error("The API did not return an embedding vector.");
    }
    const norm = Math.sqrt(
      result.embedding.reduce((sum, value) => sum + value * value, 0),
    );
    $("embedding-summary").textContent =
      `${result.embedding.length}-D vector · L2 norm ${norm.toFixed(4)}`;
    notify("Embedding generated successfully.", "success");
  } catch (error) {
    if (state.recognitionFile !== requestedFile) {
      return;
    }
    $("embedding-summary").textContent = "Embedding unavailable.";
    notify(`Embedding request failed: ${error.message}`, "error");
  } finally {
    state.embedding = false;
    updateRecognitionControls();
  }
}

function updateEnrollmentControls() {
  const nameReady = $("person").value.trim().length > 0;
  const photoCount = state.enrollmentFiles.length;
  $("person").disabled = state.enrolling;
  $("enroll-files").disabled = state.enrolling;
  $("enroll").disabled =
    state.enrolling ||
    !nameReady ||
    photoCount < 1 ||
    photoCount > MAX_ENROLLMENT_PHOTOS;
  $("enroll-spinner").hidden = !state.enrolling;
  $("enroll-label").textContent = state.enrolling
    ? "Registering..."
    : "Enroll person";
  $("enroll").classList.toggle("is-loading", state.enrolling);
}

function renderSelectedFiles() {
  const list = $("selected-files");
  list.replaceChildren();
  const tooMany = state.enrollmentFiles.length > MAX_ENROLLMENT_PHOTOS;
  const count = state.enrollmentFiles.length;
  $("file-count").textContent = `${count} / ${MAX_ENROLLMENT_PHOTOS} photos`;
  $("file-count").classList.toggle("is-invalid", tooMany);

  state.enrollmentFiles.slice(0, MAX_ENROLLMENT_PHOTOS).forEach((file) => {
    const item = document.createElement("li");
    const filename = document.createElement("span");
    const size = document.createElement("span");
    filename.textContent = file.name;
    size.textContent = `${Math.max(1, Math.round(file.size / 1024))} KB`;
    item.append(filename, size);
    list.append(item);
  });

  if (tooMany) {
    notify(`Choose no more than ${MAX_ENROLLMENT_PHOTOS} photographs.`, "warning");
  }
  updateEnrollmentControls();
}

async function enrollPerson(event) {
  event.preventDefault();
  if (state.enrolling) {
    return;
  }

  const name = $("person").value.trim();
  if (!name) {
    notify("Enter a person's name before enrolling.", "warning");
    $("person").focus();
    return;
  }
  if (state.enrollmentFiles.length < 1) {
    notify("Select at least one photograph.", "warning");
    return;
  }
  if (state.enrollmentFiles.length > MAX_ENROLLMENT_PHOTOS) {
    notify(`Select no more than ${MAX_ENROLLMENT_PHOTOS} photographs.`, "warning");
    return;
  }

  state.enrolling = true;
  updateEnrollmentControls();
  const body = new FormData();
  body.append("name", name);
  state.enrollmentFiles.forEach((file) => {
    body.append("files", file, file.name);
  });

  try {
    const result = await apiRequest("/enroll", {
      method: "POST",
      body,
    });
    notify(
      `${result.person.name} enrolled using ${result.photographs_processed} photo(s).`,
      "success",
    );
    $("person").value = "";
    $("enroll-files").value = "";
    state.enrollmentFiles = [];
    renderSelectedFiles();
    await refreshGallery(false);
  } catch (error) {
    notify(`Enrollment failed: ${error.message}`, "error");
  } finally {
    state.enrolling = false;
    updateEnrollmentControls();
  }
}

function formatRegistrationDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Registration date unavailable"
    : `Registered ${date.toLocaleDateString()}`;
}

function renderGallery(payload) {
  const people = Array.isArray(payload.people) ? payload.people : [];
  const list = $("gallery-list");
  list.replaceChildren();
  $("gallery-count").textContent = String(payload.count ?? people.length);
  $("gallery-empty").hidden = people.length > 0;
  $("gallery-message").textContent = "";
  $("gallery-message").dataset.state = "";

  people.forEach((person) => {
    const item = document.createElement("li");
    item.className = "gallery-person";

    const info = document.createElement("div");
    info.className = "person-info";
    const name = document.createElement("strong");
    const metadata = document.createElement("small");
    name.textContent = person.name;
    const photoCount = Number.isInteger(person.photo_count)
      ? `${person.photo_count} photo${person.photo_count === 1 ? "" : "s"}`
      : "Photo count unavailable";
    metadata.textContent =
      `ID ${person.person_id} · ${photoCount} · ${formatRegistrationDate(person.registered_at)}`;
    info.append(name, metadata);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "button button-danger";
    remove.textContent = "Delete";
    remove.setAttribute("aria-label", `Delete ${person.name}`);
    remove.addEventListener("click", () => deletePerson(person));
    item.append(info, remove);
    list.append(item);
  });
}

async function refreshGallery(showToast = true) {
  $("gallery-refresh").disabled = true;
  $("gallery-message").textContent = "Loading gallery...";
  $("gallery-message").dataset.state = "";
  try {
    const gallery = await apiRequest("/gallery");
    if (!Array.isArray(gallery.people)) {
      throw new Error("The API returned an unexpected gallery response.");
    }
    renderGallery(gallery);
  } catch (error) {
    $("gallery-message").textContent = `Gallery unavailable: ${error.message}`;
    $("gallery-message").dataset.state = "error";
    if (showToast) {
      notify(`Could not load gallery: ${error.message}`, "error");
    }
  } finally {
    $("gallery-refresh").disabled = false;
  }
}

async function deletePerson(person) {
  const confirmed = window.confirm(
    `Delete ${person.name} from the registered gallery?`,
  );
  if (!confirmed) {
    return;
  }

  try {
    const result = await apiRequest(`/gallery/${encodeURIComponent(person.person_id)}`, {
      method: "DELETE",
    });
    notify(result.message || `${person.name} was deleted.`, "success");
    await refreshGallery(false);
  } catch (error) {
    notify(`Could not delete ${person.name}: ${error.message}`, "error");
  }
}

function handleEnrollmentFileSelection(event) {
  state.enrollmentFiles = Array.from(event.target.files || []);
  renderSelectedFiles();
}

function scheduleHealthCheck() {
  updateDocsLink();
  window.clearTimeout(state.healthTimer);
  state.healthTimer = window.setTimeout(checkHealth, 350);
}

function bindEvents() {
  $("cam").addEventListener("click", () => {
    if (state.stream) {
      resetStage();
      return;
    }
    startCamera();
  });
  $("capture").addEventListener("click", captureFrame);
  $("live-start").addEventListener("click", startLiveRecognition);
  $("live-stop").addEventListener("click", stopLiveRecognition);
  $("upload").addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) {
      showImagePreview(file);
    }
  });
  $("scan").addEventListener("click", recognizeImage);
  $("embed").addEventListener("click", generateEmbedding);
  $("person").addEventListener("input", updateEnrollmentControls);
  $("enroll-files").addEventListener("change", handleEnrollmentFileSelection);
  $("enroll-form").addEventListener("submit", enrollPerson);
  $("unknown-enroll-form").addEventListener("submit", enrollUnknownPerson);
  $("unknown-enroll-close").addEventListener("click", () => {
    $("unknown-enroll-dialog").close();
  });
  $("unknown-enroll-dialog").addEventListener("close", () => {
    clearUnknownPhotos();
    state.enrollmentTargetBox = null;
    state.enrollmentTargetCenter = null;
    updateUnknownEnrollmentControls();
  });
  $("unknown-person").addEventListener("input", updateUnknownEnrollmentControls);
  $("unknown-consent").addEventListener("change", updateUnknownEnrollmentControls);
  $("unknown-capture").addEventListener("click", captureUnknownFace);
  $("unknown-clear-photos").addEventListener("click", clearUnknownPhotos);
  $("gallery-refresh").addEventListener("click", () => refreshGallery());
  $("health-refresh").addEventListener("click", checkHealth);
  $("api").addEventListener("change", scheduleHealthCheck);
  $("api").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      scheduleHealthCheck();
    }
  });
  window.addEventListener("beforeunload", () => {
    stopCamera(false);
    releasePreviewUrl();
  });
  window.addEventListener("pagehide", () => {
    stopCamera(false);
    releasePreviewUrl();
  });
}

function initialize() {
  $("api").value = DEFAULT_API_BASE;
  updateDocsLink();
  bindEvents();
  updateRecognitionControls();
  updateEnrollmentControls();
  updateUnknownEnrollmentControls();
  checkHealth();
  refreshGallery(false);
}

document.addEventListener("DOMContentLoaded", initialize);
