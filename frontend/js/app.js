$(function () {
  let stream = null, socket = null, running = false, busy = false, tracks = [], timeline = [], job = 0;

  function show(text, type = "danger") {
    $("#message").text(text).attr("class", "alert alert-" + type);
  }
  const clear = () => $("#message").attr("class", "alert d-none");

  function fail(xhr) {
    if (xhr.status === 0) return show("Server not running. Start it with: uvicorn app:app");
    const detail = xhr.responseJSON && xhr.responseJSON.detail;
    show(typeof detail === "string" ? detail : "Request failed (" + xhr.status + ").");
  }

  function post(url, data) {
    return $.ajax({ url, method: "POST", data, processData: false, contentType: false }).fail(fail);
  }
  function form(fields) {
    const data = new FormData();
    fields.forEach(([key, value, name]) => name ? data.append(key, value, name) : data.append(key, value));
    return data;
  }

  function draw(canvas, width, height, faces) {
    canvas.width = width;
    canvas.height = height;
    const c = canvas.getContext("2d"), size = Math.max(13, width / 45);
    c.lineWidth = Math.max(2, width / 320);
    c.font = "600 " + size + "px system-ui";
    faces.forEach(f => {
      const [x, y, w, h] = f.box;
      const colour = f.name === "Unknown" ? "#dc2626" : "#16a34a";
      const label = f.name + (f.distance === null ? "" : "  " + f.distance.toFixed(2));
      c.strokeStyle = c.fillStyle = colour;
      c.strokeRect(x, y, w, h);
      const top = Math.max(0, y - size - 8);
      c.fillRect(x, top, c.measureText(label).width + 10, size + 8);
      c.fillStyle = "#fff";
      c.fillText(label, x + 5, top + size + 1);
    });
  }

  // ---------- status and settings ----------
  function health() {
    $.getJSON("/api/health").done(h => {
      $("#status").text(h.ready ? "Ready" : "Model missing").attr("class", "badge text-bg-" + (h.ready ? "success" : "warning"));
      if (!h.ready) return show(h.error);
      $("#threshold").val(h.threshold);
      $("#thValue").text(h.threshold.toFixed(2));
    }).fail(xhr => { $("#status").text("Offline").attr("class", "badge text-bg-danger"); fail(xhr); });
  }
  $("#threshold").on("input", function () { $("#thValue").text((+this.value).toFixed(2)); })
    .on("change", function () { post("/api/settings", form([["threshold", this.value]])); });

  $("[data-tab]").on("click", function () {
    $("[data-tab]").removeClass("active");
    $(this).addClass("active");
    $("[data-panel]").addClass("d-none");
    $("[data-panel=" + $(this).data("tab") + "]").removeClass("d-none");
    stopCamera();
    $("#video")[0].pause();
    $("#info").text("");
    clear();
    if ($(this).data("tab") === "people") loadGallery();
  });

  // ---------- image ----------
  $("#imageFile").on("change", function () {
    const file = this.files[0];
    if (!file) return;
    clear();
    const image = $("#image")[0];
    image.onload = () => {
      draw($("#imageCanvas")[0], image.naturalWidth, image.naturalHeight, []);
      post("/api/recognize", form([["file", file]])).done(r => {
        draw($("#imageCanvas")[0], image.naturalWidth, image.naturalHeight, r.faces);
        $("#info").text(r.faces.length + " face(s), " + r.ms + " ms");
        if (!r.faces.length) show("No face found in this image.", "warning");
      });
    };
    image.onerror = () => show("The browser cannot open that image.");
    image.src = URL.createObjectURL(file);
  });

  // ---------- video ----------
  $("#videoFile").on("change", function () {
    const file = this.files[0];
    if (!file) return;
    const current = ++job;
    timeline = [];
    $("#video")[0].src = URL.createObjectURL(file);
    show("Processing the video, please wait…", "info");
    post("/api/video", form([["file", file], ["every", $("#every").val()]])).done(r => {
      if (current !== job) return;
      timeline = r.frames;
      $("#info").text("Processed at " + r.processing_fps + " FPS");
      if (timeline.some(f => f.faces.length)) show("Done. Press play.", "success");
      else show("No face found in this video.", "warning");
    });
  });
  (function videoLoop() {
    const video = $("#video")[0];
    if (timeline.length) {
      // last processed frame at or before the current time
      let low = 0, high = timeline.length - 1;
      while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        if (timeline[mid].t <= video.currentTime) low = mid; else high = mid - 1;
      }
      const a = timeline[low];
      draw($("#videoCanvas")[0], a.width, a.height, a.faces);
    } else {
      $("#videoCanvas")[0].width = $("#videoCanvas")[0].width;
    }
    requestAnimationFrame(videoLoop);
  })();

  // ---------- webcam ----------
  async function openCamera(video) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    } catch (e) {
      show(e.name === "NotAllowedError" ? "Camera blocked. Allow camera access in the address bar."
        : "Camera unavailable. Close other apps that use it. (" + e.name + ")");
      return false;
    }
    video.srcObject = stream;
    await video.play();
    return true;
  }
  function stopCamera() {
    running = busy = false;
    tracks = [];
    if (socket) socket.close();
    if (stream) stream.getTracks().forEach(t => t.stop());
    socket = stream = null;
    $("#enrolCam").addClass("d-none");
    $("#camCanvas")[0].width = $("#camCanvas")[0].width;
  }
  function grab(video) {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    return new Promise(done => canvas.toBlob(done, "image/jpeg", 0.85));
  }

  // Match new detections to old ones; keep a short name history to stop flicker.
  function update(faces) {
    tracks = faces.map(f => {
      const old = tracks.find(t => Math.hypot(t.target[0] - f.box[0], t.target[1] - f.box[1]) < f.box[2] / 2);
      const names = (old ? old.names : []).concat(f.name).slice(-5);
      const count = n => names.filter(x => x === n).length;
      const name = names.reduce((a, b) => count(b) >= count(a) ? b : a);
      return { box: old ? old.box : f.box, target: f.box, names, name, distance: f.distance };
    });
  }

  $("#start").on("click", async () => {
    stopCamera();
    clear();
    const video = $("#cam")[0];
    if (!await openCamera(video)) return;
    running = true;
    socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
    socket.onmessage = e => {
      busy = false;
      const r = JSON.parse(e.data);
      if (r.error) return show(r.error);
      update(r.faces);
      $("#info").text(r.faces.length + " face(s), " + r.ms + " ms per processed frame (" +
        Math.round(1000 / Math.max(r.ms, 1)) + " FPS max)");
      if (r.faces.length) clear(); else show("No face found.", "warning");
    };
    const mine = socket;
    socket.onclose = () => { if (running && socket === mine) show("Connection to the server was lost."); };
    let count = 0;
    (function loop() {
      if (!running || socket !== mine) return;
      // run the model only on every Nth frame, and never queue frames
      if (++count % +$("#every").val() === 0 && !busy && mine.readyState === 1 && video.videoWidth) {
        busy = true;
        grab(video).then(blob => { if (mine.readyState === 1) mine.send(blob); });
      }
      tracks.forEach(t => t.box = t.box.map((v, i) => v + (t.target[i] - v) * 0.35));
      draw($("#camCanvas")[0], video.videoWidth, video.videoHeight, tracks);
      requestAnimationFrame(loop);
    })();
  });
  $("#stop").on("click", () => { stopCamera(); clear(); });

  // ---------- enrolment and gallery ----------
  function loadGallery() {
    $.getJSON("/api/gallery").done(people => {
      $("#gallery").empty();
      if (!people.length) $("#gallery").append($('<li class="list-group-item text-muted">').text("Nobody enrolled yet."));
      people.forEach(p => {
        const remove = $('<button class="btn btn-sm btn-outline-danger">Remove</button>').on("click", () =>
          $.ajax({ url: "/api/gallery/" + encodeURIComponent(p.name), method: "DELETE" }).done(loadGallery).fail(fail));
        $('<li class="list-group-item flex justify-between items-center">')
          .append($("<span>").text(p.name + " (" + p.photos + " photos)"), remove).appendTo("#gallery");
      });
    }).fail(fail);
  }
  function enrol(files) {
    const name = $("#name").val().trim();
    if (!name) return show("Type a name first.");
    if (!files.length) return show("Choose at least one photo.");
    post("/api/enroll", form([["name", name], ...files.map((f, i) => ["files", f, f.name || "shot" + i + ".jpg"])]))
      .done(r => {
        show("Enrolled " + r.name + " with " + r.added + " photo(s). " + r.skipped.join("; "), "success");
        loadGallery();
      });
  }
  $("#enrol").on("click", () => enrol(Array.from($("#photos")[0].files)));
  $("#capture").on("click", async function () {
    if (!$("#name").val().trim()) return show("Type a name first.");
    const button = $(this).prop("disabled", true), video = $("#enrolCam")[0];
    stopCamera();
    $(video).removeClass("d-none");
    if (await openCamera(video)) {
      const shots = [];
      for (let i = 1; i <= 5; i++) {
        show("Shot " + i + " of 5: turn your head slightly each time.", "info");
        await new Promise(r => setTimeout(r, 1200));
        if (!video.videoWidth || !stream) break;
        shots.push(await grab(video));
      }
      stopCamera();
      if (shots.length === 5) enrol(shots);
    }
    button.prop("disabled", false);
  });

  health();
});
