/* Live audio: record from the microphone in four-second chunks, score each chunk with
   the existing /api/analyse_audio endpoint, and keep recording while the verdict updates.

   Self-contained on purpose: this file only touches the elements it owns (#live-controls,
   #live-out), it adds no route and no server code, and deleting its two tags from
   index.html removes the feature without touching image or audio mode. */
(() => {
  const CHUNK_MS = 4000;   // one chunk, the same four seconds AASIST4 reads
  const SMOOTHING = 3;     // the displayed value is the mean of the last three chunks
  const MAX_ROWS = 8;      // how many chunks stay in the list
  const MIN_BYTES = 2000;  // below this a blob is a stall, not audio

  const el = (id) => document.getElementById(id);
  const mode = el("mode");
  const panel = el("live-controls");
  const recordButton = el("live-record");
  const stopButton = el("live-stop");
  const liveModeButton = el("mode-live");
  if (!panel || !mode || !liveModeButton) return;  // the live markup is not on this page

  const state = {
    running: false,
    starting: false,
    discardNext: false,
    stream: null,
    recorder: null,
    stopTimer: 0,
    cycle: 0,
    posted: 0,
    values: [],
    threshold: 0.691,
  };

  function mimeToExt(mime) {
    const type = String(mime || "").split(";")[0].trim().toLowerCase();
    if (type === "audio/webm") return "webm";
    if (type === "audio/ogg") return "ogg";
    if (type === "audio/mp4") return "m4a";
    if (type === "audio/aac") return "aac";
    if (type === "audio/mpeg") return "mp3";
    if (type === "audio/wav" || type === "audio/x-wav") return "wav";
    return "";
  }

  function pickMimeType() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
      "audio/mpeg",
    ];
    for (const type of candidates) {
      try {
        if (MediaRecorder.isTypeSupported(type)) return type;
      } catch (_) { /* keep trying */ }
    }
    return "";
  }

  function setStatus(text) {
    const node = el("live-status");
    if (node) node.textContent = text;
  }

  function showError(text) {
    const node = el("live-error");
    if (!node) return;
    node.textContent = text || "";
    node.hidden = !text;
  }

  function permissionMessage(error) {
    const name = error && error.name ? error.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") {
      return "Microphone permission was refused. Allow the microphone for this page in the browser's address bar, then press Start listening again.";
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return "No microphone was found. Plug one in or pick another input in the system sound settings, then try again.";
    }
    if (name === "NotReadableError" || name === "AbortError") {
      return "The microphone is in use by another app. Close it (a call, a recorder) and try again.";
    }
    return "The microphone could not be opened" + (name ? ` (${name})` : "") + ". Try again, or use Audio mode with a file.";
  }

  function setStarting(value) {
    state.starting = value;
    recordButton.disabled = value;
    recordButton.querySelector("span").textContent = value ? "Opening the microphone…" : "Start listening";
  }

  function clearResults() {
    state.values = [];
    state.posted = 0;
    state.cycle = 0;
    const badge = el("live-badge");
    badge.textContent = "";
    badge.className = "audio-result-badge";
    badge.hidden = true;  // nothing to show until a full chunk has been scored
    el("live-fake-value").textContent = "—";
    el("live-fake-bar").style.width = "0%";
    el("live-rows").textContent = "";
    el("live-threshold").textContent = "";
    el("live-meta").textContent = "Waiting for the first four-second chunk…";
  }

  function mean(values) {
    if (!values.length) return 0;
    return values.reduce((total, value) => total + value, 0) / values.length;
  }

  function record(index, result) {
    const value = Number(result.fake_probability);
    if (!Number.isFinite(value)) return;
    state.threshold = Number.isFinite(Number(result.threshold)) ? Number(result.threshold) : state.threshold;
    state.values.push(value);
    const recent = state.values.slice(-SMOOTHING);
    const smoothed = mean(recent);
    const isFake = smoothed >= state.threshold;

    const badge = el("live-badge");
    badge.hidden = false;
    badge.textContent = isFake ? "FAKE" : "REAL";
    badge.className = `audio-result-badge ${isFake ? "audio-result-fake" : "audio-result-real"}`;

    const pct = (x) => `${(x * 100).toFixed(1)}%`;
    el("live-fake-value").textContent = `${pct(smoothed)} (${smoothed.toFixed(3)})`;
    el("live-fake-bar").style.width = pct(smoothed);
    el("live-meta").textContent = `${recent.length} of the last ${SMOOTHING} chunks averaged; ${state.values.length} scored so far.`;
    el("live-threshold").textContent =
      `AASIST4's own threshold is a fake probability of ${state.threshold.toFixed(3)} (logit ${Number(result.logit_threshold).toFixed(2)}). ` +
      `Each chunk is judged on its own first; the badge above uses the average, so it moves slowly on purpose.`;

    const row = document.createElement("tr");
    const verdict = String(result.verdict || "");
    row.innerHTML =
      `<td>${index}</td>` +
      `<td>${value.toFixed(3)}</td>` +
      `<td class="${verdict === "FAKE" ? "live-fake" : "live-real"}">${verdict}</td>`;
    const rows = el("live-rows");
    rows.insertBefore(row, rows.firstChild);
    while (rows.children.length > MAX_ROWS) rows.removeChild(rows.lastChild);
  }

  async function post(blob, mimeType) {
    const ext = mimeToExt(mimeType) || mimeToExt(blob.type) || "webm";
    state.posted += 1;
    const index = state.posted;
    const body = new FormData();
    body.append("file", blob, `live-${index}.${ext}`);
    setStatus(state.running ? `Scoring chunk ${index}…` : "Scoring the last chunk…");
    try {
      const response = await fetch("/api/analyse_audio", { method: "POST", body });
      let result = {};
      try {
        result = await response.json();
      } catch (_) { /* keep the status message */ }
      if (!response.ok || result.error) {
        showError(result.error || `The server could not score this chunk (HTTP ${response.status}).`);
      } else {
        showError("");
        record(index, result);
      }
    } catch (_) {
      showError("Could not reach the server. Check that `python app.py` is still running; if it stopped, its console shows why.");
    }
    if (state.running) setStatus(`Listening… chunk ${state.cycle}`);
  }

  function startCycle() {
    if (!state.running || !state.stream) return;
    const mimeType = pickMimeType();
    let recorder;
    try {
      recorder = mimeType
        ? new MediaRecorder(state.stream, { mimeType, audioBitsPerSecond: 64000 })
        : new MediaRecorder(state.stream);
    } catch (error) {
      showError(`This browser could not start recording${error && error.name ? ` (${error.name})` : ""}. Audio mode with a file still works.`);
      stop("error");
      return;
    }
    state.recorder = recorder;
    const parts = [];
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size) parts.push(event.data);
    };
    recorder.onstop = () => {
      const type = recorder.mimeType || (parts[0] && parts[0].type) || "audio/webm";
      const blob = new Blob(parts, { type });
      const discard = state.discardNext;
      state.discardNext = false;
      if (state.running) startCycle();  // keep recording while this chunk is scored
      if (discard) return;
      if (blob.size >= MIN_BYTES) post(blob, type);
      else if (state.running) setStatus("Listening…");
    };
    try {
      recorder.start();
    } catch (error) {
      showError(`Recording could not start${error && error.name ? ` (${error.name})` : ""}.`);
      stop("error");
      return;
    }
    state.cycle += 1;
    setStatus(`Recording chunk ${state.cycle}…`);
    state.stopTimer = window.setTimeout(() => {
      try {
        recorder.stop();
      } catch (_) { /* already stopped */ }
    }, CHUNK_MS);
  }

  async function start() {
    if (state.running || state.starting) return;
    clearResults();
    showError("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      const local = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
      showError(local
        ? "This browser cannot record audio. Use a current Chrome, Edge, Firefox or Safari 14.1 or newer."
        : "Microphone access needs the page served from 127.0.0.1 or over https. Open http://127.0.0.1:5002 instead of the machine's network address.");
      return;
    }
    setStarting(true);
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (error) {
      setStarting(false);
      showError(permissionMessage(error));
      return;
    }
    setStarting(false);
    state.running = true;
    state.discardNext = false;
    el("live-idle").hidden = true;
    el("live-running").hidden = false;
    el("live-out").hidden = false;
    setStatus("Listening… the first verdict arrives after four seconds.");
    startCycle();
  }

  function stop(reason) {
    if (!state.running && !state.starting) return;
    state.running = false;
    state.discardNext = true;
    window.clearTimeout(state.stopTimer);
    state.stopTimer = 0;
    if (state.recorder && state.recorder.state !== "inactive") {
      try {
        state.recorder.stop();
      } catch (_) { /* already stopped */ }
    }
    state.recorder = null;
    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }
    el("live-idle").hidden = false;
    el("live-running").hidden = true;
    setStatus(reason === "hide" ? "Stopped, microphone released." : "Stopped.");
  }

  document.addEventListener("analysemode", (event) => {
    const live = Boolean(event.detail) && event.detail.mode === "live";
    panel.hidden = !live;
    if (!live) {
      el("live-out").hidden = true;
      stop("mode");
    }
  });

  // The Live button itself is wired in audio.js, which owns the mode switch; this file
  // only reacts to the resulting "analysemode" event.
  recordButton.addEventListener("click", start);
  stopButton.addEventListener("click", () => stop("user"));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop("hide");
  });
  window.addEventListener("pagehide", () => stop("hide"));
})();
