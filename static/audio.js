(() => {
  const audio$ = (id) => document.getElementById(id);
  const setText = (id, text) => { const el = audio$(id); if (el) el.textContent = text; };
  const form = audio$("form");
  const mode = audio$("mode");
  const imageModeButton = audio$("mode-image");
  const audioModeButton = audio$("mode-audio");
  const controls = audio$("audio-controls");
  const fileInput = audio$("audio-file");
  const player = audio$("audio-player");
  const submitImageButton = audio$("go");
  const uploadButton = audio$("audio-choose");
  const sendButton = audio$("audio-send");
  const recordButton = audio$("audio-record");
  const recordStopButton = audio$("audio-record-stop");
  const recordingBlock = audio$("audio-recording");
  const recordErrorNode = audio$("audio-record-error");
  const MAX_RECORD_BYTES = 19 * 1024 * 1024;  // the route's upload limit is 20 MiB

  let selectedFile = null;
  let objectUrl = null;
  let imageState = null;
  let audioDuration = 0;
  let audioBusy = false;
  let selectionId = 0;
  const AUDIO_INFO = {
    note: (r) => `Model: lab260/AASIST4. It calls a clip FAKE at a fake probability of ${Number(r.threshold).toFixed(3)}, its own threshold, not 0.5. Logit ${Number(r.logit).toFixed(3)}.`,
    input: "The first four seconds are scored, in one window. A longer clip is only partly examined here.",
    analysed: (r) => `Clip length ${r.duration_seconds} s; AASIST4 analysed ${r.analysed_seconds} s (one window, mono 16 kHz).`,
  };


  const imageOnly = [
    audio$("file").previousElementSibling,
    audio$("file"),
    audio$("file").nextElementSibling,
    audio$("preview"),
    audio$("band").previousElementSibling,
    audio$("band"),
    audio$("bandHelp"),
    audio$("compare").closest("label"),
    audio$("compare").closest("label").nextElementSibling,
    audio$("image-model-rule"),
    audio$("image-model-title"),
    audio$("image-model-copy"),
  ];

  function setMode() {
    const useAudio = mode.value === "audio";
    if (!useAudio) {
      stopRecordingIfActive();
      recordingBlock.hidden = true;
    }
    if (useAudio && imageState === null) {
      imageState = [audio$("empty").hidden, audio$("out").hidden, audio$("err").hidden];
      audio$("empty").hidden = true;
      audio$("out").hidden = true;
      audio$("err").hidden = true;
    } else if (!useAudio && imageState !== null) {
      [audio$("empty").hidden, audio$("out").hidden, audio$("err").hidden] = imageState;
      imageState = null;
    }
    imageOnly.forEach((element) => { element.hidden = useAudio; });
    controls.hidden = !useAudio;
    imageModeButton.classList.toggle("active", !useAudio);
    audioModeButton.classList.toggle("active", useAudio);
    imageModeButton.setAttribute("aria-pressed", String(!useAudio));
    audioModeButton.setAttribute("aria-pressed", String(useAudio));
    imageModeButton.disabled = mode.disabled;
    audioModeButton.disabled = mode.disabled;
    audio$("audio-out").hidden = true;
    audio$("audio-error").hidden = true;
    audio$("analysis-heading").textContent = useAudio ? "Examine audio" : "Examine an image";
    audio$("analysis-help").textContent = useAudio
      ? "Upload a voice clip (WAV or MP3, at least 3 seconds). AASIST4 scores the first four seconds and calls it FAKE at its own threshold."
      : "A detector fine-tuned on ChatGPT-generated faces. Scores are model scores, not verified probabilities.";
    submitImageButton.hidden = useAudio;
    submitImageButton.textContent = "Analyse image";
    updateControls();
  }

  function formatTime(seconds) {
    const safe = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
    return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, "0")}`;
  }

  function updateControls() {
    uploadButton.disabled = audioBusy;
    fileInput.disabled = audioBusy;
    audio$("audio-play").disabled = audioBusy || !selectedFile;
    audio$("audio-delete").disabled = audioBusy || !selectedFile;
    sendButton.disabled = audioBusy || !selectedFile || audioDuration < 3;
  }

  function setBusy(value) {
    audioBusy = value;
    mode.disabled = value;
    imageModeButton.disabled = value;
    audioModeButton.disabled = value;
    sendButton.classList.toggle("audio-sending", value);
    audio$("audio-send-icon").hidden = value;
    const sendLabel = audio$("audio-send-label");
    if (sendLabel) sendLabel.hidden = value;
    audio$("audio-send-spinner").hidden = !value;
    sendButton.setAttribute("aria-label", value ? "Analysing audio" : "Analyse audio");
    updateControls();
  }

  function clearPlayback() {
    player.pause();
    player.removeAttribute("src");
    player.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }

  function returnToIdle() {
    stopRecordingIfActive();
    recordingBlock.hidden = true;
    showRecordError("");
    selectionId++;
    selectedFile = null;
    audioDuration = 0;
    clearPlayback();
    fileInput.value = "";
    audio$("audio-idle").hidden = false;
    audio$("audio-preview").hidden = true;
    audio$("audio-validation").hidden = true;
    audio$("audio-out").hidden = true;
    updateControls();
  }

  function updateLength(duration) {
    audioDuration = Number.isFinite(duration) ? duration : 0;
    audio$("audio-duration").textContent = formatTime(audioDuration);
    const validation = audio$("audio-validation");
    if (audioDuration > 0 && audioDuration < 3) {
      validation.textContent = "Too short. Please use an audio clip of at least 3 seconds (5 to 8 is best).";
      validation.hidden = false;
    } else if (audioDuration <= 0) {
      validation.textContent = "Could not read the audio length. Try another clip.";
      validation.hidden = false;
    } else {
      validation.hidden = true;
    }
    updateControls();
  }

  async function measureDuration(file, thisSelection) {
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (AudioContextClass) {
        const context = new AudioContextClass();
        try {
          const decoded = await context.decodeAudioData(await file.arrayBuffer());
          if (thisSelection === selectionId) updateLength(decoded.duration);
          return;
        } finally {
          await context.close();
        }
      }
    } catch (_) { /* Fall back to audio element metadata. */ }
    if (thisSelection !== selectionId) return;
    if (Number.isFinite(player.duration) && player.duration > 0) updateLength(player.duration);
    else updateLength(0);
  }

  async function showPreview(file) {
    selectionId++;
    const thisSelection = selectionId;
    selectedFile = file;
    audio$("audio-idle").hidden = true;
    audio$("audio-preview").hidden = false;
    audio$("audio-out").hidden = true;
    audio$("audio-validation").hidden = true;
    clearPlayback();
    objectUrl = URL.createObjectURL(file);
    player.src = objectUrl;
    player.load();
    audio$("audio-file-name").textContent = file.name;
    audioDuration = 0;
    audio$("audio-duration").textContent = "Checking length…";
    audio$("audio-play-icon").innerHTML = '<path d="m8 5 12 7-12 7z"/>';
    audio$("audio-play").setAttribute("aria-label", "Play voice message");
    updateControls();
    await measureDuration(file, thisSelection);
  }

  async function chooseFile(file) {
    if (!file || audioBusy || recorder.active) return;
    audio$("audio-out").hidden = true;
    await showPreview(file);
  }

  // --- recording from the microphone ----------------------------------------
  // A finished recording becomes a File and takes exactly the path a chosen file
  // takes: showPreview() gives it the same player, the same remove button and the
  // same Analyse audio button, so nothing else here has to know where it came from.
  const recorder = { stream: null, media: null, timer: 0, startedAt: 0, active: false, finishing: false, chunks: [], mimeType: "" };

  function showRecordError(text) {
    recordErrorNode.textContent = text || "";
    recordErrorNode.hidden = !text;
  }

  function recordMimeType() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4", "audio/mpeg"];
    for (const type of candidates) {
      try {
        if (MediaRecorder.isTypeSupported(type)) return type;
      } catch (_) { /* keep trying */ }
    }
    return "";
  }

  function recordExt(mime) {
    const type = String(mime || "").split(";")[0].trim().toLowerCase();
    if (type === "audio/webm") return "webm";
    if (type === "audio/ogg") return "ogg";
    if (type === "audio/mp4") return "m4a";
    if (type === "audio/aac") return "aac";
    if (type === "audio/mpeg") return "mp3";
    if (type === "audio/wav" || type === "audio/x-wav") return "wav";
    return "webm";
  }

  function recordPermissionMessage(error) {
    const name = error && error.name ? error.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") {
      return "Microphone permission was refused. Allow the microphone for this page in the browser's address bar, then press Record again, or choose a file instead.";
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return "No microphone was found. Plug one in or pick another input in the system sound settings, then try again.";
    }
    if (name === "NotReadableError" || name === "AbortError") {
      return "The microphone is in use by another app. Close it (a call, a recorder) and try again, or choose a file instead.";
    }
    return "The microphone could not be opened" + (name ? ` (${name})` : "") + ". Choose a file instead if this keeps happening.";
  }

  function releaseMic() {
    if (recorder.stream) {
      recorder.stream.getTracks().forEach((track) => track.stop());
      recorder.stream = null;
    }
  }

  function updateRecordTime() {
    audio$("audio-record-time").textContent = formatTime((Date.now() - recorder.startedAt) / 1000);
  }

  async function startRecording() {
    if (recorder.active || audioBusy) return;
    showRecordError("");
    audio$("audio-out").hidden = true;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      const local = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
      showRecordError(local
        ? "This browser cannot record audio. Use a current Chrome, Edge, Firefox or Safari 14.1 or newer, or choose a file."
        : "Microphone access needs the page served from 127.0.0.1 or over https. Open http://127.0.0.1:5002 instead of the machine's network address.");
      return;
    }
    recordButton.disabled = true;
    try {
      recorder.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (error) {
      recordButton.disabled = false;
      showRecordError(recordPermissionMessage(error));
      return;
    }
    const mimeType = recordMimeType();
    try {
      recorder.media = mimeType
        ? new MediaRecorder(recorder.stream, { mimeType, audioBitsPerSecond: 64000 })
        : new MediaRecorder(recorder.stream);
    } catch (error) {
      recordButton.disabled = false;
      releaseMic();
      showRecordError(`This browser could not start recording${error && error.name ? ` (${error.name})` : ""}. Choose a file instead.`);
      return;
    }
    recorder.mimeType = recorder.media.mimeType || mimeType || "audio/webm";
    recorder.chunks = [];
    recorder.finishing = false;
    recorder.media.ondataavailable = (event) => {
      if (event.data && event.data.size) recorder.chunks.push(event.data);
    };
    recorder.media.onstop = finishRecording;
    try {
      recorder.media.start();
    } catch (error) {
      recordButton.disabled = false;
      releaseMic();
      showRecordError(`Recording could not start${error && error.name ? ` (${error.name})` : ""}. Choose a file instead.`);
      return;
    }
    recorder.active = true;
    recorder.startedAt = Date.now();
    recorder.timer = window.setInterval(updateRecordTime, 200);
    updateRecordTime();
    audio$("audio-idle").hidden = true;
    audio$("audio-preview").hidden = true;
    recordingBlock.hidden = false;
    recordButton.disabled = false;
  }

  function stopRecording() {
    if (!recorder.active) return;
    recorder.active = false;
    window.clearInterval(recorder.timer);
    recorder.timer = 0;
    const media = recorder.media;
    if (media && media.state !== "inactive") {
      try {
        media.stop();  // onstop -> finishRecording
        return;
      } catch (_) { /* fall through and finish here */ }
    }
    finishRecording();
  }

  function finishRecording() {
    if (recorder.finishing) return;
    recorder.finishing = true;
    recorder.media = null;
    releaseMic();
    recordingBlock.hidden = true;
    const blob = new Blob(recorder.chunks, { type: recorder.mimeType || "audio/webm" });
    recorder.chunks = [];
    if (!blob.size) {
      audio$("audio-idle").hidden = false;
      showRecordError("Nothing was recorded. Check the microphone and try again.");
      return;
    }
    if (blob.size > MAX_RECORD_BYTES) {
      audio$("audio-idle").hidden = false;
      showRecordError("That recording is larger than the 20 MiB upload limit. Record a shorter clip.");
      return;
    }
    const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, "-");
    const file = new File([blob], `recording-${stamp}.${recordExt(recorder.mimeType)}`, {
      type: recorder.mimeType || "audio/webm",
    });
    showPreview(file);
  }

  function stopRecordingIfActive() {
    if (recorder.active) stopRecording();
  }

  async function analyseAudio() {
    if (!selectedFile || audioDuration < 3 || audioBusy) return;
    player.pause();
    audio$("audio-error").hidden = true;
    audio$("audio-out").hidden = true;
    try {
      setBusy(true);
      const body = new FormData();
      body.append("file", selectedFile, selectedFile.name);
      const response = await fetch("/api/analyse_audio", { method: "POST", body });
      let result;
      try {
        result = await response.json();
      } catch (_) {
        result = { error: `The server returned an unexpected response (HTTP ${response.status}). Check the server console.` };
      }
      audio$("audio-out").hidden = false;
      if (!response.ok || result.error) {
        audio$("audio-result-content").hidden = true;
        audio$("audio-error").textContent = result.error || "Audio analysis failed. Please try again.";
        audio$("audio-error").hidden = false;
        return;
      }
      audio$("audio-result-content").hidden = false;
      const isFake = result.verdict === "FAKE";
      const badge = audio$("audio-badge");
      badge.textContent = result.verdict;
      badge.className = `audio-result-badge ${isFake ? "audio-result-fake" : "audio-result-real"}`;
      const pct = (x) => `${(x * 100).toFixed(1)}%`;
      audio$("audio-fake-value").textContent = `${pct(result.fake_probability)} (${result.fake_probability.toFixed(4)})`;
      audio$("audio-fake-bar").style.width = pct(result.fake_probability);
      audio$("audio-bonafide-value").textContent = `${pct(result.bonafide_score)} (${result.bonafide_score.toFixed(4)})`;
      audio$("audio-bonafide-bar").style.width = pct(result.bonafide_score);
      audio$("audio-meta").textContent = `Completed in ${result.seconds} seconds.`;
      setText("audio-duration-result", AUDIO_INFO.analysed(result));
      setText("audio-note-model", AUDIO_INFO.note(result));
      setText("audio-note-input", AUDIO_INFO.input);
    } catch (_) {
      audio$("audio-out").hidden = false;
      audio$("audio-result-content").hidden = true;
      audio$("audio-error").textContent = "Could not reach the server. Check that `python app.py` is still running; if it stopped, its console shows why (often low memory).";
      audio$("audio-error").hidden = false;
    } finally {
      setBusy(false);
    }
  }

  mode.addEventListener("change", setMode);
  imageModeButton.addEventListener("click", () => {
    mode.value = "image";
    mode.dispatchEvent(new Event("change"));
  });
  audioModeButton.addEventListener("click", () => {
    mode.value = "audio";
    mode.dispatchEvent(new Event("change"));
  });
  uploadButton.addEventListener("click", () => fileInput.click());
  recordButton.addEventListener("click", startRecording);
  recordStopButton.addEventListener("click", stopRecording);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopRecordingIfActive();
  });
  window.addEventListener("pagehide", stopRecordingIfActive);
  fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
  sendButton.addEventListener("click", analyseAudio);
  audio$("audio-delete").addEventListener("click", returnToIdle);
  audio$("audio-play").addEventListener("click", () => {
    if (player.paused) player.play().catch(() => {});
    else player.pause();
  });
  player.addEventListener("loadedmetadata", () => {
    if (Number.isFinite(player.duration) && player.duration > 0 && !audioBusy) updateLength(player.duration);
  });
  player.addEventListener("play", () => {
    audio$("audio-play-icon").innerHTML = '<path d="M7 5h4v14H7zM15 5h4v14h-4z"/>';
    audio$("audio-play").setAttribute("aria-label", "Pause voice message");
  });
  player.addEventListener("pause", () => {
    audio$("audio-play-icon").innerHTML = '<path d="m8 5 12 7-12 7z"/>';
    audio$("audio-play").setAttribute("aria-label", "Play voice message");
  });
  player.addEventListener("ended", () => {
    audio$("audio-play-icon").innerHTML = '<path d="m8 5 12 7-12 7z"/>';
    audio$("audio-play").setAttribute("aria-label", "Play voice message");
  });

  ["dragenter", "dragover"].forEach((name) => controls.addEventListener(name, (event) => {
    event.preventDefault();
    if (!audioBusy) controls.classList.add("audio-drag-active");
  }));
  ["dragleave", "drop"].forEach((name) => controls.addEventListener(name, (event) => {
    event.preventDefault();
    controls.classList.remove("audio-drag-active");
  }));
  controls.addEventListener("drop", (event) => {
    if (audioBusy) return;
    chooseFile(event.dataTransfer.files[0]);
  });

  form.addEventListener("submit", (event) => {
    if (mode.value !== "audio") return;
    event.preventDefault();
    event.stopImmediatePropagation();
    analyseAudio();
  }, true);

  setMode();
})();

