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

  let selectedFile = null;
  let objectUrl = null;
  let imageState = null;
  let audioDuration = 0;
  let audioBusy = false;
  let selectionId = 0;
  let audioModel = "aasist4";

  const AUDIO_MODELS = {
    aasist4: {
      help: "AASIST4, trained on 26k hours of modern spoofed speech including commercial TTS. On our own clips it separated every real voice from every generated one.",
      note: (r) => `Model: lab260/AASIST4. It calls a clip FAKE at a fake probability of ${Number(r.threshold).toFixed(3)}, its own threshold, not 0.5. Logit ${Number(r.logit).toFixed(3)}.`,
      input: "The first four seconds are scored, in one window. A longer clip is only partly examined here.",
      analysed: (r) => `Clip length ${r.duration_seconds} s; AASIST4 analysed ${r.analysed_seconds} s (one window, mono 16 kHz).`,
    },
    fused: {
      help: "AASIST4, XLS-R and RandomForest score the clip separately, then the three are combined. AASIST4 carries most of the weight.",
      note: (r) => {
        const show = (v) => (v === null || v === undefined ? "unavailable" : Number(v).toFixed(4));
        const m = r.models || {};
        const a4 = m.aasist4 ? m.aasist4.fake_probability : null;
        const cut = m.aasist4 ? Number(m.aasist4.threshold).toFixed(3) : "0.691";
        const xlsr = m.xlsr ? m.xlsr.fake_probability : null;
        const rf = m.rf ? m.rf.fake_probability : null;
        return `Fused (AASIST4 ${r.weights.aasist4} : XLS-R ${r.weights.xlsr} : RandomForest ${r.weights.rf}). AASIST4 fake ${show(a4)} at its own cut of ${cut}, XLS-R fake ${show(xlsr)}, RandomForest fake ${show(rf)}.`;
      },
      input: "AASIST4 reads the first four seconds, XLS-R the central five, the RandomForest one-second windows across the whole clip. Each model's own cut is lined up at 0.5 before combining.",
      analysed: (r) => `Clip length ${r.duration_seconds} s; XLS-R analysed ${r.analysed_seconds} s (central segment, mono 16 kHz).`,
    },
    xlsr: {
      help: "wav2vec2 XLS-R 300M + AASIST. Scores the central 5 seconds of the clip.",
      note: "Model: wav2vec2 XLS-R 300M + AASIST.",
      input: "Only the central 5 seconds are scored. Short, noisy or music-heavy clips are less reliable.",
      analysed: (r) => `Clip length ${r.duration_seconds} s; analysed ${r.analysed_seconds} s (central segment, mono 16 kHz).`,
    },
    rf: {
      help: "RandomForest on MFCC and spectral features. Averages one-second windows of the whole clip after removing silence.",
      note: "Model: RandomForest on 26 MFCC/spectral features (librosa).",
      input: "Silence is trimmed, then every full one-second window is scored and averaged. Short or noisy clips are less reliable.",
      analysed: (r) => `Clip length ${r.duration_seconds} s; analysed ${r.windows} one-second window${r.windows === 1 ? "" : "s"} of speech (mono 22.05 kHz).`,
    },
  };
  const modelButtons = document.querySelectorAll("[data-audio-model]");

  function setAudioModel(key) {
    if (audioBusy || !AUDIO_MODELS[key]) return;
    audioModel = key;
    modelButtons.forEach((button) => {
      const active = button.dataset.audioModel === key;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    setText("audio-model-help", AUDIO_MODELS[key].help);
    const out = audio$("audio-out");
    if (out) out.hidden = true;  // a previous result belongs to the other model
  }
  modelButtons.forEach((button) => button.addEventListener("click", () => setAudioModel(button.dataset.audioModel)));
  setAudioModel(audioModel);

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
      ? "Upload a voice clip (WAV or MP3, at least 3 seconds). AASIST4 scores the first four seconds and is the default; Fused combines it with XLS-R and the RandomForest."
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
    modelButtons.forEach((button) => { button.disabled = value; });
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
    if (!file || audioBusy) return;
    audio$("audio-out").hidden = true;
    await showPreview(file);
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
      body.append("model", audioModel);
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
      const info = AUDIO_MODELS[result.model_key] || AUDIO_MODELS.xlsr;
      setText("audio-duration-result", info.analysed(result));
      setText("audio-note-model", typeof info.note === "function" ? info.note(result) : info.note);
      setText("audio-note-input", info.input);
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

