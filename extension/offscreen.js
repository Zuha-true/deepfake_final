let busy = false;

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.to === "offscreen" && !busy) record(msg.streamId);
});

async function record(streamId) {
  busy = true;
  let stream, context;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } },
    });
    // Capturing mutes the tab, so play the sound back while recording.
    context = new AudioContext();
    context.createMediaStreamSource(stream).connect(context.destination);
    const chunks = [];
    const recorder = new MediaRecorder(stream, { mimeType: "audio/webm" });
    recorder.ondataavailable = (e) => chunks.push(e.data);
    const stopped = new Promise((resolve) => (recorder.onstop = resolve));
    recorder.start();
    setTimeout(() => recorder.stop(), 6000);
    await stopped;
    const reader = new FileReader();
    reader.readAsDataURL(new Blob(chunks, { type: "audio/webm" }));
    await new Promise((resolve) => (reader.onload = resolve));
    chrome.runtime.sendMessage({ to: "background", url: reader.result });
  } catch (error) {
    chrome.runtime.sendMessage({ to: "background", error: `Recording failed: ${error.message}` });
  } finally {
    stream?.getTracks().forEach((track) => track.stop());
    context?.close();
    busy = false;
  }
}
