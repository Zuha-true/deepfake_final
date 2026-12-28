chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });

chrome.runtime.onInstalled.addListener(async () => {
  await chrome.contextMenus.removeAll();
  chrome.contextMenus.create({ id: "image", title: "Is this picture AI-made?", contexts: ["image"] });
  chrome.contextMenus.create({ id: "record", title: "Is this voice AI? Listen for 6 seconds", contexts: ["page", "frame", "audio", "video"] });
});

const setJob = (job) => chrome.storage.session.set({ job: { ...job, at: Date.now() } });

chrome.contextMenus.onClicked.addListener((info, tab) => {
  // open() must come first: Chrome only allows it directly after the click.
  chrome.sidePanel.open({ windowId: tab.windowId });
  if (info.menuItemId === "image") setJob({ type: "image", url: info.srcUrl });
  else record(tab.id);
});

async function record(tabId) {
  try {
    const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });
    if (!(await chrome.offscreen.hasDocument())) {
      await chrome.offscreen.createDocument({
        url: "offscreen.html",
        reasons: ["USER_MEDIA"],
        justification: "Record tab audio to check it for a synthetic voice.",
      });
    }
    await setJob({ type: "recording" });
    chrome.runtime.sendMessage({ to: "offscreen", streamId });
  } catch (error) {
    setJob({ type: "error", message: `Could not record this tab: ${error.message}` });
  }
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.to !== "background") return;
  setJob(msg.error ? { type: "error", message: msg.error } : { type: "audio", url: msg.url });
});
