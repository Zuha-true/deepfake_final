chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "image", title: "Check this image for deepfake", contexts: ["image"] });
  chrome.contextMenus.create({ id: "audio", title: "Check this audio for deepfake", contexts: ["audio"] });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  // open() must come first: Chrome only allows it directly after the click.
  chrome.sidePanel.open({ windowId: tab.windowId });
  chrome.storage.session.set({ job: { url: info.srcUrl, type: info.menuItemId, at: Date.now() } });
});
