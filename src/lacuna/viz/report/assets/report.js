// lacuna HTML report: interactive niivue panels.
//
// Each ".nv-panel" carries its volume config as JSON in the
// "data-nv-config" attribute. We initialize niivue against the panel's
// <canvas>, and fall back to a static message (".nv-fallback") if
// anything goes wrong — most commonly because the page was opened via
// file:// and the browser blocked the local fetch() niivue needs to
// load the volume (regenerate with --bundle to avoid this).
//
// niivue 0.45's attachToCanvas() is async (it finishes the GL/font
// setup); calling loadVolumes() before it resolves leaves the canvas
// stuck on niivue's "loading" text forever. So each panel initializes
// in an async function that awaits attachToCanvas BEFORE loadVolumes,
// marks success with data-nv-loaded="1", and arms a watchdog timer
// that shows the fallback if neither success nor an error arrives
// (covers silently-hanging fetches, e.g. file:// in some browsers).
(function () {
  "use strict";

  var WATCHDOG_MS = 20000;

  function showFallback(panel) {
    var canvas = panel.querySelector("canvas");
    var fallback = panel.querySelector(".nv-fallback");
    if (canvas) canvas.hidden = true;
    if (fallback) fallback.hidden = false;
  }

  async function initPanel(panel) {
    var canvas = panel.querySelector("canvas");
    var configAttr = panel.getAttribute("data-nv-config");

    if (!canvas || !configAttr) {
      showFallback(panel);
      return;
    }

    var config;
    try {
      config = JSON.parse(configAttr);
    } catch (err) {
      showFallback(panel);
      return;
    }

    if (typeof niivue === "undefined" || !niivue.Niivue) {
      showFallback(panel);
      return;
    }

    var watchdog = setTimeout(function () {
      if (panel.dataset.nvLoaded !== "1") showFallback(panel);
    }, WATCHDOG_MS);

    try {
      var nv = new niivue.Niivue({ show3Dcrosshair: true, isResizeCanvas: true });
      // attachToCanvas is async in niivue 0.45 — it MUST resolve before
      // loadVolumes, or the volumes never draw.
      await nv.attachToCanvas(canvas);
      await nv.loadVolumes(config.volumes || []);
      panel.dataset.nvLoaded = "1"; // success marker (also used by tests)
      clearTimeout(watchdog);
    } catch (err) {
      clearTimeout(watchdog);
      showFallback(panel);
    }
  }

  function init() {
    var panels = document.querySelectorAll(".nv-panel");
    for (var i = 0; i < panels.length; i++) {
      initPanel(panels[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
