// lacuna HTML report: interactive niivue panels.
//
// Each ".nv-panel" carries its volume config as JSON in the
// "data-nv-config" attribute. We initialize niivue against the panel's
// <canvas>, and fall back to a static message (".nv-fallback") if
// anything goes wrong — most commonly because the page was opened via
// file:// and the browser blocked the local fetch() niivue needs to
// load the volume (regenerate with --bundle to avoid this).
//
// Failures are self-explanatory: the fallback also shows the caught
// error text in a <code> line, and the message is stamped on
// panel.dataset.nvError for DOM-level debugging.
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

  // Custom colormaps registered on every viewer via nv.addColormap.
  // "lacuna_magma_r" is matplotlib's magma_r rebuilt from the vendored
  // bundle's own "magma" control points, reversed — bright yellow at
  // LOW values so small p-values (significant) read bright, matching
  // the static magma_r slice figures. niivue 0.45's loadFromUrl drops
  // a per-volume "colormapInvert" property, so a registered reversed
  // map is the reliable route. Alpha is 0 at index 0 (voxels at/below
  // cal_min stay transparent) and jumps immediately so significant
  // voxels are visible, then fades toward the non-significant end.
  var LACUNA_COLORMAPS = {
    lacuna_magma_r: {
      R: [252, 252, 247, 223, 183, 148, 0],
      G: [253, 253, 112, 74, 55, 44, 0],
      B: [191, 191, 92, 104, 121, 128, 4],
      A: [0, 107, 107, 75, 64, 53, 44],
      I: [0, 1, 76, 101, 127, 148, 255]
    }
  };

  function showFallback(panel, message) {
    var canvas = panel.querySelector("canvas");
    var fallback = panel.querySelector(".nv-fallback");
    if (canvas) canvas.hidden = true;
    if (message) panel.dataset.nvError = message;
    if (fallback) {
      fallback.hidden = false;
      if (message && !fallback.querySelector("code")) {
        fallback.appendChild(document.createElement("br"));
        var code = document.createElement("code");
        code.textContent = message;
        fallback.appendChild(code);
      }
    }
  }

  async function initPanel(panel) {
    var canvas = panel.querySelector("canvas");
    var configAttr = panel.getAttribute("data-nv-config");

    if (!canvas || !configAttr) {
      showFallback(panel, "panel is missing its canvas or data-nv-config");
      return;
    }

    var config;
    try {
      config = JSON.parse(configAttr);
    } catch (err) {
      showFallback(panel, err && err.message ? err.message : "invalid niivue config JSON");
      return;
    }

    if (typeof niivue === "undefined" || !niivue.Niivue) {
      showFallback(panel, "niivue library failed to load");
      return;
    }

    var watchdog = setTimeout(function () {
      if (panel.dataset.nvLoaded !== "1") {
        showFallback(panel, "timed out after " + WATCHDOG_MS / 1000 + "s waiting for volumes");
      }
    }, WATCHDOG_MS);

    try {
      var nv = new niivue.Niivue({ show3Dcrosshair: true, isResizeCanvas: true });
      for (var cmapName in LACUNA_COLORMAPS) {
        nv.addColormap(cmapName, LACUNA_COLORMAPS[cmapName]);
      }
      // attachToCanvas is async in niivue 0.45 — it MUST resolve before
      // loadVolumes, or the volumes never draw.
      await nv.attachToCanvas(canvas);
      await nv.loadVolumes(config.volumes || []);
      panel.dataset.nvLoaded = "1"; // success marker (also used by tests)
      clearTimeout(watchdog);
    } catch (err) {
      clearTimeout(watchdog);
      showFallback(panel, err && err.message ? err.message : "timed out");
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
