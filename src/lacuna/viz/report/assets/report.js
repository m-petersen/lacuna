// lacuna HTML report: interactive niivue panels.
//
// Each ".nv-panel" carries its volume config as JSON in the
// "data-nv-config" attribute. We initialize niivue against the panel's
// <canvas>, and fall back to a static message (".nv-fallback") if
// anything goes wrong — most commonly because the page was opened via
// file:// and the browser blocked the local fetch() niivue needs to
// load the volume (regenerate with --bundle to avoid this).
(function () {
  "use strict";

  function showFallback(panel) {
    var canvas = panel.querySelector("canvas");
    var fallback = panel.querySelector(".nv-fallback");
    if (canvas) canvas.hidden = true;
    if (fallback) fallback.hidden = false;
  }

  function initPanel(panel) {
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

    try {
      var nv = new niivue.Niivue({ show3Dcrosshair: true });
      nv.attachToCanvas(canvas);
      var result = nv.loadVolumes(config.volumes || []);
      if (result && typeof result.catch === "function") {
        result.catch(function () {
          showFallback(panel);
        });
      }
    } catch (err) {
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
