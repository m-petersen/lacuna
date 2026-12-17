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
//
// After a successful load, panels whose config carries an overlay (any
// volume with a cal_min — the anatomical underlay never has one) get a
// compact control row: view mode (multiplanar/axial/sagittal/coronal/
// 3D render via nv.setSliceType + niivue.SLICE_TYPE), overlay opacity
// (nv.setOpacity(overlayIndex, v) — verified in the vendored 0.45
// bundle: it sets volumes[i].opacity and redraws), and a live overlay
// threshold (volume.cal_min + nv.updateGLVolume()).
//
// Tractogram panels carry config.meshes (a .tck URL) instead of an
// overlay volume: the mesh loads via nv.loadMeshes AFTER the underlay
// volume, the panel starts in 3-D render view (fibers are a 3-D
// object), and the control row offers the view select only.
(function () {
  "use strict";

  var WATCHDOG_MS = 20000;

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

  function makeLabeled(text, control) {
    var label = document.createElement("label");
    var span = document.createElement("span");
    span.textContent = text;
    label.appendChild(span);
    label.appendChild(control);
    return label;
  }

  function addControls(panel, nv, config) {
    var volumes = config.volumes || [];
    var hasMeshes = !!(config.meshes && config.meshes.length);
    var overlayIndex = -1;
    for (var i = volumes.length - 1; i >= 0; i--) {
      // overlays always carry cal_min; the anatomical underlay never does
      if (volumes[i].cal_min !== undefined) {
        overlayIndex = i;
        break;
      }
    }
    if (overlayIndex < 0 && !hasMeshes) return; // base-only panel: nothing to control

    var row = document.createElement("div");
    row.className = "nv-controls";

    // view mode: multiplanar (default) / single planes / 3D render;
    // mesh (tractogram) panels start in 3D render, where fibers live
    var view = document.createElement("select");
    view.className = "nv-view";
    var modes = ["MULTIPLANAR", "AXIAL", "SAGITTAL", "CORONAL", "RENDER"];
    var labels = ["Multiplanar", "Axial", "Sagittal", "Coronal", "3D render"];
    for (var m = 0; m < modes.length; m++) {
      var opt = document.createElement("option");
      opt.value = modes[m];
      opt.textContent = labels[m];
      view.appendChild(opt);
    }
    if (hasMeshes) view.value = "RENDER";
    view.addEventListener("input", function () {
      nv.setSliceType(niivue.SLICE_TYPE[view.value]);
    });
    row.appendChild(makeLabeled("view", view));

    if (overlayIndex >= 0) {
      var overlay = volumes[overlayIndex];

      // overlay opacity 0..1, default from the config
      var opacity = document.createElement("input");
      opacity.type = "range";
      opacity.className = "nv-opacity";
      opacity.min = "0";
      opacity.max = "1";
      opacity.step = "0.05";
      opacity.value = String(overlay.opacity !== undefined ? overlay.opacity : 1);
      opacity.addEventListener("input", function () {
        nv.setOpacity(overlayIndex, parseFloat(opacity.value));
      });
      row.appendChild(makeLabeled("opacity", opacity));

      // overlay threshold: live cal_min sweep across the config's range
      var calMin = overlay.cal_min;
      var calMax = overlay.cal_max !== undefined ? overlay.cal_max : calMin + 1;
      if (calMax > calMin) {
        var threshold = document.createElement("input");
        threshold.type = "range";
        threshold.className = "nv-threshold";
        threshold.min = String(calMin);
        threshold.max = String(calMax);
        threshold.step = String((calMax - calMin) / 100);
        threshold.value = String(calMin);
        threshold.addEventListener("input", function () {
          nv.volumes[overlayIndex].cal_min = parseFloat(threshold.value);
          nv.updateGLVolume();
        });
        row.appendChild(makeLabeled("threshold", threshold));
      }
    }

    panel.appendChild(row);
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
      // attachToCanvas is async in niivue 0.45 — it MUST resolve before
      // loadVolumes, or the volumes never draw.
      await nv.attachToCanvas(canvas);
      await nv.loadVolumes(config.volumes || []);
      if (config.meshes && config.meshes.length) {
        // tractogram panels: the .tck loads as a niivue mesh (0.45 ships
        // a TCK reader); fibers are a 3-D object, so start in render view
        await nv.loadMeshes(config.meshes);
        nv.setSliceType(niivue.SLICE_TYPE.RENDER);
      }
      addControls(panel, nv, config);
      panel.dataset.nvLoaded = "1"; // success marker (also used by tests)
      clearTimeout(watchdog);
    } catch (err) {
      clearTimeout(watchdog);
      showFallback(panel, err && err.message ? err.message : "timed out");
    }
  }

  // Slice-choosable lesion facets: each ".facet-stack" holds one <img>
  // per prerendered axial slice (only the default visible) and a hidden
  // slider row. With JS the slider is unhidden and swaps the visible
  // image; without JS the default slice stays as a static figure.
  function initFacetStack(stack) {
    var imgs = stack.querySelectorAll("img");
    var controls = stack.querySelector(".facet-controls");
    var slider = stack.querySelector(".facet-slider");
    var zlabel = stack.querySelector(".facet-zlabel");
    if (!controls || !slider || imgs.length < 2) return;
    controls.hidden = false;
    slider.addEventListener("input", function () {
      var index = parseInt(slider.value, 10);
      for (var i = 0; i < imgs.length; i++) {
        imgs[i].hidden = i !== index;
      }
      if (zlabel && imgs[index]) {
        zlabel.textContent = "z = " + imgs[index].getAttribute("data-zmm") + " mm";
      }
    });
  }

  // Lesion slice views: one ".slice-toggle" holds the lesion-centred
  // mosaic and the fixed-level one (only the first visible) plus a hidden
  // button row. With JS the buttons are unhidden and swap the visible
  // image; without JS the lesion-centred view stays as a static figure.
  function initSliceToggle(toggle) {
    var controls = toggle.querySelector(".slice-toggle-controls");
    var buttons = toggle.querySelectorAll(".slice-toggle-btn");
    var imgs = toggle.querySelectorAll("img[data-view]");
    if (!controls || buttons.length < 2) return;
    controls.hidden = false;
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].addEventListener("click", function (event) {
        var view = event.currentTarget.getAttribute("data-view");
        for (var j = 0; j < imgs.length; j++) {
          imgs[j].hidden = imgs[j].getAttribute("data-view") !== view;
        }
        for (var k = 0; k < buttons.length; k++) {
          buttons[k].classList.toggle(
            "is-active",
            buttons[k].getAttribute("data-view") === view
          );
        }
      });
    }
  }

  function init() {
    var panels = document.querySelectorAll(".nv-panel");
    for (var i = 0; i < panels.length; i++) {
      initPanel(panels[i]);
    }
    var stacks = document.querySelectorAll(".facet-stack");
    for (var j = 0; j < stacks.length; j++) {
      initFacetStack(stacks[j]);
    }
    var toggles = document.querySelectorAll(".slice-toggle");
    for (var k = 0; k < toggles.length; k++) {
      initSliceToggle(toggles[k]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
