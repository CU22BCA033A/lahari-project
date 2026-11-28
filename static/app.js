/* Smart Lost & Found - small JavaScript helpers */

// ---------- Mobile menu ----------
document.querySelectorAll("[data-menu-toggle]").forEach(function (btn) {
  btn.addEventListener("click", function () { document.body.classList.toggle("nav-open"); });
});

// ---------- Charts (Chart.js) ----------
// Python builds the chart settings; here we only add the common style and draw them.
if (window.Chart) {
  Chart.defaults.font.family = "Inter, system-ui, sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.color = "#475569";

  document.querySelectorAll("canvas[data-chart]").forEach(function (canvas) {
    var config = JSON.parse(canvas.dataset.chart);
    var extra = config.options || {};
    var horizontal = extra.indexAxis === "y";
    var suffix = extra.suffix || "";
    var valueAxis = {
      beginAtZero: true, stacked: !!extra.stacked, max: extra.max,
      grid: { color: "#e8edf5" }, border: { display: false },
      ticks: { callback: function (v) { return v + suffix; } }
    };
    var categoryAxis = {
      stacked: !!extra.stacked, grid: { display: false },
      border: { color: "#cbd5e1" }, ticks: { autoSkip: !horizontal, maxRotation: 0 }
    };
    if (extra.xTitle) { categoryAxis.title = { display: true, text: extra.xTitle }; }
    config.options = {
      indexAxis: extra.indexAxis || "x",
      responsive: true, maintainAspectRatio: false,
      scales: horizontal ? { x: valueAxis, y: categoryAxis } : { x: categoryAxis, y: valueAxis },
      plugins: Object.assign({
        tooltip: {
          backgroundColor: "#ffffff", titleColor: "#0f172a", bodyColor: "#334155",
          borderColor: "#cbd5e1", borderWidth: 1, padding: 10, boxPadding: 4,
          callbacks: { label: function (c) {
            var name = c.dataset.label ? c.dataset.label + ": " : "";
            return " " + name + (horizontal ? c.parsed.x : c.parsed.y) + suffix;
          } }
        }
      }, extra.plugins || {})
    };
    if (config.options.plugins.legend && config.options.plugins.legend.display) {
      config.options.plugins.legend.labels = { usePointStyle: true, pointStyle: "rectRounded", padding: 16 };
    }
    new Chart(canvas, config);
  });
}

// ---------- AI category suggestion on the report form ----------
(function () {
  var form = document.querySelector("[data-predict-form]");
  if (!form) return;
  var nameInput = form.querySelector("[name=item_name]");
  var descInput = form.querySelector("[name=description]");
  var select = form.querySelector("[name=category]");
  var box = document.getElementById("ai-box");
  var userChoseCategory = select.dataset.chosen === "1";
  var timer = null;

  select.addEventListener("change", function () { userChoseCategory = true; });

  function predict() {
    var text = (nameInput.value + " " + descInput.value).trim();
    if (text.length < 3) { box.classList.remove("show"); return; }
    fetch("/api/predict-category", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_name: nameInput.value, description: descInput.value })
    }).then(function (r) { return r.json(); }).then(function (data) {
      if (!data.category) return;
      box.querySelector("b").textContent = data.category;
      box.querySelector("[data-conf]").textContent = data.confidence;
      box.classList.add("show");
      if (!userChoseCategory) { select.value = data.category; }
    }).catch(function () {});
  }
  [nameInput, descInput].forEach(function (el) {
    el.addEventListener("input", function () { clearTimeout(timer); timer = setTimeout(predict, 400); });
  });
  predict();
})();

// ---------- Weight sliders (admin "Tune weights") ----------
(function () {
  var sliders = document.querySelectorAll("[data-weight]");
  if (!sliders.length) return;
  function update() {
    var total = 0;
    sliders.forEach(function (s) { total += parseFloat(s.value); });
    sliders.forEach(function (s) {
      var card = s.closest(".slider-card");
      card.querySelector("[data-raw]").textContent = parseFloat(s.value).toFixed(2);
      card.querySelector("[data-norm]").textContent = total ? (s.value / total).toFixed(2) : "0.00";
    });
  }
  sliders.forEach(function (s) { s.addEventListener("input", update); });
  update();
})();
