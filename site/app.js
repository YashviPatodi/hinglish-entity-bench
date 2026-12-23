// All numbers come from data.json, which hebench/site_data.py builds from the result files.
(async function () {
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pct = (x) => Math.round(x * 100) + "%";
  const TYPE = { brand: "Brand", price: "Price", qty: "Quantity", product: "Product" };

  let data;
  try {
    data = await (await fetch("data.json")).json();
  } catch (e) {
    $("#cards").innerHTML = '<p>Could not load the examples. See them on <a href="https://github.com/YashviPatodi/hinglish-entity-bench">GitHub</a>.</p>';
    return;
  }
  document.querySelectorAll("[data-fill]").forEach((el) => (el.textContent = data[el.dataset.fill]));

  // Chart
  $("#bars").innerHTML = data.models.map((m) => {
    const v = m.metrics.entity_recall, [lo, hi] = m.ci95.entity_recall;
    return `<div class="bar"><div class="name">${esc(m.label)}<small>${esc(m.note)}</small></div>
      <div class="track" role="img" aria-label="${esc(m.label)}: ${pct(v)}, plausible range ${pct(lo)} to ${pct(hi)}">
        <div class="fill" style="width:${v * 100}%"></div>
        <div class="ci" style="left:${lo * 100}%;width:${(hi - lo) * 100}%"></div></div>
      <div class="pct">${pct(v)}</div></div>`;
  }).join("");

  // Accent table
  const langs = Object.entries(data.by_language).sort((a, b) => b[1].n - a[1].n);
  $("#langTable").insertAdjacentHTML("beforeend",
    `<thead><tr><th>Native language</th><th>Commands</th><th>Speakers</th>${data.models.map((m) => `<th>${esc(m.label)}</th>`).join("")}</tr></thead><tbody>` +
    langs.map(([l, v]) => `<tr><td>${esc(l)}</td><td>${v.n}</td><td>${v.speakers}</td>${data.models.map((m) => {
      const x = v[m.key];
      return x == null || Number.isNaN(x) ? "<td>–</td>" : `<td class="v" style="background:rgba(31,122,77,${(0.08 + x * 0.42).toFixed(2)})">${pct(x)}</td>`;
    }).join("")}</tr>`).join("") + "</tbody>");

  // Explorer
  let model = data.models[0].key, shown = 20;
  const pick = $("#modelPick");
  pick.innerHTML = data.models.map((m) => `<button role="radio" aria-checked="${m.key === model}" data-k="${m.key}">${esc(m.label)}</button>`).join("");
  pick.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    model = b.dataset.k;
    pick.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", x === b));
    render();
  });
  const fLang = $("#fLang");
  langs.forEach(([l]) => fLang.insertAdjacentHTML("beforeend", `<option>${esc(l)}</option>`));
  ["#fLang", "#fType", "#fMiss", "#fText"].forEach((s) => $(s).addEventListener("input", () => { shown = 20; render(); }));
  $("#more").addEventListener("click", () => { shown += 20; render(); });

  const label = (e) => (e.type === "price" ? "₹" + Number(e.value).toLocaleString("en-IN") : e.type === "qty" ? e.name : e.name.replace(/\b\w/g, (c) => c.toUpperCase()));
  const chip = (e, k) => `<span class="chip ${e.hits[k] ? "hit" : "miss"}">${e.hits[k] ? "✓" : "✗"} <span class="t">${TYPE[e.type]}</span> ${esc(label(e))}</span>`;
  const out = (s) => (s && s.trim() ? esc(s) : "<em>(no output)</em>");

  function render() {
    const lang = fLang.value, type = $("#fType").value, onlyMiss = $("#fMiss").checked, q = $("#fText").value.trim().toLowerCase();
    const items = data.items.filter((it) => {
      const ents = type ? it.entities.filter((e) => e.type === type) : it.entities;
      if (lang && it.native_language !== lang) return false;
      if (type && !ents.length) return false;
      if (onlyMiss && !ents.some((e) => !e.hits[model])) return false;
      if (q && !(it.text + " " + it.en + " " + Object.values(it.outputs).join(" ")).toLowerCase().includes(q)) return false;
      return true;
    });
    const m = data.models.find((x) => x.key === model);
    $("#count").textContent = `${items.length} of ${data.items.length} commands`;
    $("#cards").innerHTML = items.slice(0, shown).map((it) => `
      <article class="card">
        <div class="meta"><span>Speaker's first language: <strong>${esc(it.native_language)}</strong></span></div>
        <div class="hi" lang="hi">${esc(it.text)}</div>
        <div class="en">“${esc(it.en)}”</div>
        <div class="chips">${it.entities.map((e) => chip(e, model)).join("")}</div>
        <div class="said" ${model === "small-hi" || model === "hindi-small" ? 'lang="hi"' : ""}><span class="lbl">${esc(m.label)} wrote</span>${out(it.outputs[model])}</div>
        <details><summary>Compare all four models</summary><div class="all">${data.models.map((x) =>
          `<div><span class="m">${esc(x.label)}</span><span>${it.entities.map((e) => (e.hits[x.key] ? "✓" : "✗")).join(" ")} ${out(it.outputs[x.key])}</span></div>`).join("")}</div></details>
      </article>`).join("") || "<p>No commands match these filters.</p>";
    $("#more").hidden = items.length <= shown;
  }
  render();
})();
