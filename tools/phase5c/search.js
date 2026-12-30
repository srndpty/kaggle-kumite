"use strict";
const normalize = s => s.normalize("NFKC").toLowerCase().trim();

// 語ごとの優先度を同じ文案・コンペの組の中で判定する。
function rank(item, query, filters = {}) {
  const words = normalize(query).split(/\s+/).filter(Boolean);
  const ids = normalize(item.ids).split(" ");
  const name = normalize(item.name);
  let best = Infinity;
  for (const fields of item.fields) {
    if (Object.entries(filters).some(([key, value]) => {
      if (!value) return false;
      if (key === "kind") return !item.ids.startsWith(value);
      return ![fields[key]].flat().includes(value);
    })) continue;
    const terms = [fields.theme, fields.task, fields.method, fields.metric, fields.status]
      .flat().filter(Boolean).map(normalize);
    let score = 0;
    for (const word of words) {
      const code = word.replace(/^(?:#|c)?(\d{3})$/, "c$1");
      if (/^(?:f\d{2}|[kc]\d{3})$/.test(code)) {
        if (!ids.includes(code)) score = Infinity;
      } else if (name === word) score += 1;
      else if (name.includes(word)) score += 2;
      else if (terms.some(t => t.includes(word))) score += 3;
      else if (normalize(fields.text).includes(word)) score += 4;
      else score = Infinity;
    }
    best = Math.min(best, score);
  }
  return best;
}

function selection(params, hash, allowed) {
  const values = /^#pick=(?:F\d{2}-C\d{3}(?:,F\d{2}-C\d{3})*)?$/.test(hash)
    ? hash.slice(6).split(",") : params.getAll("pick");
  return new Set(values.filter(value => allowed.has(value)));
}

function catalog(form, params) {
  // 本文への移動で選択用のフラグメントを上書きしない。
  for (const link of document.querySelectorAll('a[href="#content"]')) {
    link.onclick = event => {
      event.preventDefault();
      const main = document.querySelector("main");
      main.focus();
      main.scrollIntoView();
    };
  }
  form.hidden = false;
  const list = document.querySelector("#list");
  const toolbar = document.querySelector(".toolbar");
  toolbar.hidden = false;
  list.addEventListener("focusin", event => {
    if (event.target.getBoundingClientRect().top < toolbar.getBoundingClientRect().bottom + 6) {
      event.target.scrollIntoView({block:"center"});
    }
  });
  const facets = form.querySelector(".facets");
  facets.open = !matchMedia("(max-width: 700px)").matches;
  document.querySelector("#up").onclick = () => {
    form.elements.q.focus();
    form.scrollIntoView({block:"center"});
  };
  const query = (params.get("q") || "").slice(0, 120);
  form.elements.q.value = query;
  const filters = {};
  for (const select of form.querySelectorAll("select")) {
    select.value = params.get(select.name) || "";
    if (select.selectedIndex < 0) select.selectedIndex = 0;
    filters[select.name] = select.value;
  }
  function active() {
    const n = form.querySelectorAll("select option:checked:not([value=''])").length;
    document.querySelector("#active").textContent = n ? "（" + n + "条件）" : "";
  }
  active();
  form.addEventListener("change",active);
  const matches = [];
  const totals = {C: 0, K: 0};
  for (const node of list.querySelectorAll(".item")) {
    const {ids, name, fields} = node.dataset;
    const score = rank({ids, name, fields: JSON.parse(fields)}, query, filters);
    node.hidden = !Number.isFinite(score);
    if (!node.hidden) {
      matches.push({node, score});
      totals[ids[0]]++;
    }
  }
  matches.sort((a,b) => a.score - b.score || (query ? Number(a.node.id.startsWith("C")) - Number(b.node.id.startsWith("C")) : 0)).forEach(({node}) => list.append(node));
  const count = document.querySelector("#count");
  count.textContent = matches.length
    ? [list.querySelector('[id^="C"]') && "コンペ " + totals.C + "件",
       list.querySelector('[id^="K"]') && "カード " + totals.K + "枚"].filter(Boolean).join("　")
    : "0件　条件を解除するか、検索語を変えてください。";

  const boxes = [...list.querySelectorAll("[data-pick]")];
  const reset = form.querySelector("a");
  const defaultPage = reset.getAttribute("href");
  const labels = new Map();
  for (const box of boxes) {
    box.closest(".picks").hidden = false;
    box.autocomplete = "off";
    labels.set(box.value, box.parentElement.textContent.trim().replace(/ を比較$/, ""));
  }
  let picked = selection(params, location.hash, labels);
  const tray = document.querySelector("#tray");
  const entries = tray.querySelector("ul");
  function persist() {
    refresh();
    location.replace("#pick=" + [...picked].join(","));
  }
  tray.querySelector("button").onclick = () => {
    picked.clear();
    persist();
    document.querySelector("#compare").focus();
  };
  function refresh() {
    const shown = new Set();
    for (const box of boxes) {
      box.checked = picked.has(box.value);
      if (!box.closest(".item").hidden) shown.add(box.value);
    }
    tray.hidden = !picked.size;
    entries.replaceChildren();
    let hidden = 0;
    for (const key of picked) {
      const li = document.createElement("li");
      const button = document.createElement("button");
      const outside = !shown.has(key);
      if (outside) hidden++;
      li.textContent = labels.get(key) + (outside ? "（結果外）" : "");
      button.textContent = "解除";
      button.setAttribute("aria-label", labels.get(key) + " を解除");
      button.onclick = () => {
        picked.delete(key);
        persist();
        (tray.hidden ? document.querySelector("#compare") : tray.querySelector("summary")).focus();
      };
      li.append(button);
      entries.append(li);
    }
    document.querySelector("#notice").textContent = picked.size
      ? picked.size + "組選択中。検索結果外の " + hidden + "組も保持します。" : "";
    const link = document.querySelector("#compare");
    const selected = new URLSearchParams();
    for (const key of picked) selected.append("pick", key);
    reset.href = defaultPage + "?" + selected;
    link.href = "compare.html?" + selected;
    link.textContent = picked.size ? "比較へ（" + picked.size + "組）" : "比較例を見る";
  }
  function syncSelection() {
    const current = selection(new URLSearchParams(location.search), location.hash, labels);
    if ([...current].join() === [...picked].join()) return;
    const inTray = tray.contains(document.activeElement);
    picked = current;
    refresh();
    if (inTray) (tray.hidden ? document.querySelector("#compare") : tray.querySelector("summary")).focus();
  }
  window.addEventListener("hashchange", syncSelection);
  function restore() {
    picked = selection(new URLSearchParams(location.search), location.hash, labels);
    form.elements.q.value = query;
    for (const select of form.querySelectorAll("select")) select.value = filters[select.name];
    active();
    refresh();
  }
  window.addEventListener("pageshow", restore);
  refresh();
  for (const box of boxes) box.addEventListener("change", () => {
    if (box.checked) picked.add(box.value);
    else picked.delete(box.value);
    persist();
  });
  form.addEventListener("submit", () => {
    for (const input of form.querySelectorAll("input[name=pick]")) input.remove();
    for (const key of picked) {
      const input = document.createElement("input");
      input.type = "hidden";
      input.name = "pick";
      input.value = key;
      form.append(input);
    }
  });
}

function compare(params) {
  const values = new Set(params.getAll("pick"));
  let total = 0;
  for (const card of document.querySelectorAll("[data-group]")) {
    card.hidden = !values.has(card.dataset.group);
    if (!card.hidden) total++;
  }
  for (const input of document.querySelectorAll("[name=pick]")) input.checked = values.has(input.value);
  const choose = document.querySelector("#choose");
  choose.hidden = false;
  choose.open = !total;
  const picks = [...choose.querySelectorAll("input")];
  function count() {
    document.querySelector("#draft").textContent = "選択中 " + picks.filter(x => x.checked).length + "組";
  }
  choose.onchange = count;
  document.querySelector("#empty").onclick = () => {
    for (const input of picks) input.checked = false;
    count();
  };
  count();
  document.querySelector("#selection").textContent = total
    ? total + "組を表示中　·　各欄の差はその対照に限定"
    : "比較例を選ぶか、下の項目から選択してください。";
}

if (typeof document === "undefined") {
  module.exports = {rank,selection};
} else {
  const params = new URLSearchParams(location.search);
  // ファイル閲覧時、Firefox は隣接ページもフォームの同一生成元と扱わない。
  if (location.protocol.slice(0, -1) === "file") {
    document.addEventListener("submit", event => {
      event.preventDefault();
      const target = event.target.getAttribute("action");
      if (!["index.html","compare.html","search.html","cards.html","competitions.html"].includes(target)) return;
      location.assign(target + "?" + new URLSearchParams(new FormData(event.target)));
    });
  }
  const form = document.querySelector(".filters");
  if (form) catalog(form, params);
  if (document.querySelector("#choose")) {
    compare(params);
    window.addEventListener("pageshow", event => {
      if (event.persisted) compare(params);
    });
  }
}
