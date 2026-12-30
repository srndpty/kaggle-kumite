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
    const useTitle = ids[0].startsWith("c") || fields.prose || !fields.method;
    let score = 0;
    for (const word of words) {
      const code = word.replace(/^(?:#|c)?(\d{3})$/, "c$1");
      if (/^(?:f\d{2}|[kc]\d{3})$/.test(code)) {
        if (!ids.includes(code)) score = Infinity;
      } else if (useTitle && name === word) score += 1;
      else if (useTitle && name.includes(word)) score += 2;
      else if (terms.some(t => t.includes(word))) score += 3;
      else if (normalize(fields.text).includes(word)) score += 4;
      else score = Infinity;
    }
    best = Math.min(best, score);
  }
  return best;
}

function catalog(form, params) {
  const list = document.querySelector("#list");
  const query = (params.get("q") || "").slice(0, 120);
  form.elements.q.value = query;
  const filters = {};
  for (const select of form.querySelectorAll("select")) {
    select.value = params.get(select.name) || "";
    filters[select.name] = select.value;
  }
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
  const picked = new Set(params.getAll("pick").filter(k => boxes.some(b => b.value === k)));
  function refresh() {
    for (const box of boxes) box.checked = picked.has(box.value);
    const link = document.querySelector("#compare");
    const selected = new URLSearchParams();
    for (const key of picked) selected.append("pick", key);
    link.href = "compare.html?" + selected;
    link.textContent = picked.size ? "比較へ（" + picked.size + "組）" : "比較例を見る";
  }
  refresh();
  for (const box of boxes) box.addEventListener("change", () => {
    if (box.checked) picked.add(box.value);
    else picked.delete(box.value);
    refresh();
    // ローカル閲覧でも復元できるよう選択だけをフラグメントに保存。
    location.replace("#pick=" + [...picked].join(","));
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
  document.querySelector("#choose").open = !total;
  document.querySelector("#selection").textContent = total
    ? total + "組を表示中　·　各欄の差はその対照に限定"
    : "比較例を選ぶか、下の項目から選択してください。";
}

if (typeof document === "undefined") {
  module.exports = {rank};
} else {
  const params = new URLSearchParams(location.search);
  if (location.hash.startsWith("#pick=")) {
    params.delete("pick");
    for (const key of location.hash.slice(6).split(",")) params.append("pick",key);
  }
  const form = document.querySelector(".filters");
  if (form) catalog(form, params);
  window.addEventListener("pageshow", event => {
    if (event.persisted) {
      const current = new URLSearchParams(location.search);
      for (const control of document.querySelectorAll(".filters select,.filters input[name=q]")) {
        control.value = current.get(control.name) || "";
      }
      if (document.querySelector("#choose")) compare(current);
    }
  });
  if (document.querySelector("#choose")) compare(params);
}
