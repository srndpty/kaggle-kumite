"use strict";
const normalize = s => s.normalize("NFKC").toLowerCase().trim();
function matches({ids, key}, query) {
  const q = normalize(query);
  const code = q.replace(/^(?:#|c)?(\d{3})$/, "c$1");
  if (/^(?:f\d{2}|[kc]\d{3})$/.test(code)) {
    return ids.toLowerCase().split(" ").includes(code);
  }
  return normalize(key).includes(q);
}

if (typeof document === "undefined") {
  module.exports = {matches};
} else if (document.querySelector("#count")) {
  const count = document.querySelector("#count");
  const query = (new URLSearchParams(location.search).get("q") || "").trim().slice(0, 100);
  document.querySelector("input").value = query;
  let total = 0;
  for (const item of document.querySelectorAll(".item")) {
    item.hidden = !matches(item.dataset, query);
    if (!item.hidden) total++;
  }
  count.textContent = (query ? "「" + query + "」の検索結果 " : "全 ") + total + " 件" +
    (total ? "" : "　別の言葉をお試しください。");
}
