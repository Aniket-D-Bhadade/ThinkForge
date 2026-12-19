// Injected into every page of the controlled browser by Playwright.
// Records meaningful actions: clicks, search/form inputs (never passwords),
// GET form submits, and highlighted text with heading/context.
(() => {
  if (window.__flowworkInstalled) return;
  window.__flowworkInstalled = true;

  const clip = (s, n) => (s || "").replace(/\s+/g, " ").trim().slice(0, n);
  const send = (payload) => {
    try { window.flowworkLog(Object.assign({ url: location.href }, payload)); } catch (e) {}
  };

  const isSensitiveInput = (el) => {
    if (!el) return true;
    const type = (el.type || "").toLowerCase();
    if (type === "password" || type === "hidden") return true;
    const ac = (el.getAttribute("autocomplete") || "").toLowerCase();
    if (/current-password|new-password|one-time-code/.test(ac)) return true;
    const hint = `${el.name || ""} ${el.id || ""} ${el.placeholder || ""} ${el.getAttribute("aria-label") || ""}`.toLowerCase();
    return /password|passwd|secret|token|cvv|card|otp|pin|ssn/.test(hint);
  };

  const isSensitiveForm = (form) => {
    if (!form) return true;
    if (form.querySelector('input[type="password"]')) return true;
    const method = (form.method || "get").toLowerCase();
    if (method === "get") return false;
    const role = (form.getAttribute("role") || "").toLowerCase();
    if (role === "search") return false;
    const hasSearch = !!form.querySelector('input[type="search"], input[name*="search" i], input[name*="query" i], input[name="q" i], input[placeholder*="search" i]');
    return !hasSearch;
  };

  // Find the closest heading above an element (tells us what a value means).
  const nearestHeading = (node) => {
    let el = node && node.nodeType === 1 ? node : node ? node.parentElement : null;
    while (el && el !== document.body) {
      let sib = el.previousElementSibling;
      while (sib) {
        if (/^H[1-6]$/.test(sib.tagName)) return clip(sib.innerText, 120);
        const h = sib.querySelector && sib.querySelector("h1,h2,h3,h4,h5,h6");
        if (h) return clip(h.innerText, 120);
        sib = sib.previousElementSibling;
      }
      el = el.parentElement;
    }
    const h1 = document.querySelector("h1");
    return h1 ? clip(h1.innerText, 120) : "";
  };

  // --- Highlighted text ---
  let lastSelection = "";
  const reportSelection = () => {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed) return;
    const text = clip(sel.toString(), 300);
    if (text.length < 2 || text === lastSelection) return;
    lastSelection = text;
    const anchor = sel.anchorNode && sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode && sel.anchorNode.parentElement;
    const block = anchor && anchor.closest ? anchor.closest("p,li,tr,dd,section,article,div") : null;
    send({
      kind: "select",
      text: text,
      heading: nearestHeading(anchor),
      context: clip(block ? block.innerText : "", 400),
    });
  };
  document.addEventListener("mouseup", () => setTimeout(reportSelection, 120), true);
  document.addEventListener("keyup", (e) => { if (e.shiftKey) setTimeout(reportSelection, 120); }, true);

  // --- Search / form inputs (never passwords) ---
  const lastInputValues = new WeakMap();
  const reportInput = (el, trigger) => {
    if (!el || !el.tagName) return;
    const tag = el.tagName.toLowerCase();
    if (!["input", "textarea", "select"].includes(tag)) return;
    if (isSensitiveInput(el)) return;
    const val = clip(el.value || "", 200);
    if (!val || lastInputValues.get(el) === val) return;
    lastInputValues.set(el, val);
    send({
      kind: "input",
      text: val,
      name: el.name || "",
      id: el.id || "",
      placeholder: clip(el.placeholder || el.getAttribute("aria-label") || "", 100),
      input_type: (el.type || tag).toLowerCase(),
      trigger: trigger,
    });
  };

  document.addEventListener("change", (e) => reportInput(e.target, "change"), true);
  document.addEventListener("blur", (e) => reportInput(e.target, "blur"), true);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) {
      reportInput(e.target, "enter");
    }
  }, true);

  // --- Clicks on links and buttons only ---
  document.addEventListener("click", (e) => {
    const el = e.target && e.target.closest ? e.target.closest("a,button,[role=button],input[type=submit],summary") : null;
    if (!el) return;
    const text = clip(el.innerText || el.value || el.getAttribute("aria-label") || "", 100);
    send({ kind: "click", text: text, href: el.href || "", tag: el.tagName.toLowerCase() });
  }, true);

  // --- Form submits: allow GET / search forms and record them; block sensitive non-GET forms ---
  document.addEventListener("submit", (e) => {
    const form = e.target;
    if (isSensitiveForm(form)) {
      e.preventDefault();
      e.stopPropagation();
      send({ kind: "blocked_submit" });
      return;
    }
    const fields = {};
    if (form && form.elements) {
      for (const el of form.elements) {
        if (!el.name || isSensitiveInput(el)) continue;
        const val = clip(el.value || "", 150);
        if (val) fields[el.name] = val;
      }
    }
    send({
      kind: "submit",
      action: (form && form.action) || location.href,
      method: ((form && form.method) || "get").toLowerCase(),
      text: JSON.stringify(fields),
    });
  }, true);

  // --- Small badge so the user knows recording is on ---
  window.addEventListener("DOMContentLoaded", () => {
    if (window.top !== window) return;
    const b = document.createElement("div");
    b.textContent = "● FlowWork is watching";
    b.style.cssText = "position:fixed;bottom:12px;right:12px;z-index:2147483647;background:#0E1A2B;color:#fff;font:12px sans-serif;padding:6px 10px;border-radius:6px;opacity:.85;pointer-events:none;border:1px solid #6366F1";
    (document.body || document.documentElement).appendChild(b);
  });
})();
