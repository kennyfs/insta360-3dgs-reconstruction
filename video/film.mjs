// film.mjs: everything of the film that is not the camera — the title, captions, end card, the real photo at the end,
// the dips to black — and when each shows. One module for editor.html (its preview), claude_v1.html (the real-time
// preview) and overlay.html (make_video.py captures it frame by frame), so the three always agree.
//
// The document (keys.json, and board.json made from it) carries:
//   title [ja, zh, en], end { lines: [[ja, zh, en], ...], url, photo? }   texts; photo = an image file, the film then
//                                                                         cross-fades from the last frame into it
//   film { ... }        timing overrides, see DEF (only what differs from DEF is stored)
//   shots[i].cut        a straight cut from the shot before: no dip to black, and its caption carries on
//   shots[i].cap, capStart, capLen   caption text, and when it shows (s from the start of its run of cut shots)
// Shot lengths come from the keys (keys.json) or the sampled frames (board.json).

export const FPS = 60; // the video's frame rate; board.json says its own (board.fps; older boards: 30)
export const DEF = {
  fade: 0.35,                                   // dip to black, each side of a shot change that is not a cut
  finalFade: 0.8,                               // fade to black at the very end
  title: { tag: "3D GAUSSIAN SPLATTING", start: 0.9, fadeIn: 1.2, end: null, endGap: 2.2, fadeOut: 1.0 },
  //        end: when the title is gone (s); null = endGap before the first shot ends
  cap: { start: 0.5, max: 6, fadeIn: 0.7, fadeOut: 0.6 },
  //      default window: from start after its run begins, for min(run, max) - 2 * start
  end: { start: 3.0, fadeIn: 1.4, hold: 3.0 },  // end card: s after the last shot begins; hold = film after the last move (no photo)
  photo: { linesOut: 0.1, linesFade: 0.7, start: 0.8, fadeIn: 1.8, hold: 5.0 },
  //        after the last move: the end lines fade out (the URL stays), the photo fades in; hold = film after the last move
};
const isObj = (x) => x && typeof x === "object" && !Array.isArray(x);
function merge(a, b) { const o = { ...a }; for (const [k, v] of Object.entries(b ?? {})) o[k] = isObj(v) && isObj(a[k]) ? merge(a[k], v) : v; return o; }
export const settings = (doc) => merge(DEF, doc.film);
export const lenOf = (s, fps = 30) => (s.frames ? (s.frames.length - 1) / fps : s.keys?.length ? s.keys[s.keys.length - 1].t : 0);
const has = (c) => Array.isArray(c) && c.some((x) => x);

// When each shot starts, the runs of cut shots (each with its caption window), and the whole length.
export function timeline(doc) {
  const f = settings(doc), starts = [], lens = [], groups = []; let total = 0;
  doc.shots.forEach((s, i) => {
    const len = lenOf(s, doc.fps ?? 30); starts.push(total); lens.push(len);
    if (s.cut && groups.length) groups[groups.length - 1].t1 = total + len; else groups.push({ t0: total, t1: total + len, first: i });
    total += len;
  });
  for (const g of groups) {
    const s = doc.shots[g.first]; g.cap = g.first === 0 || !has(s.cap) ? null : s.cap;
    g.c0 = g.t0 + (s.capStart ?? f.cap.start);
    g.c1 = s.capLen != null ? g.c0 + s.capLen : g.t0 + Math.min(g.t1 - g.t0, f.cap.max) - (s.capStart ?? f.cap.start);
  }
  const photo = !!doc.end?.photo, hold = doc.hold ?? (photo ? f.photo.hold : f.end.hold);
  const moveEnd = total; total += hold;
  return { f, starts, lens, groups, total, hold, moveEnd, photo };
}
export const shotAt = (tl, T) => { let i = tl.starts.length - 1; while (i > 0 && tl.starts[i] > T) i--; return i; };
const ramp = (x, a, b) => (b <= a ? (x >= b ? 1 : 0) : Math.min(1, Math.max(0, (x - a) / (b - a))));
const ease = (u) => u * u * (3 - 2 * u);

// What shows at film time T: the shot (i, t local), and the opacity of every layer.
export function at(doc, tl, T) {
  const { f, starts, lens } = tl, n = starts.length; if (!n) return null;
  const i = shotAt(tl, T), s = doc.shots[i], t = T - starts[i], len = lens[i], last = i === n - 1, nxt = doc.shots[i + 1];
  const fin = s.cut ? 1 : ramp(t, 0, f.fade);
  const fout = last ? 1 - ramp(T, tl.total - f.finalFade, tl.total) : nxt.cut ? 1 : 1 - ramp(t, len - f.fade, len);
  let gi = 0; while (gi + 1 < tl.groups.length && tl.groups[gi + 1].t0 <= T) gi++;
  const g = tl.groups[gi];
  const cap = g.cap ? ease(Math.min(ramp(T, g.c0, g.c0 + f.cap.fadeIn), 1 - ramp(T, g.c1 - f.cap.fadeOut, g.c1))) : 0;
  const tEnd = f.title.end ?? lens[0] - f.title.endGap;
  const title = has(doc.title) ? ease(Math.min(ramp(T, f.title.start, f.title.start + f.title.fadeIn), 1 - ramp(T, tEnd - f.title.fadeOut, tEnd))) : 0;
  const hasEnd = (doc.end?.lines ?? []).some(has) || !!doc.end?.url; // a film without text has no end card (nor its shade)
  const e0 = starts[n - 1] + f.end.start, end = hasEnd ? ease(ramp(T, e0, e0 + f.end.fadeIn)) : 0;
  const p = f.photo, m = tl.moveEnd;
  const lines = tl.photo ? 1 - ease(ramp(T, m + p.linesOut, m + p.linesOut + p.linesFade)) : 1;
  const photo = tl.photo ? ease(ramp(T, m + p.start, m + p.start + p.fadeIn)) : 0;
  return { i, t, black: 1 - Math.min(fin, fout), group: gi, cap, title, end, lines, photo };
}

// The layers (title and end card in the lower half, under the building), drawn inside a box of the film's 16:9 frame that has container-type: size (sizes are in cqw / cqh).
const CSS = `
.film-l{position:absolute;inset:0;pointer-events:none;overflow:hidden;color:#f6f2e9}
.film-l>div,.film-l>img{position:absolute;inset:0}
/* Japanese glyphs need lang="ja" and a JP face: this machine has the pan-CJK "Source Han Serif" (whose glyphs follow
   the lang) and Noto Serif CJK JP (the same design), but no Source Han Serif JP; without both, 講 and 、。 came out in
   their Chinese forms. */
.film-l .ja{font-family:"Source Han Serif JP","Noto Serif CJK JP","Source Han Serif","Yu Mincho",serif}
.film-l .zh{font-family:"Source Han Serif TC","Noto Serif CJK TC","Source Han Serif",serif}
.film-l .en{font-family:"Cormorant Garamond","EB Garamond","Noto Serif",Georgia,"Times New Roman",serif;letter-spacing:.06em}
.film-l .f-photo{width:100%;height:100%;object-fit:cover;opacity:0}
.film-l .f-grade{background:radial-gradient(ellipse at 50% 45%,transparent 55%,rgba(0,0,0,.28) 100%),linear-gradient(to top,rgba(0,0,0,.42),transparent 26%)}
.film-l .f-cap{left:5cqw;bottom:7.5cqh;top:auto;right:auto;opacity:0;padding-left:1.3cqw;border-left:.16cqw solid #d9b36a;text-shadow:0 .1cqw .9cqw rgba(0,0,0,.85)}
.film-l .f-cap .ja{font-size:2.5cqw;font-weight:500;letter-spacing:.14em;line-height:1.25}
.film-l .f-cap .zh{font-size:1.25cqw;letter-spacing:.12em;margin-top:.5cqw;opacity:.92}
.film-l .f-cap .en{font-size:1.2cqw;margin-top:.15cqw;opacity:.88;font-style:italic}
.film-l .f-title,.film-l .f-end{display:flex;flex-direction:column;justify-content:flex-end;align-items:center;text-align:center;opacity:0;text-shadow:0 .1cqw 1.4cqw rgba(0,0,0,.75)}
.film-l .f-title{padding-bottom:8cqh}
.film-l .f-title .tag{font:500 .95cqw/1 "Helvetica Neue",Arial,sans-serif;letter-spacing:.55em;margin-right:-.55em;opacity:.85}
.film-l .f-title .ja{font-size:5cqw;font-weight:600;letter-spacing:.2em;margin-right:-.2em;margin-top:1.6cqw;line-height:1.1}
.film-l .rule{width:5cqw;height:.14cqw;background:#d9b36a;margin:1.5cqw auto 1.2cqw}
.film-l .f-title .zh{font-size:1.5cqw;letter-spacing:.3em;margin-right:-.3em}
.film-l .f-title .en{font-size:1.45cqw;margin-top:.45cqw;font-style:italic}
.film-l .f-end{padding-bottom:7cqh}
.film-l .f-shade{background:linear-gradient(to top,rgba(8,14,24,.55),rgba(8,14,24,.2) 40%,transparent 60%);opacity:0}
.film-l .f-end .ja{font-size:3.5cqw;font-weight:600;letter-spacing:.16em;margin-right:-.16em}
.film-l .f-end .zh{font-size:1.45cqw;letter-spacing:.24em;margin-right:-.24em}
.film-l .f-end .en{font-size:1.4cqw;margin-top:.4cqw;font-style:italic}
.film-l .f-end .line+.line{margin-top:2cqw}
.film-l .f-end .url{font:500 2.1cqw/1 "Helvetica Neue",Arial,sans-serif;letter-spacing:.09em;margin-top:2.6cqw;padding:.85cqw 1.9cqw .8cqw;border:.12cqw solid rgba(246,242,233,.85);border-radius:5cqw;background:rgba(8,14,24,.28)}
.film-l .f-black{background:#000;opacity:0}`;
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const tri = (c) => `<div class="ja" lang="ja">${esc(c[0])}</div><div class="rule"></div><div class="zh" lang="zh-Hant-TW">${esc(c[1])}</div><div class="en" lang="en">${esc(c[2])}</div>`;

// mount(box): add the layers to box (appended, so they cover what is already there). Returns
// draw(doc, tl, st, { black = true, base = "" }): show state st (from at()); black: false keeps the dips to black off
// (for editing); base: a URL prefix for the photo file.
export function mount(box) {
  if (!document.getElementById("film-css")) { const st = document.createElement("style"); st.id = "film-css"; st.textContent = CSS; document.head.appendChild(st); }
  const L = document.createElement("div"); L.className = "film-l";
  L.innerHTML = `<img class="f-photo" alt=""><div class="f-grade"></div><div class="f-cap"></div><div class="f-title"></div><div class="f-shade"></div><div class="f-end"></div><div class="f-black"></div>`;
  box.appendChild(L);
  const q = (c) => L.querySelector(c), el = { photo: q(".f-photo"), cap: q(".f-cap"), title: q(".f-title"), shade: q(".f-shade"), end: q(".f-end"), black: q(".f-black") };
  let keyTitle = null, keyEnd = null, keyCap = null, src = null;
  const op = (e, v) => { const s = (+v).toFixed(3); if (e.style.opacity !== s) e.style.opacity = s; };
  function draw(doc, tl, st, { black = true, base = "" } = {}) {
    L.hidden = !st; if (!st) return;
    const f = tl.f, kt = JSON.stringify([doc.title, f.title.tag]);
    if (kt !== keyTitle) { keyTitle = kt; el.title.innerHTML = `<div class="tag">${esc(f.title.tag)}</div>` + tri(doc.title ?? ["", "", ""]); }
    const ke = JSON.stringify([doc.end?.lines, doc.end?.url]);
    if (ke !== keyEnd) { keyEnd = ke; el.end.innerHTML = `<div class="lines">${(doc.end?.lines ?? []).map((l) => `<div class="line">${tri(l)}</div>`).join("")}</div>` + (doc.end?.url ? `<div class="url">${esc(doc.end.url)}</div>` : ""); }
    const g = tl.groups[st.group], kc = JSON.stringify(g.cap);
    if (kc !== keyCap) { keyCap = kc; el.cap.innerHTML = g.cap ? `<div class="ja" lang="ja">${esc(g.cap[0])}</div><div class="zh" lang="zh-Hant-TW">${esc(g.cap[1])}</div><div class="en" lang="en">${esc(g.cap[2])}</div>` : ""; }
    const want = doc.end?.photo ? base + doc.end.photo : null;
    if (want !== src) { src = want; if (want) el.photo.src = want; else el.photo.removeAttribute("src"); }
    op(el.cap, st.cap); el.cap.style.transform = `translateY(${((1 - st.cap) * 0.8).toFixed(3)}cqh)`;
    op(el.title, st.title); op(el.end, st.end); op(el.shade, st.end); op(el.end.firstElementChild, st.lines);
    op(el.photo, want ? st.photo : 0); op(el.black, black ? st.black : 0);
  }
  return { draw, root: L };
}
