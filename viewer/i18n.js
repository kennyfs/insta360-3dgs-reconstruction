// UI strings: Traditional Chinese (Taiwan), Japanese, English (US). Language: ?lang= > saved choice > browser > English.
const REPO = "https://github.com/kennyfs/insta360-3dgs-reconstruction";
const K = (s) => `<kbd>${s}</kbd>`;
const WASD = K("W") + K("A") + K("S") + K("D");

// Site strings (title, about, scene names per language) come from site.json next to scenes.json
// (sites/<site>/viewer/site.json in the repo); applySite merges them in.
export function applySite(site) {
  for (const [l, S] of Object.entries(STR)) {
    if (site?.title?.[l]) S.title = site.title[l];
    S.about = (site?.about?.[l] ? site.about[l] + "<br>" : "") + S.credit;
    Object.assign(S.scenes, site?.scenes?.[l] ?? {});
  }
}

export const LANGS = { "zh-TW": "繁體中文", ja: "日本語", en: "English" };

export const STR = {
  "zh-TW": {
    title: "3D Gaussian Splatting",
    prev: "◀ 路線", next: "路線 ▶", reset: "起點",
    prevTip: "上一個拍攝點 ([)", nextTip: "下一個拍攝點 (])", resetTip: "回到起點 (0)", toggleTip: "顯示／隱藏面板 (H)",
    speed: "速度", lang: "語言",
    quality: "畫質", qualities: { perf: "省電", default: "標準", high: "高畫質" },
    move: "移動方式", moves: { fly: "飛行", collide: "飛行（不穿牆）", walk: "行走" },
    helpDesktop: `點一下畫面鎖定滑鼠、移動滑鼠轉向，${K("Esc")} 解除<br>${WASD} 前左後右　${K("Space")} 上　${K("Shift")} 下　${K("Ctrl")} 或連按兩下 ${K("W")} 加速<br>滾輪 放大縮小（按中鍵還原）　${K("F")} 全螢幕　${K("[")}${K("]")} 沿拍攝路線跳點　${K("0")} 起點　${K("H")} 隱藏面板`,
    helpTouch: "左半邊拖曳：前後左右移動　右半邊拖曳：轉向　⤒ ⤓ 上下<br>雙指捏合：放大縮小（雙指點兩下還原）　◀ ▶ 沿拍攝路線跳點",
    lockhint: `點一下畫面鎖定滑鼠・${K("Esc")} 解除`,
    fsHint: "點一下畫面進入全螢幕",
    loading: "載入中…", loadingScene: (n) => `載入 ${n}…`, preparing: "準備畫面中…",
    stat: (n, m) => `${n} splats・路線 ${m} m`, point: (i, n) => `點 ${i}/${n}`,
    joyMove: "移動", joyLook: "轉向",
    credit: `作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub 原始碼</a>`,
    scenes: {},
  },
  ja: {
    title: "3D Gaussian Splatting",
    prev: "◀ ルート", next: "ルート ▶", reset: "スタート",
    prevTip: "前の撮影地点 ([)", nextTip: "次の撮影地点 (])", resetTip: "スタート地点に戻る (0)", toggleTip: "パネルの表示／非表示 (H)",
    speed: "速度", lang: "言語",
    quality: "画質", qualities: { perf: "省電力", default: "標準", high: "高画質" },
    move: "移動", moves: { fly: "飛行", collide: "飛行（壁あり）", walk: "歩行" },
    helpDesktop: `画面をクリックするとマウスを固定、マウスで視点を動かします。${K("Esc")} で解除<br>${WASD} 前・左・後・右　${K("Space")} 上昇　${K("Shift")} 下降　${K("Ctrl")} または ${K("W")} を2回押すと加速<br>ホイール ズーム（中ボタンでリセット）　${K("F")} 全画面　${K("[")}${K("]")} 撮影ルートに沿って移動　${K("0")} スタート地点　${K("H")} パネルを隠す`,
    helpTouch: "左半分をドラッグ：前後左右に移動　右半分をドラッグ：視点　⤒ ⤓ 上下<br>2本指でピンチ：ズーム（2本指で2回タップで元に戻す）　◀ ▶ 撮影ルートに沿って移動",
    lockhint: `画面をクリックするとマウスを固定・${K("Esc")} で解除`,
    fsHint: "画面をタップすると全画面表示",
    loading: "読み込み中…", loadingScene: (n) => `${n} を読み込み中…`, preparing: "表示を準備中…",
    stat: (n, m) => `${n} splats・ルート ${m} m`, point: (i, n) => `地点 ${i}/${n}`,
    joyMove: "移動", joyLook: "視点",
    credit: `作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub（ソースコード）</a>`,
    scenes: {},
  },
  en: {
    title: "3D Gaussian Splatting",
    prev: "◀ Route", next: "Route ▶", reset: "Start",
    prevTip: "Previous capture point ([)", nextTip: "Next capture point (])", resetTip: "Back to the start (0)", toggleTip: "Show / hide panel (H)",
    speed: "Speed", lang: "Language",
    quality: "Quality", qualities: { perf: "Battery saver", default: "Standard", high: "High" },
    move: "Movement", moves: { fly: "Fly", collide: "Fly (solid walls)", walk: "Walk" },
    helpDesktop: `Click the view to lock the mouse, then move it to look around; ${K("Esc")} releases it<br>${WASD} move　${K("Space")} up　${K("Shift")} down　${K("Ctrl")} or double-tap ${K("W")} to sprint<br>Wheel zooms (middle click resets)　${K("F")} fullscreen　${K("[")}${K("]")} jump along the capture route　${K("0")} start　${K("H")} hide panel`,
    helpTouch: "Drag on the left half: move　Drag on the right half: look　⤒ ⤓ up / down<br>Pinch: zoom (double-tap with two fingers to reset)　◀ ▶ jump along the capture route",
    lockhint: `Click the view to lock the mouse · ${K("Esc")} releases it`,
    fsHint: "Tap the view for fullscreen",
    loading: "Loading…", loadingScene: (n) => `Loading ${n}…`, preparing: "Preparing the view…",
    stat: (n, m) => `${n} splats · route ${m} m`, point: (i, n) => `Point ${i}/${n}`,
    joyMove: "Move", joyLook: "Look",
    credit: `By kennyfs · <a href="${REPO}" target="_blank" rel="noopener">source on GitHub</a>`,
    scenes: {},
  },
};

const norm = (l) => {
  l = (l || "").toLowerCase();
  if (l.startsWith("zh")) return "zh-TW";
  if (l.startsWith("ja")) return "ja";
  if (l.startsWith("en")) return "en";
  return null;
};

export function pickLang() {
  const q = norm(new URLSearchParams(location.search).get("lang"));
  if (q) return q;
  try { const s = norm(localStorage.getItem("lang")); if (s) return s; } catch { /* storage may be blocked */ }
  for (const l of navigator.languages ?? [navigator.language]) { const n = norm(l); if (n) return n; }
  return "en";
}

export function saveLang(l) { try { localStorage.setItem("lang", l); } catch { /* ignore */ } }
