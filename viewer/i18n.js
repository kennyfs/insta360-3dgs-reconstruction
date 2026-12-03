// UI strings: Traditional Chinese (Taiwan), Japanese, English (US). Language: ?lang= > saved choice > browser > English.
const REPO = "https://github.com/kennyfs/insta360-3dgs-reconstruction";
const K = (s) => `<kbd>${s}</kbd>`;
const WASD = K("W") + K("A") + K("S") + K("D");

export const LANGS = { "zh-TW": "繁體中文", ja: "日本語", en: "English" };

export const STR = {
  "zh-TW": {
    title: "しゃくなげ學校（旧鎌掛小学校）・3D Gaussian Splatting",
    prev: "◀ 路線", next: "路線 ▶", reset: "起點",
    prevTip: "上一個拍攝點 ([)", nextTip: "下一個拍攝點 (])", resetTip: "回到起點 (0)", toggleTip: "顯示／隱藏面板 (H)",
    speed: "速度", lang: "語言",
    quality: "畫質", qualities: { perf: "省電", default: "標準", high: "高畫質" },
    move: "移動方式", moves: { fly: "飛行", collide: "飛行（不穿牆）", walk: "行走" },
    fsHint: "點一下畫面進入全螢幕",
    helpDesktop: `點一下畫面鎖定滑鼠、移動滑鼠轉向，${K("Esc")} 解除<br>${WASD} 前左後右　${K("Space")} 上　${K("Shift")} 下　${K("Ctrl")} 或連按兩下 ${K("W")} 加速<br>滾輪 放大縮小（按中鍵還原）　${K("F")} 全螢幕　${K("[")}${K("]")} 沿拍攝路線跳點　${K("0")} 起點　${K("H")} 隱藏面板`,
    helpTouch: "左搖桿：前後左右移動（抬頭往前推會往上）　右搖桿：轉向<br>單指拖曳畫面也可轉向　◀ ▶ 沿拍攝路線跳點",
    lockhint: `點一下畫面鎖定滑鼠・${K("Esc")} 解除`,
    loading: "載入中…", loadingScene: (n) => `載入 ${n}…`,
    stat: (n, m) => `${n} splats・路線 ${m} m`, point: (i, n) => `點 ${i}/${n}`,
    joyMove: "移動", joyLook: "轉向",
    about: `以 Insta360 ONE X2 全景影片重建（2026 年 6 月拍攝），已移除人物。<br>範圍是校舍室內 1F・2F。<br>作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub 原始碼</a>`,
    scenes: { kaigake_s4: "校舍室內 1F・2F", kaigake_v3: "校舍室內 1F・2F（舊版）" },
  },
  ja: {
    title: "しゃくなげ學校（旧鎌掛小学校）・3D Gaussian Splatting",
    prev: "◀ ルート", next: "ルート ▶", reset: "スタート",
    prevTip: "前の撮影地点 ([)", nextTip: "次の撮影地点 (])", resetTip: "スタート地点に戻る (0)", toggleTip: "パネルの表示／非表示 (H)",
    speed: "速度", lang: "言語",
    quality: "画質", qualities: { perf: "省電力", default: "標準", high: "高画質" },
    move: "移動", moves: { fly: "飛行", collide: "飛行（壁あり）", walk: "歩行" },
    fsHint: "画面をタップすると全画面表示",
    helpDesktop: `画面をクリックするとマウスを固定、マウスで視点を動かします。${K("Esc")} で解除<br>${WASD} 前・左・後・右　${K("Space")} 上昇　${K("Shift")} 下降　${K("Ctrl")} または ${K("W")} を2回押すと加速<br>ホイール ズーム（中ボタンでリセット）　${K("F")} 全画面　${K("[")}${K("]")} 撮影ルートに沿って移動　${K("0")} スタート地点　${K("H")} パネルを隠す`,
    helpTouch: "左スティック：前後左右に移動（上を向いて前に倒すと上昇）　右スティック：視点<br>画面を1本指でドラッグしても視点を動かせます　◀ ▶ 撮影ルートに沿って移動",
    lockhint: `画面をクリックするとマウスを固定・${K("Esc")} で解除`,
    loading: "読み込み中…", loadingScene: (n) => `${n} を読み込み中…`,
    stat: (n, m) => `${n} splats・ルート ${m} m`, point: (i, n) => `地点 ${i}/${n}`,
    joyMove: "移動", joyLook: "視点",
    about: `Insta360 ONE X2 の360°動画から再構成（2026年6月撮影）。人物は除去しています。<br>校舎内の1F・2Fが対象です。<br>作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub（ソースコード）</a>`,
    scenes: { kaigake_s4: "校舎内 1F・2F", kaigake_v3: "校舎内 1F・2F（旧版）" },
  },
  en: {
    title: "Shakunage Gakkō (Former Kaigake Elementary School) · 3D Gaussian Splatting",
    prev: "◀ Route", next: "Route ▶", reset: "Start",
    prevTip: "Previous capture point ([)", nextTip: "Next capture point (])", resetTip: "Back to the start (0)", toggleTip: "Show / hide panel (H)",
    speed: "Speed", lang: "Language",
    quality: "Quality", qualities: { perf: "Battery saver", default: "Standard", high: "High" },
    move: "Movement", moves: { fly: "Fly", collide: "Fly (solid walls)", walk: "Walk" },
    fsHint: "Tap the view for fullscreen",
    helpDesktop: `Click the view to lock the mouse, then move it to look around; ${K("Esc")} releases it<br>${WASD} move　${K("Space")} up　${K("Shift")} down　${K("Ctrl")} or double-tap ${K("W")} to sprint<br>Wheel zooms (middle click resets)　${K("F")} fullscreen　${K("[")}${K("]")} jump along the capture route　${K("0")} start　${K("H")} hide panel`,
    helpTouch: "Left stick: move (look up and push forward to climb)　Right stick: look<br>You can also drag the view with one finger　◀ ▶ jump along the capture route",
    lockhint: `Click the view to lock the mouse · ${K("Esc")} releases it`,
    loading: "Loading…", loadingScene: (n) => `Loading ${n}…`,
    stat: (n, m) => `${n} splats · route ${m} m`, point: (i, n) => `Point ${i}/${n}`,
    joyMove: "Move", joyLook: "Look",
    about: `Reconstructed from Insta360 ONE X2 360° video (captured June 2026), with people removed.<br>It covers the school interior, 1F and 2F.<br>By kennyfs · <a href="${REPO}" target="_blank" rel="noopener">source on GitHub</a>`,
    scenes: { kaigake_s4: "School interior, 1F–2F", kaigake_v3: "School interior, 1F–2F (previous)" },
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
