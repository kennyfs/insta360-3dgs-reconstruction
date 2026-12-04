// UI strings: Traditional Chinese (Taiwan), Japanese, English (US). Language: ?lang= > saved choice > browser > English.
const REPO = "https://github.com/kennyfs/insta360-3dgs-reconstruction";
const K = (s) => `<kbd>${s}</kbd>`;
const WASD = K("W") + K("A") + K("S") + K("D");

export const LANGS = { "zh-TW": "繁體中文", ja: "日本語", en: "English" };

export const STR = {
  "zh-TW": {
    title: "豊郷小学校旧校舎群・3D Gaussian Splatting",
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
    about: `以 Insta360 ONE X2 全景影片重建（2025 年 6 月拍攝），已移除人物。<br>目前是舊圖書館；本館、講堂等其他區域之後會陸續更新。<br>作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub 原始碼</a>`,
    scenes: { m0: "舊圖書館（觀光案內所）1F・2F", m0c08: "舊圖書館（觀光案內所）1F・2F", m1_d1: "本館 1F 走廊・講堂", m1_a1: "本館 1F 展示室", m1_b1: "本館 2F 走廊 A", m1_b2: "本館 2F 走廊 B", m1_c3: "本館 樓上教室", m1_e1: "本館 入口・樓梯・3F（部室）", m1_f1: "本館 1F 展示室・走廊・講堂", m1_x1: "外觀（本館正面・往圖書館的步道）", m1_g2: "本館 2F 長走廊", toyo_all: "豊郷小學校 舊校舎群（全區）", toyo_all2: "豊郷小學校 舊校舎群（全區・新合併）", toyo_c2_j: "豊郷小學校 舊校舎群（全區）" },
  },
  ja: {
    title: "豊郷小学校旧校舎群・3D Gaussian Splatting",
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
    about: `Insta360 ONE X2 の360°動画から再構成（2025年6月撮影）。人物は除去しています。<br>現在は旧図書館のみ。本館・講堂などは今後追加していく予定です。<br>作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub（ソースコード）</a>`,
    scenes: { m0: "旧図書館（観光案内所）1F・2F", m0c08: "旧図書館（観光案内所）1F・2F", m1_d1: "本館 1F 廊下・講堂", m1_a1: "本館 1F 展示室", m1_b1: "本館 2F 廊下 A", m1_b2: "本館 2F 廊下 B", m1_c3: "本館 上階の教室", m1_e1: "本館 玄関・階段・3F（部室）", m1_f1: "本館 1F 展示室・廊下・講堂", m1_x1: "外観（本館正面・図書館への小道）", m1_g2: "本館 2F 長廊下", toyo_all: "豊郷小学校 旧校舎群（全体）", toyo_all2: "豊郷小学校 旧校舎群（全体・新統合）", toyo_c2_j: "豊郷小学校 旧校舎群（全体）" },
  },
  en: {
    title: "Toyosato Elementary School, Former School Buildings · 3D Gaussian Splatting",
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
    about: `Reconstructed from Insta360 ONE X2 360° video (captured June 2025), with people removed.<br>This is the former library; the main building, the auditorium and other areas will be added later.<br>By kennyfs · <a href="${REPO}" target="_blank" rel="noopener">source on GitHub</a>`,
    scenes: { m0: "Former Library (Tourist Information), 1F–2F", m0c08: "Former Library (Tourist Information), 1F–2F", m1_d1: "Main Building 1F corridor and auditorium", m1_a1: "Main Building 1F exhibition rooms", m1_b1: "Main Building 2F corridor A", m1_b2: "Main Building 2F corridor B", m1_c3: "Main Building upper-floor classrooms", m1_e1: "Main Building entrance, stairwell and 3F (club room)", m1_f1: "Main Building 1F exhibition rooms, corridor and auditorium", m1_x1: "Exterior: main building front and the path to the library", m1_g2: "Main Building 2F long corridor", toyo_all: "Toyosato Elementary School old buildings (whole site)", toyo_all2: "Toyosato Elementary School old buildings (whole site, new merge)", toyo_c2_j: "Toyosato Elementary School old buildings (whole site)" },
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
