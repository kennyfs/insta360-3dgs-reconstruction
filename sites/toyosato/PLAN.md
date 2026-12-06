# PLAN — 豊郷小学校旧校舎群 3DGS 網頁漫遊

最後更新：2026-12-01

## 目標（來自 docs/brief_chat.md、docs/brief_prompt.md 與使用者後續回覆）
- 用 2025-06-15 那趟的 ONE X2 影片（10 段，約 16 分鐘）加照片，重建可在瀏覽器（three.js + Spark）走動觀看的 3DGS。
- 路人全部移除，桌椅與桌上物品保留。外觀只做拍到的正面。
- 給使用者自己玩、分享連結給朋友。不需要 Blender mesh。
- 以 2025-06 為主：2025-06 的照片參與 SfM 與訓練；2025-08、2026-06 的照片只用在結構沒變的地方（SfM 銜接），不決定外觀。
- 只有後期照片拍到的地方：M1 先不做，M1 後再評估（做的話標「不同時期」、可開關）。
- 範圍：盡量涵蓋所有拍到的地方，不限使用者列舉的區域（2026-12-01 使用者指示）。
- 排除 092（校外街道）。

## 環境與分工（已查證）
| 位置 | 角色 | 備註 |
|---|---|---|
|工作站 `~/toyosato`（home，剩約 1.3 GB） | git repo：程式、文件、小圖 | 不放任何大檔 |
|工作站 `$T`（tmpfs，quota 303 GB） | 原始影片、幀、遮罩、SfM 等工作資料；venv、工具 | 重開機就清空 → 貴的產物要備份到 Drive |
|工作站 CPU（上限 32 threads，用 systemd-run） | INSV 解析、解碼、覆蓋索引、挑幀、魚眼→透視、contact sheet、可能含 SfM | 免 CU |
| Colab GPU（A 優先，T4/L4 預設） | 人物偵測 + SAM2 遮罩、3DGS 訓練、沿路線算圖稽核 | 每個 job：rclone 拉 tar → 本機算 → tar 傳回 Drive |
| Google Drive `toyosato/`（B，rclone remote `gd:`） | 原始資料（唯讀）＋ `work/`（各階段 tar + manifest、報告、review 影片） | |

## 流程與里程碑
0. 環境與盤點：rclone（已通）、Colab↔Drive 傳輸測試、INSV 結構與檔尾解析（telemetry-parser 已能讀出原廠鏡頭校正、IMU、曝光）、照片 EXIF。
1. 覆蓋索引：每段低解析度 contact sheet 與時間軸 → 每段拍哪裡、銜接點、停留、長時間不動的人。
2. **M0 試做**：挑一個小而完整的區域（預設舊圖書館），從頭跑到最陽春的 viewer；決定鏡頭模型、挑幀密度、遮罩流程、trainer、GPU；量時間與 CU 並外推。
3. **M1**：全部段落 joint SfM → 俯視軌跡對照平面圖 → 分區訓練 → 清理 → 殘留路人稽核。
4. **M2**：three.js + Spark viewer 完善、壓縮、最終報告。

## 目前狀態
見 PROGRESS.md。
