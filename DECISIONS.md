# DECISIONS（舊鎌掛小學校）

格式：日期｜決定｜考慮過的選項｜理由與證據。Toyosato 的決定在 `docs/toyosato/DECISIONS.md`，這裡只記錄不同或新增的部分。

## 2026-12-01｜沿用 Toyosato M0 的路線
- 選幀 0.33 s + 模糊剔除 → 10 視角針孔 rig（1440²，f=720）→ YOLO11l-seg + CLIP（ViT-L-14 v2 重評分，`--p_key p_max`）+ 攝影者區域 + 天底錐 → pycolmap 4.2.1 rig + smart pairs + vocab tree + GLOMAP → gravity_align → gsplat 官方 MCMC + `--visible_adam`，`TOYO_NORM=scale`、`TOYO_MAX_SCALE_M=0.4` → 剪枝門檻 2 → SPZ。
- 理由：同一台相機、同樣的拍法，Toyosato M0 已驗證（holdout PSNR 26.6）。

## 2026-12-01｜暫存放 /tmp，不放 /dev/shm
- `/tmp`：全機共用 1,048,576 inode（剩約 90 萬）；`systemd-tmpfiles` 每天 02:47 刪掉閒置超過 3 天的檔案。
- `/dev/shm`：inode 多，但 Linger=no、RemoveIPC 預設開啟，所有 session 結束（包括 monitor 砍 sshd）時會被整個清空。
- 決定：`/tmp`，重要中間產物同步到 `gk:work/`；不用定期 touch 規避清除政策（和 Toyosato session 約定）。使用者確認。

## 2026-12-01｜共用狀態檔分開
- Colab CLI 狀態檔：`sessions_<acct>_kai.json`（Toyosato 用 `sessions_<acct>.json`）。CLI 同步時會改寫整個檔案，共用會互相蓋掉。
- rclone：獨立的 `~/.config/rclone/kaigake.conf`（remote `gk`，與 `gd` 同一個 token）。rclone 更新 token 時會重寫整個 config。
- 與 Toyosato session 的協調：home 裡的共用筆記檔（append-only，Toyosato session 提議，使用者同意）。

## 2026-12-01｜照片第一版不進重建
- 266 張手機照片、沒有全景。第一版只用來檢查尺度與補洞評估；影片涵蓋範圍內先不加。

## 2026-12-01｜攝影者遮罩：條件頻率規則（Kaigake 新增）
- 背景：相機架在背包桿上（頭頂後方），L1D 正對背包。YOLO 只在 41% 幀抓到，CLIP 常判非真人。
- 選項：(a) 沿用 Toyosato（≥50% 幀才固定遮）→ L1D 不遮；(b) 手畫固定多邊形；(c) 條件頻率：在有偵測到的幀中 ≥30% 被蓋到 → 固定遮。
- 決定：(c)，加上逐幀實例與天底錐。理由：背包在 rig 座標幾乎不動，(c) 自動且可套用到任何視角；(b) 要人工且不同拍法要重畫。

## 2026-12-01｜SfM 不等完整偵測
- 用每 10 幀的 CPU 抽樣偵測做保守遮罩（固定攝影者區域 + 天底錐），SfM 立刻開始；完整偵測（Colab）只用於訓練遮罩。路人很少，SfM 不受影響。

## 2026-12-01｜單一長鏡頭的回訪配對
- vocab tree 的前幾名幾乎都是相鄰幀（Toyosato 已觀察到）。改為取 40 個候選、去掉相差 <10 s 的，每個查詢保留 6 個。查詢視角用水平與側向的 L0D,L1U,L0L,L0R,L1L,L1R。

## 2026-12-01｜人物偵測用 T4（實測每 CU 效益比 L4 好）
- L4 兩個帳號都配不到。T4（帳號 A）：YOLO11l-seg + CLIP B32 偵測 1,386 張 1440² 約 167–206 s，每秒 7–8 張，每小時 1.24 CU；Toyosato 的 L4 約每秒 6.7 張、2.33 CU/h。
- 決定：偵測和重新評分用 T4；訓練仍以 L4 優先（T4 只有 2 vCPU、16 GB VRAM，訓練預計會受 CPU 和記憶體限制）。
- 同一帳號同時開第二台 session 被拒，所以 L0 和 L1 兩組在同一台 VM 上依序跑。

## 2026-12-01 22:00 職員室內部不建模
- **背景**：1F 職員室是 NPO 現在仍在使用的辦公室，裡面有一位工作人員。影片只在 252–256 s 隔著走廊的玻璃門拍到。使用者要求整個房間內部都不要建模。
- **照片**：使用者特准在室內拍的兩張照片不在 photos.tar 中（03:14:56 到 03:16:45 之間沒有任何照片）。v1 也本來就不用照片。
- **做法**：`scripts/room_exclude.py`。在 export 後的座標系定一個盒子：沿走廊方向涵蓋整間房，深度從玻璃門牆後約 5 cm 起，到超過對面外牆，高度從地板到天花板。
  - **初始點**：刪掉落在盒子內的點。
  - **訓練遮罩（fail closed）**：只要某張影像在 SfM 中觀測到盒內的 3D 點（及同視角 ±0.5 s 的鄰近影格），就把整個盒子的投影遮掉。門框與毛玻璃也一起遮掉，代價是那面牆會留下空白，事後拿 still 給使用者看。
  - **訓練後**：刪掉中心落在盒內的 Gaussians。
  - **保證來自遮罩，不是刪除**：玻璃面上可能「畫」上室內的顏色，所以只刪 Gaussians 不夠。
- **驗收（未通過前不寄 250–258 s 的走廊畫面，也不交付 viewer）**：
  - 遮罩必須完整蓋住 L1R 6064–6092 的工作人員，以及透過玻璃看到的對面亮窗；
  - 用最終模型從訓練視角和正對玻璃的新視角渲染，確認看不到室內。
- **攝影者以外的人**：改用使用者確認過的事件清單 `--allow`（視角＋影格範圍＋框）。CLIP 只用來排序 review sheet，不再用分數門檻決定，因為 v3 也無法把玩偶、立牌、雜物和真人分開。
