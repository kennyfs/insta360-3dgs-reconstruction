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
