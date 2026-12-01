# PROGRESS（舊鎌掛小學校，append-only）

Toyosato 的歷史紀錄搬到 `docs/toyosato/`。

## 2026-12-01
- 20:05 使用者同意計畫。暫存放 `/tmp`（`/dev/shm` 在 Linger=no 時登出會被清空；`/tmp` 每天清掉閒置 3 天的檔案，所以重要中間產物要同步到 `gk:work/`）。
  - `pkcheck` 顯示這台可以自己開 linger（不用 sudo），但沒有開，維持 `/tmp`。
- 20:10 從 Toyosato 的 repo clone 一份（不 push 回去）；工作區 `$T=/tmp/$USER/kaigake`；Colab 回傳落點 `$XFER`（本機 /tmp，路徑由受限 rrsync key 決定）。機器相關的私人設定放在 gitignored 的 `local.env`。
- 20:10 rclone v1.76.0 放 `$T/tools`；remote `gk` 放在獨立的 `~/.config/rclone/kaigake.conf`（root = Drive 的 kaigake 資料夾），沒有改共用的 `rclone.conf`。
- 20:11 下載完成（約 1 分鐘，5.2 GB 影片 + 0.9 GB 照片），兩個 INSV 的 md5 與 Drive 一致；photos.tar md5 也一致。
- 20:15 venv（uv、Python 3.12）：torch 2.15.0+cpu、torchvision 0.29.2、pycolmap 4.2.1、ultralytics 8.4.224、open-clip-torch、telemetry-parser 0.4.0、exifread 3.5.1 等。
- 20:19 inventory：
  - 只有一段錄影 371（2026-06-28 12:03 JST），**24 fps**、459.25 s、11,022 / 11,021 幀（`_00_` 多一幀，同 Toyosato）。
  - 相機與 Toyosato 同一台（序號相同），原廠校正完全相同；韌體 v1.0.92（Toyosato v1.0.62）；rolling shutter 23.52 ms。
  - IMU 加速度平均 (-5.8, -7.4, 1.9)，Toyosato 是 (-9.2, -2.6, 0)：平均持機角度差約 40°。
  - 照片：266 張 Pixel 手機 JPG（3 張夜景模式），全部 2026-06-28 拍攝，**沒有全景照片**。
- 20:22 proxy（GOP 12 → 每 0.5 s 一張，919 張）與 contact sheet；`contact_sheets.py` 改成讀環境變數 `GOP`。
  - 覆蓋索引 `docs/coverage_index.md`：全程室內；318–345 s 走樓梯從 1F 到 2F；1F 和 2F 都有教室（外觀相似，需檢查錯接）。
