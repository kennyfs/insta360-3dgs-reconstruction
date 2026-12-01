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
- 20:24 GitHub 備份（使用者開的 private repo，可能公開）：本機舊歷史含主機名稱、學號路徑、IP，不推。另開 orphan branch `kaigake`，內容去識別化；私人值移到 gitignored 的 `local.env`；`scripts/privacy_check.sh` 加 git hooks（pattern 檔放在 repo 外，兩個 session 共用）。照片 EXIF 的 GPS（`photos.csv`）與相機序號不推。
- 20:27 使用者補上全景照：`indoor.tar`（6 張 ONE X2 equirect 6080×3040：2F 社團教室 4 張、隔壁大房間 2 張）、`outdoor.tar`（3 張操場與校舍外觀，不足以做室外，照範圍不做）。全景裡有拍攝者與另一人，之後要遮。
- 20:40 frame_stats 完成（單一 ffmpeg 解兩路 2880² HEVC，17 分鐘）。選幀：0–458 s，1,386 幀（全程移動，無靜止段）。
- 20:52 `render_views.py` 加 `--chunk i/n`（seek 到 keyframe、兩鏡頭以 pts 配對；與從頭解碼逐像素相同）與 `--dec_threads/--cv_threads`。6 段平行約 5 分鐘渲染 13,860 張；有一段因 systemd `TasksMax=120` 讓 PyAV 開 thread 失敗（EAGAIN），單獨重跑。
- 20:55 **拍攝方式與 Toyosato 不同**：相機架在背包上的桿子、位於頭頂後方。L0D（往前、近水平）看到後腦勺與前方房間；L1D（往後下方）正對背包和肩膀；L1C 偶爾拍到腳。
  - CPU 抽樣偵測（每 10 幀，1,390 張，6×4 threads，200 s，約 7 img/s，與 L4 相當）：L0D 96% 幀偵測到頭（CLIP p 中位數 0.89）；L1D 只有 41% 幀偵測到背包與肩膀，CLIP p 中位數 0.27。
  - Toyosato 的「≥50% 幀出現就固定遮」在 L1D 是 0%。新增 `person_masks2.py --zone_cond 0.3`：在「有偵測到攝影者的幀」中 ≥30% 被攝影者多邊形蓋到的像素一律固定遮。L1D 固定遮罩 0 → 18.4%，背包在每一幀都被遮住（已給使用者看）。
  - 2F 社團教室的動漫立牌：CLIP p=0.00，保留；同一幀下方的腿和鞋 p=0.99，遮掉。
- 21:01 SfM 先用抽樣結果做保守遮罩（`scripts/sfm_masks.py`：每個視角固定的攝影者區域 + 天底錐 + 抽樣幀的所有人），不必等 Colab 偵測。
  - 視角 L1C,L0C,L0L,L0R,L0D,L1L,L1R,L1U（排除 L1D 背包、L0U 正上方）。
  - `run_sfm.py --vocab_min_gap 240 --vocab_keep 6`：vocab tree 取 40 個候選、去掉時間相差 <10 s 的，每個查詢留 6 個遠距離配對（單一長鏡頭的回訪）。
- 20:58– Colab：兩個帳號都配不到 L4（Service Unavailable），改成 L4→T4 依序重試。Drive 上傳遇到 rclone 共用 client_id 的全域速率限制（403），改用會重試的 `rclone copyto`。
- 21:25 L0 偵測完成（T4，6,930 張約 15 分鐘）。**CLIP 誤判問題**：攝影者區域以外 `p_max ≥ 0.3` 的 230 個框幾乎全是物品（家具、工具、袋子、藍色帆布、社團教室的動畫玩偶與立牌），分數都約 1.0。原因：v1/v2 提示詞只比「真人 vs 繪製人物」，非人的照片類物體被歸為真人。
  - 新增 v3 提示詞（非人類別：家具、袋子、工具、帆布、玩偶、立牌…）。B-32 測試：雜物間 38→20、社團教室 20→13，鏡中倒影仍為 0.94–1.0。正式用 ViT-L-14 v3 在 T4 上計算。
- 21:30 **SfM 比對的 thread 陷阱**：matcher 與 verifier 各開 `num_threads`，26 thread 時取樣到 53 個 runnable（超過 32 的規定）。停掉後以 `--match_threads 13` 重啟，峰值 28；已比對的配對會跳過。
- 21:40 **使用者人工確認**：影片中的真人只有攝影者本人、攝影者在鏡子與窗戶中的倒影，以及兩層木造主建築 1F 職員室裡的一位工作人員。範圍確定只做室內。
  - 灰上衣、黑背包的人（L0R 280/410/453 s）是攝影者的鏡中倒影，要遮。
  - 302–308 s 雜物間的藍綠色物體是塑膠袋與帆布（看過原解析度），不是人。
- 21:56 L1 偵測完成（T4，6,930 張 862 s，8.0 img/s）。22:00 停掉 kai-m0（T4 從 21:04 到 22:00，約 1.2 CU）。
- 21:45 **使用者要求**：1F 職員室是 NPO 仍在使用的辦公室，整間內部都不建模（做法見 DECISIONS）。使用者在室內拍的兩張照片不在 photos.tar 中。
- 22:05 **真人遮罩改用 allowlist**（`data_inventory/people_allow.json`，共 15 個事件）。看過 505 個 track 的 review sheet：
  - 開頭 0–9 s 和結尾 455 s 之後，攝影者在操作相機。
  - 攝影者自己的腳和手：L1C/L1L/L1D 中，框中心距離 rig 下方 62° 以內的偵測。L1R 已排除，因為在那裡這條規則會抓到社團教室的玩偶。
  - 倒影：L0R 133–140、184、279–281、410、453 s；L1C/L1R/L1U 166 s；L1R 434 s；L0D 59 s 走廊盡頭的玻璃門。
  - 職員室透過玻璃：250–259 s，所有視角。
  - 其餘 535 個偵測都是物品、海報、玩偶和立牌，不遮。
