# DECISIONS

格式：日期｜決定｜考慮過的選項｜理由與證據

## 2026-12-01｜控制機改為工作站
- 選項：另一台工作站（brief 原本寫的）、目前的工作站。
- 決定：工作站。使用者刻意改到工作站（另一台工作站在跑其他工作）。`$T` 是工作站本機 tmpfs，所以專案綁在工作站。

## 2026-12-01｜工作站兼做 CPU 運算與暫存倉庫
- 選項：(a) 工作站只當控制台、所有像素工作在 Colab；(b) CPU 工作在工作站、GPU 工作在 Colab。
- 決定：(b)。
- 證據：工作站 tmpfs quota 303 GB（`quota -s`），機器 755 GB RAM、144 cores（我的上限 32 threads）。資料量只有 11.1 GiB。Colab GPU runtime 的 CPU 少且燒 CU。

## 2026-12-01｜Drive 存取用 rclone（B 帳號、drive scope、root_folder_id=toyosato）
- 選項：`colab drivemount`（CLI 的 SKILL.md 說需要人在終端機操作）、ADC（scope 只有 drive.file，讀不到使用者上傳的檔案）、A 帳號寫入（寫進去的檔案算 A 的容量）、rclone + B。
- 決定：rclone，以 B 授權，remote `gd:` 的根是 toyosato 資料夾。
- 備註：目前用 rclone 共用 client_id，rclone 警告它在 2026 年內停用 → 已請使用者建立自己的 client_id。
- 實測：工作站從 Drive 下載約 48 MB/s。

## 2026-12-01｜影片直接從 Drive 下載到工作站，不請使用者上傳
- 理由：48 MB/s，11 GB 約 4 分鐘。

## 2026-12-01｜鏡頭模型起點：INSV 檔尾的原廠校正
- 證據：telemetry-parser 0.x（Gyroflow）解析 `_00_` 檔尾，得到兩顆鏡頭的 Mei 模型（xi≈1.729、BrownV3 k1..k3,p1,p2）、焦距約 2317 px、主點、兩鏡頭相對旋轉、影像圓（半徑約 1478 px）、rolling shutter 23.5 ms、500 Hz IMU、每幀曝光。見 docs/insv/meta_092.json。
- 之後：在 SfM 裡以此為初值，再自我校正並交叉比對。

## 2026-12-01｜排除 092
- 使用者確認 092（17:01，25.6 s）是校外街道，不在學校範圍。不參與重建。

## 2026-12-01｜087/088 是 25 fps
- 087、088 的 fps 是 25，rolling shutter 36.9 ms，曝光較長（中位數 10 ms）；其他段 29.97 fps、23.5 ms。挑幀與 rolling shutter 處理要分開設定。

## 2026-12-01｜範圍：盡量涵蓋所有拍到的地方
- 使用者：「你應該覆蓋盡量大的範圍，未必只有我提到的」。
- 決定：影片與 2025-06 照片拍到、能重建的地方全部做（含沿途走廊、展示室、渡廊、側室、外部進場路線），不限 brief 列的區域。只有後期照片拍到的地方，照先前約定在 M1 後評估。

## 2026-12-01｜SfM 路線：虛擬針孔視角 rig + pycolmap（工作站 CPU）
- 選項：(a) 魚眼直接用 EUCM 雙相機 rig；(b) 校正後拼成 equirect 再用 EQUIRECTANGULAR 模型；(c) 用原廠校正把每顆鏡頭重投影成多個虛擬針孔視角，當成固定 rig。
- 決定：(c)。針孔影像給 SIFT 和 3DGS trainer 都最穩；內參和 rig 外參都是精確已知（由校正和視角旋轉定義），BA 中固定。pycolmap 4.2.1 支援 rig、global mapper。
- 遮罩：拍攝者在 rig 座標中幾乎固定，SfM 前必須遮掉（否則會被當成靜態結構）。

## 2026-12-01｜Colab GPU 選擇原則：每 CU 吞吐量最高
- 使用者：要找 CP 值最高的（單位時間完成量 ÷ CU 使用率），猜 L4 比 T4 好很多。
- 做法：M0 用實際訓練工作量在 T4、L4 各測一段（A100、G4 只短測），以「iterations/s ÷ CU/hr」選定，記錄數字。
- 已知：T4 = 1.24 CU/hr（`colab usage` 實測），2 vCPU、12 GB RAM。CLI 說明表示 L4 只有單一機型（忽略 --high-mem）。

## 2026-12-01｜Colab ↔ 工作站傳輸：專用 rrsync key（使用者建議）
- 實測：Colab→Drive 上傳只有約 1.8 MB/s（512 MB / 289 s）；工作站→Drive 約 30 MB/s；Drive→Colab 約 37 MB/s；`colab upload` 168 MB 回 500 錯誤。
- 決定：建立 `$XFER_KEY`（ed25519），在 authorized_keys 以 `restrict,command="/usr/bin/rrsync -no-del $T/xfer"` 限制，只能 rsync 存取 xfer 資料夾、不能刪除。私鑰只上傳到 Colab VM。authorized_keys 修改前備份為 `~/.ssh/authorized_keys.bak-20261201`。
- 待測：Colab→工作站（<workstation address>）是否可達與速度；另一條路是工作站經 `colab ssh --proxy-mode` 拉回。

## 2026-12-01｜Colab GPU：改用 L4，停掉 T4
- 實測：L4 = 12 vCPU、52 GB RAM、23 GB VRAM，約 2.33 CU/hr（兩台同時開時 3.57 減掉 T4 的 1.24）；T4 = 2 vCPU、12 GB RAM、1.24 CU/hr。
- gsplat 1.5.3 在 torch 2.14/cu130 要現場編譯 CUDA（PyPI 只有純 Python wheel），T4 的 2 vCPU 編得很慢。
- 決定：照使用者建議用 L4。L4 的 FP32 算力約為 T4 的 3.7 倍、CPU 6 倍，每 CU 吞吐量必然較高。L4 配不到時（12:20 曾兩帳號都 503）再退回 T4 或 A100 短測。
- wrapper 的 `colabw new` 在約 50 秒內放棄（使用者規則：約 60 秒）。

## 2026-12-01｜M0 SfM：比對策略、重力方向、排除室外段
- 比對：自訂相鄰視角組合（98k 對，617 s），加上 vocab tree 檢索（1270 次查詢，569 s），不用 `match_sequential` 的 `expand_rig`（約 29 萬對，預估 1 小時）。GLOMAP 1037 s。結果 508 個 frame 全部註冊進同一個模型，重投影誤差 0.91 px。
- 發現：086 在 45–55 s 的室外和門口段，尺度被放大約 7–9 倍：6 s 內「走」了 52 m，地面點在相機下方 14 m。室內段速度 0.4–1.0 m/s，正常。推測原因是室外和室內只靠門口相連，連結太弱。
- 決定：M0 匯出時排除 086 在 55 s 以前的 frame（`--drop 086:0-1647`），並濾掉主要由這些 frame 觀測到的點（`--pt_keep_frac 0.5`）。室外前庭交給 M1，和 080 一起重建。
- M1 檢查項目：用相鄰 frame 的速度（應在 0.3–1.5 m/s）偵測尺度漂移。這比看圖可靠。
- 重力方向：只用「相機 y 軸平均」會偏約 6.8°，因為每個 frame 的傾斜中位數約 20°。改用點雲平面法向量（地板和天花板），以 `scripts/gravity_align.py` 計算，牆面法向量檢查通過，|n·up| 平均 0.08。匯出時讓上方向對齊 +Z。
- 尺度：室內 1F 到 2F 的高度約 3.2 m（SfM 單位）；室內步行速度約 0.7 m/s。研判 SfM 單位接近公尺，可能偏小 10–20%。之後用門的高度或文獻尺寸校正。
