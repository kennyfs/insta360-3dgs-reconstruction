# 相關研究：Insta360 / 360 影片 → 3DGS（2026-12-01 網路調查）

這份是 subagent 在 2026-12-01 做的網路調查，只做查證，沒有執行任何東西。「授權未查」表示找到 repo，但沒讀 LICENSE。所有說法都還沒在本專案驗證過。

## 先講結論
- 靜止的人：SpotLessSplats、WildGaussians、DeSplat、RobustSplat、T-3DGS 的偵測器，都是靠「在不同視角或不同時間看起來不一致」來找干擾物。整段都坐著的人在各視角看起來是一致的，所以這些方法原則上去不掉他。
  - 直接證據：FullCircle（2026）示範 SpotLessSplats 去不掉長時間靜止的攝影者，limitations 也寫了 "struggles with static distractors"。
  - T-3DGS 附錄 E 寫明，半暫態的東西靜止夠久，就等於靜態物體。
- 剩下的路是語意法：提高 2D 遮罩的召回率，再把 2D 遮罩提升到 3D。我們的 3D 投票方向是對的。

## 1. 靜止或慢動的行人
- **FlashSplat**（ECCV 2024，github.com/florinshen/FlashSplat）
  - 做法：把 2D 遮罩變成每個 gaussian 的標籤。利用 alpha blending 是線性的，一步算出閉式最佳解，約 30 秒；用 background bias 項容忍有雜訊的遮罩。
  - 狀態：有程式碼，授權未查，建在 Inria 的 rasterizer 上。
  - 對我們：它就是我們 3D 投票的正式版。對每個 gaussian 累加遮罩內與遮罩外的 Σα·T，再加上 bias 門檻；自己寫比移植快。
- **SAM 3 / 3.1**（github.com/facebookresearch/sam3）
  - 做法：用文字提示（如 "person"）在影片中偵測、分割並追蹤每個實例。
  - 狀態：授權是 SAM License（條款未讀），權重要申請。
  - 對我們：可以把偵測傳播到漏抓的幀。但動漫立牌也會被 "person" 抓到，所以判斷真人或立牌要改在 3D instance 層級投票。
- **T-3DGS**（arXiv 2412.00155）
  - 對我們：只借一個點子：用 SAM2 往前、往後雙向傳播，讓人起身走動那幾幀的遮罩，延伸到他靜坐的幀。
- **FullCircle**（arXiv 2603.22572，github.com/theialab/fullcircle，3dgrut 的 fork）
  - 做法：處理攝影者遮罩。先偵測人並算出平均方向，以那個方向為中心合成一張 180° 魚眼，用 SAM2 以中心點為提示沿時間傳播，再映射回原始魚眼。
  - 對我們：可以取代固定的攝影者區域和天底錐。
- **Robust loss 類**（SpotLessSplats、WildGaussians、DeSplat、RobustSplat）
  - 對靜止的人無效，不值得做。
- **補洞**（AuraFusion360、Inpaint360GS）
  - 走動拍攝時，人背後的地方多半會從其他角度拍到，優先度低。

## 2. 漂浮點、霧、近處模糊
- **Pixel-GS 與 "Floaters No More"**
  - 針對靠梯度門檻 densify 的流程；我們用 MCMC，不值得做。
- **DN-Splatter**（WACV 2025，Apache-2.0）
  - 做法：用 Pearson 相關的單目深度 loss，加上法線先驗。
  - 對我們：可能是走廊霧最有效的解法，中等工作量。
  - CMU 用 Insta360 X4 實測，加深度先驗只多 0.17 dB，增益很小。
- **3dgs-deblur**（ECCV 2024）
  - 做法：用速度補償 motion blur 和 rolling shutter。
  - 對我們：.insv 有陀螺儀資料。gsplat 1.5.3 的 `rasterization()` 已有 `rolling_shutter` 參數，但 trainer 沒開放；中到高工作量。
- **曝光不一致**
  - gsplat 1.5.3 的 `--use_bilateral_grid` 可以直接開。
  - PPISP（2601.18336）只在 gsplat main 分支。
- **TIDI-GS**（2601.09291）
  - 用多視角一致性剪掉室內漂浮點。沒有程式碼。

## 3. 360 專屬
- **Fisheye-GS 與 3DGUT 用 200° 魚眼**（2508.06968，Insta360 One RS 1-inch）
  - 200° 只有約 20.5 dB，160° 最好（約 21.6–21.9 dB）。直接吃 200° 沒有明顯好處。
- **gsplat 3DGUT**（`--with_ut --with_eval3d`，KB4 魚眼）
  - 要把原廠標定重新擬合成 KB4；和 `--antialiased` 能不能一起用還不確定。
- **FullCircle**
  - 用原始雙魚眼訓練，報 29.6 dB 對 perspective 的 28.0 dB。但它的 perspective 基準不是我們的 10 視角 rig，所以不能拿來比。
- **其他**
  - Seam360GS 沒有程式碼。
  - OmniGS、ODGS、360-GS 要先拼接成 equirect，不適合我們。
  - GOFish（2610.37818）沒有程式碼。

## 4. 現成工具與流程
- **COLMAP 4.2**
  - rig 的 sequential pairing 不再產生無關的跨感測器配對；新增 Tangent Sampson error；有 `GlobalMapper.multiple_models`、`rig_verification`、`skip_image_pairs_in_same_frame`。
  - 4.1 起有原生 EQUIRECTANGULAR 相機模型（官方說比虛擬針孔快、但比較不準）。
- **kotohibi 實務指南**（Qiita / Zenn），可借三點：
  - SfM 遮罩和訓練遮罩分開：SfM 遮得廣，訓練只遮必要的。
  - 每幀的 cubemap 加 5–30° 隨機 yaw，增加視角多樣性。
  - 每秒挑最清晰的一幀，並關閉水平校正與防手震。
- **360° Gaussian Pro**（付費）
  - 有 "Geometry Timeline Check"，防止上下同一座樓梯時模型折疊。多樓層的本館要注意這點。
- **nerfstudio equirect 處理**：要先拼接好的影像。
- **ONE X2 專屬資料**：沒找到。

## 5. 大型多房間場景
- **Spark 2.0 LoD**（.RAD 格式、HTTP Range 串流、`build-lod`）：可以直接用。
- **Hierarchical 3DGS**（Inria，僅限非商用）：只借分塊訓練與歸屬刪除的流程。
- **合併的陷阱**：chunk bleeding 與 chunk ghosting。邊界外擴後分別訓練，合併時刪掉超出原邊界的 gaussian；室內沿牆或房間切塊。
- **前提**：所有段落要先在同一次全域 SfM 中註冊。

## 建議優先嘗試的前五項
1. **把 3D 投票做成 FlashSplat 式、以 instance 為單位**：被選中的 gaussian 不直接刪，而是渲染到所有訓練視角當遮罩，和 2D 遮罩取聯集後重新訓練。
2. **提高 2D 遮罩召回率**：用 SAM 3 文字提示加影片傳播；判斷真人或立牌改到 3D instance 層級；攝影者遮罩改用 FullCircle 式重投影；SfM 遮罩和訓練遮罩分開。
3. **處理走廊霧**：加入 Pearson 單目深度與法線先驗；開 `--use_bilateral_grid`，或改用 PPISP。
4. **大場景**：viewer 用 Spark LoD；記憶體不夠時依房間或樓層切塊訓練。
5. **試 3DGUT**：挑一段，直接用原始魚眼（裁到約 170°）訓練做 A/B。
