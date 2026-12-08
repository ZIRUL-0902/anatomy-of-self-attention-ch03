# Lab 01 Validation Report

## 1. Task Summary

`CODEX-CH03-LAB01` 補齊 Chapter 03 的六組 NumPy 實驗、六道練習、四組互動控制、Figure 3-2 與 Obsidian 整合入口。沿用工作區原有的教材草稿與目錄。工作區及交付資料夾皆無 Git 儲存庫。

## 2. Environment

| 項目 | 實測版本或設定 |
|---|---|
| 作業系統與架構 | macOS 27.2.1（26B131），arm64 |
| Python | 3.12.16，隔離虛擬環境，CPU |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2，Agg backend |
| ipywidgets | 8.1.9 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |
| 瀏覽器檢查環境 | JupyterLab 4.6.7、Chrome 158.0.8127.108、Playwright 1.65.3 |

Notebook 運算使用 NumPy，圖表使用 Matplotlib，互動使用 ipywidgets。本機格式驗證與新 kernel 執行使用 nbformat、nbclient、ipykernel。`python -m pip check` 回報無相依衝突。JupyterLab 與 Playwright 僅用於本次瀏覽器驗證，套件清單列出 Lab 所需的直接相依套件。

## 3. Deliverables

| 路徑 | 用途 | 存在 | 查核 |
|---|---|---|---|
| `README.md` | 安裝、執行、製圖、測試與整合說明 | 是 | 指令及路徑已核對 |
| `requirements.txt` | Notebook 與本機驗證相依套件 | 是 | 安裝與相依檢查通過 |
| `notebooks/lab01-mathematical-foundations.ipynb` | Lab 01 與保留的執行輸出 | 是 | 格式與順序執行通過 |
| `assets/figures/ch03/ch03-02-matrix-linear-transformation.png` | 第 03 章 Figure 3-2 | 是 | 尺寸、幾何與目視檢查通過 |
| `scripts/generate_ch03_figures.py` | 重建圖檔 | 是 | 原始檔名與重建尺寸通過 |
| `tests/test_lab01.py` | 數值、圖表與互動回呼測試 | 是 | 22 項通過 |
| `integration/lab01-obsidian-integration.md` | Lab 入口、圖說與 Notebook 連結 | 是 | 檔名、標題及兩個連結路徑已核對 |
| `reports/lab01-validation-report.md` | 驗證證據與整合說明 | 是 | 見本報告 |

## 4. Mathematical Verification

表中 `atol` 是絕對容差。8 位小數的 Softmax 參考值以 `rtol=0`、`atol=5e-9` 比對。其他未另註的浮點運算使用 `assert_allclose` 或 `isclose`。表內值按閱讀所需顯示位數。

| 檢查 | 預期 | 實際 | 容差或判定 | 結果 |
|---|---|---|---|---|
| Dot product | 手算、`np.dot`、`@` 皆為純量 32 | 32、32、32 | 純量 shape；浮點近似 | PASS |
| `[3,4]` 的 L1、L2、∞ norm | 7、5、4 | 7、5、4，與 NumPy 相符 | 浮點近似 | PASS |
| `[3,4]` 與 `[4,-3]` | 長度皆 5，dot 與 cosine 皆 0，夾角 90° | 5、5、0、0、90° | `atol=1e-12` | PASS |
| Cosine 方向及零向量 | 同向 1，垂直 0，反向 −1，零向量拋出錯誤 | 各方向符合，零向量拋出 `ValueError` | 浮點近似；錯誤型別 | PASS |
| 手寫矩陣乘法 | `[[58,64],[139,154]]`，shape `(2,2)` | `[[58,64],[139,154]]`，與 NumPy 相符 | 精確 shape；浮點近似 | PASS |
| 逐元素與矩陣乘積 | `[[5,12],[21,32]]` / `[[19,22],[43,50]]` | 同預期的兩個矩陣 | 精確 | PASS |
| 非交換性 | `AB=[[2,6],[0,3]]`，`BA=[[2,4],[0,3]]` | 右上元素分別為 6、4，其餘元素相同 | 精確 | PASS |
| 轉置 | `A.T=[[1,4],[2,5],[3,6]]`；一維 `.T` 仍為 `(3,)` | 轉置相符；一維、直欄、橫列 shape 為 `(3,)`、`(3,1)`、`(1,3)` | 精確 | PASS |
| 三維軸交換 | `(2,3,4)` 經 `.T` 為 `(4,3,2)`，僅交換最後兩軸為 `(2,4,3)` | 兩組 shape 均相符，同一元素在交換後的位置正確 | 精確 | PASS |
| Softmax 基準 | `[0.66524096,0.24472847,0.09003057]` | `[0.6652409557748218,0.24472847105479764,0.09003057317038046]`，與 naive 相符 | `atol=5e-9`；保留排序及 shape | PASS |
| Softmax 性質 | 等分得到 `1/3`；負分可得正權重；沿所選軸非負且和為 1 | 相等分數均分；中等負分得到正權重；兩軸各自正規化；`[-1000,0]` 得 `[0,1]` | 權重和 `atol=1e-12`；浮點可下溢為零 | PASS |
| 大分數與共同平移 | 大分數得 `[0.09003057,0.24472847,0.66524096]`；兩組平移相同 | 大分數得 `[0.09003057317038046,0.24472847105479764,0.6652409557748218]`；兩組平移均相符 | 參考值 `atol=5e-9`；平移 `atol=1e-12` | PASS |
| 逐橫列與全域 Softmax | 逐橫列符合循環排列，每列和為 1；全域算例每列和為 `1/3` | 兩組和分別顯示 `[1,1,1]` 與 `[0.33333333,0.33333333,0.33333333]` | 權重 `atol=5e-9`；加總 `atol=1e-12` | PASS |
| 單一目標位置 | 貢獻 `[[0.4,0],[0,2],[0.6,0.6]]`，輸出 `[1,2.6]` | 顯式加法與 `weights @ V` 皆為 `[1,2.6]` | 浮點近似 | PASS |
| 多個目標位置 | `[[1,2.6],[1.8,1],[1.6,2.2]]` | `[[1.0,2.6],[1.7999999999999998,1.0],[1.5999999999999999,2.2]]`；權重各列和為 1 | 浮點近似；輸出 shape `(3,2)` | PASS |
| Convex combination | 初始端點 `[1,2.6]`；單一係數選到頂點；全零顯示提示 | 初始與頂點座標吻合；全零回傳 `None`；三個 `1e308` 正規化後均為 `1/3` | 浮點近似；零值分支 | PASS |
| Shape tracking | `X(4,8)`、`W(8,3)`、`Y(4,3)`、`S(4,4)`、`A(4,4)`、`Z(4,3)` | shape 全部相符，`S` 對稱、`A` 不對稱且每列和為 1、`Z` 皆有限。批次由 `(2,4,8)` 映成 `(2,4,3)` | 精確 shape；對稱與正規化近似 | PASS |
| Broadcasting | `[[11,22,33],[14,25,36]]`，shape `(2,3)` | 同預期；不相容的長度 2 拋出 `ValueError` | 精確 | PASS |
| Figure 3-2 | `W @ [1,2] = [2,1]` | `[2,1]` | `rtol=0`、`atol=0` | PASS |
| 六道解答 | dot 為 0；norm 皆 3、cosine 為 `8/9`；矩陣積 `[[6,3],[7,-1]]`；兩題 Softmax 權重各正規化；加權積 `[[3,1.5],[0.4,2.8]]` | 六個 code cell 各自通過驗算。Softmax 輸出 `[0.21194156,0.21194156,0.57611688]` 與 `[[0.33333333,0.33333333,0.33333333],[0.46831053,0.06337894,0.46831053]]` | 浮點近似；涉及的矩陣 shape 精確 | PASS |

## 5. Automated Tests

```bash
python -m unittest discover -s tests -v
```

從交付資料夾執行。測試用 nbformat 讀取 Notebook，依序執行原始程式碼，再對同一批函式、結果與回呼比對。共 22 項，通過 22，失敗 0，錯誤 0，略過 0，結果 **PASS**。

## 6. Notebook Execution

先以 `nbformat.validate()` 驗證格式，再以 `NotebookClient(..., timeout=120, kernel_name="python3")` 啟動隔離環境的 Python 3 kernel。使用 IPC 和空的執行目錄，從第一格依序執行，每格執行計數為 1–25。完成後再次驗證 Notebook 格式並保存此次輸出。

| 情境 | 執行 | 靜態 PNG | Widget views | 失敗 cell / 非預期錯誤 |
|---|---|---|---|---|
| 預設啟用互動 | 25 / 25 | 6 | 4 | 0 / 0 |
| 模擬 `ipywidgets` 無法匯入 | 25 / 25 | 6 | 0 | 0 / 0 |

Naive Softmax 的 `overflow encountered in exp` 與 `invalid value encountered in divide` 為預期的兩則警告，已在示範 cell 內捕捉。該組 naive 輸出為 `[nan, nan, nan]`，stable 輸出為有限權重。本機 Notebook 執行結果為 **PASS**。

## 7. Scientific Visualization

- `ch03-02-matrix-linear-transformation.png` 經 `python scripts/generate_ch03_figures.py` 產生，PNG 尺寸為 4800 × 2700、長寬比為 16:9，影像中繼資料讀取為 300 DPI。以相同環境重建的 PNG 與交付檔逐位元組相同。
- 兩圖的 x、y 軸範圍皆為 `(-0.38, 2.62)`。資料座標轉換檢查確認水平、垂直及面板之間的單位刻度一致。箭頭均從 `(0,0)` 出發，端點分別為 `(1,2)` 和 `(2,1)`。
- 實際開圖檢查軸標、刻度、矩陣、箭頭及兩個分量算式。這組向量的長度恰好同為 $\sqrt{5}$，圖中顯示的是方向與分量的改變。Notebook 的六張靜態圖也逐張檢視。

## 8. Interactive Experiment Validation

| 實驗 | 本機程式驗證 |
|---|---|
| Vector Geometry | 初始值與四個預設值正確；回呼更新 PNG；四組 dot、cosine 與夾角吻合 |
| Row-by-Column Explorer | 初始索引為 `(1,1)`；四格各經回呼產生不同 PNG；每格數值與對應 row-by-column 計算相符 |
| Softmax Explorer | 滑桿從 −10 到 10、步長 0.1、初始值 `[2,1,0]`；四種預設均經回呼，權重與直接 exponential 正規化相符 |
| Convex Combination | 初始、全零與單一頂點情境皆經回呼；全零顯示的圖保留原本的三角形 |

使用本機 JupyterLab 與 Chrome 實際操作四組控制項。依序套用反向向量預設、將矩陣輸出橫列從 1 改到 2、套用均勻分數預設、將凸組合係數全部調為 0。四個瀏覽器回傳的 PNG 均與 Notebook 對應狀態的渲染結果一致，以 SHA-256 比對內容。瀏覽器頁面 JavaScript 錯誤為 0。瀏覽器互動檢查 **PASS**。

## 9. Cross-Chapter Audit

工作區及本次附件未提供 Chapter 02、03 的理論 Markdown。兩章正文的章節、圖表與公式編號、引用、程式碼圍欄、表格分欄及 LaTeX 渲染為 **NOT TESTED**。可直接檢查的範圍包括交付的 Lab、圖、README 與 Obsidian 片段。圖名和圖片嵌入一致。整合片段的兩個連結使用相同分支與 Notebook 路徑。

章 02 §2.2 的指定分數已用交付的 stable Softmax 重算。輸入為 `[1.2, 3.5, 0.8, 2.1]`，以下為實際 float64 輸出。

```text
[0.07090134089386467, 0.7071829103664223, 0.04752659009196391, 0.17438915864774898]
sum = 0.99999999999999989
```

三位小數為 `[0.071, 0.707, 0.048, 0.174]`，與任務提供的預期相符。若正文列出不同數字，可用此組數字更新。取得章節來源後，可核對 Markdown 表格中的絕對值表示。數學式使用 `\lvert x\rvert` 可避免裸 `|` 被 Markdown 當成分欄符號。

章 03 的指定範例已核對。草稿補齊 norm、轉置、row-wise Softmax、broadcasting、幾何預設及第六道練習。極大有限係數原本直接加總會溢位，已改用最大係數縮放後再正規化。獨立審查發現 convex combination 圖例覆蓋端點標示，圖例已移到座標區外。

## 10. Google Colab Compatibility

已審查 Notebook 格式、CPU 套件、獨立啟動、靜態圖與套件匯入說明。Notebook 用空工作目錄跑完，程式未參照專案模組、資料或機器特定路徑。

Locally executed and designed for Google Colab compatibility; actual Google Colab execution has not been verified.

Colab runtime **NOT TESTED**。

## 11. Known Limitations

兩章理論 Markdown 待提供。GitHub 儲存庫為私有，從 GitHub 在 Colab 開啟 Notebook 需要授權存取。實際 Colab 執行待驗證。

## 12. Manual Integration Instructions

1. 從 `integration/lab01-obsidian-integration.md` 複製 Lab 入口到第 03 章。
2. 把 Figure 3-2 放入 Vault 的附件資料夾，將圖片嵌入和圖說貼到 3.8.3。
3. 使用整合片段的連結開啟 GitHub 上的 Notebook。也可在 Colab 開啟已上傳的副本，再以 CPU runtime 執行全部單元。

## 13. Final Acceptance Status

**PASS**。22 項測試全部通過。Notebook 在兩個新 kernel 分別完成 25/25 個 code cell。Figure 3-2 通過尺寸、座標與目視檢查，四組互動均通過本機瀏覽器實測。Colab runtime 與章 02、03 正文稽核依其個別狀態列示。

### 交付複驗（2026-12-09）

將 Notebook 單獨複製到專案外，清除儲存的輸出與 widget 狀態，並在兩個空工作目錄各用新 kernel 執行。兩次皆完成 25/25 個程式單元，產生的六張靜態圖逐位元組相同。另重跑 22 項自動測試及四組本機 Chrome 互動，均通過。Matplotlib 重建的 Figure 3-2 與交付檔逐位元組相同。以 Python 標準函式庫獨立驗算第 02 章指定的 Softmax 範例，與 Notebook 在絕對誤差 $10^{-15}$ 內一致。此次複驗未發現需要更正的規格預期值。
