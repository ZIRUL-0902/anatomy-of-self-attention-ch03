# Anatomy of Self-Attention

## Chapter 03 — Mathematical Prerequisites

### Lab 01 — Mathematical Foundations with NumPy

六組 CPU 實驗從 dot product 和 matrix multiplication 開始，逐步驗算 stable Softmax 與 weighted sum。四組互動練習提供靜態圖，六道課後練習附可執行的參考解答。序列 shape 範例使用固定種子 42。

| 路徑 | 用途 |
|---|---|
| [notebooks/lab01-mathematical-foundations.ipynb](notebooks/lab01-mathematical-foundations.ipynb) | 正式 Code Lab 與執行輸出 |
| [assets/figures/ch03/ch03-02-matrix-linear-transformation.png](assets/figures/ch03/ch03-02-matrix-linear-transformation.png) | Figure 3-2 |
| [scripts/generate_ch03_figures.py](scripts/generate_ch03_figures.py) | 重現線性變換圖 |
| [tests/test_lab01.py](tests/test_lab01.py) | 驗證 Notebook 原始程式碼、互動回呼及製圖 |
| [integration/lab01-obsidian-integration.md](integration/lab01-obsidian-integration.md) | Lab 入口、連結模板、圖片嵌入與圖說 |
| [reports/lab01-validation-report.md](reports/lab01-validation-report.md) | 數值、執行環境及驗證結果 |
| [requirements.txt](requirements.txt) | Notebook、製圖和本機驗證的套件 |

#### 安裝、製圖與測試

從本目錄執行。驗證環境使用 Python 3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/generate_ch03_figures.py
python -m unittest discover -s tests -v
```

在 Jupyter 或支援 Jupyter 的編輯器開啟 Notebook，選擇已安裝套件的 Python kernel，再執行全部單元。如果前端沒有顯示控制項，可直接查看靜態圖，或在 setup cell 將 `ENABLE_WIDGETS` 設為 `False` 後重跑。

用新 kernel 執行並驗證 Notebook 可執行以下指令。執行輸出會留在記憶體，適合在修改前先確認環境。

```bash
python - <<'PY'
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path("notebooks/lab01-mathematical-foundations.ipynb")
notebook = nbformat.read(path, as_version=4)
nbformat.validate(notebook)
NotebookClient(notebook, timeout=120, kernel_name="python3").execute()
nbformat.validate(notebook)
PY
```

#### Obsidian、GitHub 與 Google Colab

將 Figure 3-2 複製到 Vault 附件資料夾。把整合片段的 Lab 入口貼到第 03 章，將圖片及圖說貼到 3.8.3。Notebook 可單獨上傳至 Colab，以 CPU runtime 執行全部單元。若要從私有 GitHub 儲存庫載入 Colab，請在 GitHub 選單啟用 **Include private repos** 並授權存取。[Obsidian 整合片段](integration/lab01-obsidian-integration.md)

本機數值、Notebook 執行與圖像檢查見驗證報告。Colab runtime 的執行狀態另列於報告。
