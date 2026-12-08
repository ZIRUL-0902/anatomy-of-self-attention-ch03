## Code Lab — Lab 01: Mathematical Foundations with NumPy

用 NumPy 驗證 dot product、matrix multiplication、stable Softmax 和 weighted sum。從單一向量的運算走到完整的序列 shape tracking，為後續的 Self-Attention 實作準備。

### Learning Objectives

- 手算 dot product 與矩陣乘法，再用 NumPy 核對。
- 比較 naive 與 stable Softmax，觀察分數差如何改變權重。
- 追蹤權重與序列矩陣的各個軸，驗算加權聚合結果。

### Notebook Access

使用 Python 3、NumPy、Matplotlib 與 CPU。互動控制項使用 `ipywidgets`，靜態圖可直接閱讀。可用本機 Jupyter 開啟 `notebooks/lab01-mathematical-foundations.ipynb`，也可將 Notebook 手動上傳至 Colab 並執行全部單元。

兩個連結皆使用 GitHub 私有儲存庫 `ZIRUL-0902/anatomy-of-self-attention-ch03` 的 `main` 分支。若要從 GitHub 載入 Colab，請在「開啟筆記本 → GitHub」勾選 **Include private repos** 並授權存取。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch03/blob/main/notebooks/lab01-mathematical-foundations.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch03/blob/main/notebooks/lab01-mathematical-foundations.ipynb)

驗證狀態為本機 CPU 完整執行，Colab runtime 尚未實測。

---

### Figure 3-2 圖片整合

將 `assets/figures/ch03/ch03-02-matrix-linear-transformation.png` 複製到 Obsidian Vault 的附件資料夾，再把下方圖片嵌入與圖說貼到 3.8.3「Matrix as a Linear Transformation」。

![[ch03-02-matrix-linear-transformation.png]]

*Figure 3-2. 矩陣 $W$ 將向量 $(1,2)^{\mathsf T}$ 映射為 $(2,1)^{\mathsf T}$。線性變換可以改變向量的長度、方向及分量組合方式。*
