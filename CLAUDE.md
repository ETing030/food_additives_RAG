# food_additives_RAG

拍食品成分表，判讀添加物並查法規限量的助理。開發由 Claude 負責，tina 審核。

## 寫程式
- 註解少而精確：每個 function 用一行 docstring 說明主要功能，其他註解只在「看程式碼看不出原因」時才寫。
- 每個功能都要附 pytest 自動化測試。測試不呼叫真實模型 API，用假的回應代替。
- 交付前先跑 `pytest`，並回報實際結果。
- 每個 PR 只做一件事，方便審核。

## 環境
- 用 conda，不用 venv：`conda env create -f environment.yml`，再 `conda activate food_additives`。
- API key 只放 `.env`，不可提交。這個 repo 是 Public。

## 設計原則
- 限量、用途、類別一律查 SQLite，不由模型產生；查不到就回答「無法確定」。
- 抽取任務用 temperature 0 和結構化輸出，結果要經 pydantic 驗證。
- 給使用者看的輸出一律用台灣繁體中文。
