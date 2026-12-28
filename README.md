# Edama Studio

<p align="center"><img src="src/edama_studio/assets/hero_novel_ja.png" alt="日本語小説特化" width="49%"> <img src="src/edama_studio/assets/hero_rp_character_kit_ja.png" alt="日本語ロールプレイ特化" width="49%"></p>

`Edama Studio` は、`third-intelligence/edama-petit-0.1-31b-a3b`（52 層 Hybrid Mamba-2 + Attention + 128-expert MoE、総パラメータ 31.2B / 活性 3.2B）向けの、**省 VRAM ハイブリッド推論エンジン + OpenAI 互換サーバー + 日本語小説・キャラクターロールプレイ Web スタジオ** です。

`llama.cpp` や `vLLM` では動かない **外付け条件付きメモリ `EdamaEngramSidecar`（`EngramEdit`）** と **厳密 3 値化モデルの記憶保持を支える `Looped LoRA`（`num_loops=3`）** を、**`6〜8 GiB` 級の単一 GPU VRAM** で動かすために設計しました。外部 Web フレームワーク（FastAPI や Gradio）は使わず、Python 標準ライブラリ `ThreadingHTTPServer` と SSE ストリーミングだけで構成しています。

---

## なぜ 31.2B モデルが 5〜8 GiB VRAM で動くのか

`edama-petit-0.1-31b-a3b` は、総パラメータの **94.08%**（`29.37B`、23 層 × 128 個）がルーテッド MoE Expert で構成されています。

- 常時計算する非 Expert 層（Mamba-2 SSM・Attention・Shared Expert・埋め込み層）は、BF16 フル精度でも実測 **`3.46 GiB`** です。
- 52 層の大半が定数状態の Mamba-2 層（23 層）であり、Full Attention は 6 層だけのため、文脈を伸ばしても KV キャッシュが増えにくい構造です。
- 1 トークンごとに発火する Expert は 128 個中 6 個だけです。オフロードした MoE 層の重みは CPU RAM に置いたままにします。
- 生成中や短い入力では、**C++17** または **Rust** の AVX2/FMA カーネルが経路選択と Expert の計算を CPU で行い、GPU とは隠れ状態だけをやり取りします。
- 長い入力では、使う Expert の重みだけをピン留めメモリから GPU へ送り、GPU でまとめて計算します。どちらが速いかの境目は PC によって違うため、起動時に測って決めます。

```mermaid
flowchart LR
  U["Web Studio / SillyTavern"] -->|"HTTP / SSE (/api/*, /v1/chat/completions)"| S["Edama Studio Server (stdlib)"]
  S --> R["RuntimeManager (hot-swap LoRA & Engram)"]
  R --> G["Single GPU (3.46 GiB BF16 + 7 MoE layers + Looped LoRA)"]
  G -->|"hidden states"| C["Native CPU-SIMD MoE (16 offloaded layers)"]
  C -->|"MoE output, or active experts for long prompts"| G
  G <-->|"Layer 2 & 16 hooks"| E["EdamaEngramSidecar (535 MB CPU RAM)"]
```

---

## 実測ベンチマーク（8 GiB の GPU を想定）

0.1 と 0.2 のエンジンを同じ PC で交互に 3 回ずつ動かした中央値です。[`benchmarks/bench_engine.py`](benchmarks/bench_engine.py) で測り、結果は [`benchmarks/engine_0.2_8gb.json`](benchmarks/engine_0.2_8gb.json) に入れています。

| 測ったもの | 0.1 | 0.2 | 差 |
| --- | ---: | ---: | ---: |
| モデル読み込み（重みは RAM ディスク上） | 52.4 秒 | **27.1 秒** | 1.9 倍 |
| 読み込みで使う RAM | 12.40 GiB | **7.41 GiB** | -4.99 |
| 起動後いちばん最初の返答が出るまで | 16.25 秒 | **1.21 秒** | 13.5 倍 |
| 短い入力の返答が出るまで | 5.06 秒 | **1.11 秒** | 4.5 倍 |
| 長い入力（1,267 トークン）の返答が出るまで | 79.37 秒 | **1.50 秒** | 53.1 倍 |
| 次のターン（+37 トークン） | 3.21 秒 | **1.10 秒** | 2.9 倍 |
| 同じターンの再生成 | 0.45 秒 | **0.23 秒** | 2.0 倍 |
| 生成速度 | 3.3 tok/s | **8.6 tok/s** | 2.6 倍 |
| ピーク VRAM (Reserved) | 5.48 GiB | **6.29 GiB** | +0.81 |

- モデルは `roleplay-ja-ternary` と同梱の Engram、設定は `--vram-budget-gib 7.3` です。PyTorch が使える VRAM は `8.0 GiB` に制限しました。
- PC は Ryzen 9 7950X3D と RTX PRO 6000 Blackwell（単一 GPU、WSL2）です。GPU 自体は 8 GiB 級の製品より速く、CPU は別の作業でほぼ埋まっていました。お使いの PC では値が変わります。
- 生成速度は CPU の混み具合に左右されます。別に測り直したときの差は 1.7 倍でした。以前ここに載せていた 0.1 の `16.93 tok/s` は、別の GPU で 15 トークンを 1 回だけ測った値なので、表の値とは比べられません。空いた PC では差がもっと小さくなる可能性があります。
- 長い入力の差は混雑が原因ではありません。0.1 は[以前の記録](benchmarks/kv_compaction_8gb_verification.json)でも、2,665 トークンの最初の読み込みに `66.8 秒` かかっています。
- 返答は毎回いちばん確率の高い語を選ぶ設定です。6 種類の入力のうち 3 回とも同じ文になったのは、0.1 が 3 種類、0.2 が 6 種類すべてでした。
- 出力の質は変わりません。3,155 トークンの日本語文書を読ませたときの平均 NLL は、0.1 が `1.8841` と `1.8859`（2 回）、0.2 が `1.8847` と `1.8846` です。

### 0.2 で変えたこと

- **長い入力の読み込み。** オフロード中でも 1 回に最大 2,048 トークンを処理します。0.1 は 16 トークンずつでした。空き VRAM が少ないときは自動で小さくし、Linux 用の Mamba カーネルが使えない Windows では 1,024 トークンまでにします。
- **MoE の計算。** 3 値化、INT4、W4A8 の計算を 1 つの実装にまとめ、CPU カーネルも書き直しました。0.1 では同じ入力でも計算結果がわずかに揺れていましたが、同じ起動中なら完全に同じ値になります。
- **RAM の使用量。** PyTorch のピン留めメモリは大きさを 2 のべき乗へ切り上げるため、343 MiB の層が 575 MiB を占めていました。必要な分だけを確保し、モデルを外したときに返します。
- **GPU に置く層の数。** 予算の余白を見直し、8 GiB の設定で 4 層から 7 層に増えました。実際の空き VRAM が予算より少ない PC では、空きに合わせて減らします。
- **起動直後。** GPU カーネルの調整を読み込み中に済ませ、結果を次回も使います。

---

## 主な機能

1. **小説執筆スタジオ（`小説執筆スタジオ`）**
   - ジャンル別テンプレート（純文学・幻想譚・ミステリ・時代小説・ダークファンタジー）を内蔵しています。
   - **2 段階 `<think>` 構成執筆** により、「1. プロット構成を生成」で出た日本語構成案を人間が編集してから「2. この構成で本文を執筆」できます。
   - 連作時の冒頭再出力を防ぐ直前本文抜粋コンテキストと `repetition_penalty=1.08`、**縦書き / 横書き切替**、Markdown / TXT 保存に対応しています。
2. **キャラ RP・Engram スタジオ（`キャラRP・Engramスタジオ`）**
   - モデル本体と未編集 `adapters/edama-rp-engram/` には特定キャラクターの人格は固定されていません。
   - `AI_AGENT_HOWTO_JA.md` 開始プロンプトのワンクリックコピーと、AI エージェントが作った 3 ファイル（`character_profile.json`・`char_dialogues.jsonl`・`char_lore.json`、CSV/Markdown 台本可）の一括インポート・品質検査・`Looped LoRA` 学習起動を備えています。
   - ベース 31B モデルを再読み込みせずに **`LoRA` / `Engram` を即時切替** でき、ライブ `EngramEdit` ボタンで口癖や固有名詞を書き込めます（`--lora` 装着時は自動で `steps=30 / lr=0.02 / lambda_anchor=2.0` と `eval_paraphrases` NLL 最良時点へのロールバックが有効）。
3. **エンジン設定・OpenAI 互換 API（`エンジン設定・OpenAI API`）**
   - 11 種類の `StudioYebisu-ship-it` プリセット（通常版 6 種と低拒否・Uncensored v2 版 5 種）、VRAM バジェット選択（`6 GiB` / `8 GiB` / `12 GiB` / `16 GiB` / `24 GiB` / `自動`）、52 層ハイブリッド配置マップ（`linear_attention` / `full_attention` / `moe` GPU / `moe` CPU-SIMD / Engram Hook）を表示します。
   - `EpochAnchorStore` 自動コンテキスト圧縮、`HybridPrefixCache` ヒット統計、および外部 `llama-server` 向け `--llama-server-url` プロキシ設定を管理できます（`POST /api/compaction`・`POST /api/rp/compact`・`POST /api/kv-cache`・`POST /api/upstream`）。
   - SillyTavern や OpenWebUI からそのまま接続できる `/v1/models` と `/v1/chat/completions` を提供します。`stream: true` の SSE、`reasoning_content`、`finish_reason` に対応しています。
   - サンプリングは `temperature`・`top_p`・`top_k`・`min_p`・`repetition_penalty`・`presence_penalty`・`frequency_penalty`・`stop`・`seed` と、言い回しの繰り返しを抑える `dry_multiplier`（`dry_base`・`dry_allowed_length`・`dry_penalty_last_n`）を受け付けます。DRY は「」や改行を対象から外すので、会話文の形は崩れません。
   - 接続が切れたクライアントの生成は自動で止まり、次の依頼をすぐ受け付けます。

---

## 長文コンテキスト圧縮と Hybrid KV + Mamba-2 + Engram キャッシュ

### 2 万トークン超で文脈が崩れる原因

`NemotronHForCausalLM`（52 層）は 23 層の Mamba-2 SSM 層（固定約 `47.3 MiB` の再帰状態）と 6 層の Full Attention 層（`num_key_value_heads=2`、`head_dim=128`、RoPE なしの NoPE）で構成されています。Full Attention 6 層全体の BF16/FP16 KV キャッシュは `6 KiB/token`（`4,096` トークンで `24.0 MiB`、`8,192` トークンで `48.0 MiB`）しか消費しません。

- GGUF メタデータは `context_length = 262144` を宣言していますが、`llama.cpp` で `--context-shift` を有効にすると Attention KV の中間トークンだけが捨てられ、巻き戻せない Mamba-2 再帰状態と不整合が起きます。
- `-ctk q4_0` や `-ctk q8_0` による KV 量子化は、削減量が `24 MiB` 未満である一方、2 KV ヘッドの NoPE 精度を落とします。
- 2 万トークン超の生ログをそのまま流すと、学習時の `<= 4,096` トークン分布を超えて Mamba-2 の固定状態が薄まります。
- SillyTavern の Author's Note のように履歴途中へ `role: "system"` を挟むと、`chat_template.jinja` が `System message must be at the beginning.` で失敗します。

### Epoch-Anchored Hysteresis 圧縮（`src/edama_studio/compaction.py`）

- RP と `/v1/chat/completions` は既定 `4,096` トークン（`--rp-max-context 4096`）、小説続きは既定 `6,144` トークン（`--novel-max-context 6144`）で自動圧縮します。圧縮モードは `--compaction-mode extractive|sliding|off` で選べます。
- 上限超過時に `target_ratio=0.72` まで古いターンを退避し、`EpochAnchorStore` が要約アンカーを 8 から 12 ターン連続で固定してプレフィックス一致率を維持します。アンカーは退避した本文と照合してから使うので、同じ挨拶で始まる別の会話の要約が混ざることはありません。
- 履歴途中の `role: "system"` メッセージは `[場面・進行メモ]` へ折り畳みます。過去ターンの `<think>...</think>` ブロックは除去し、OpenAI 配列形式の `content` も正規化します。単一のキャラカードが予算を超えた場合は先頭 `70%` と末尾 `30%` を保持します。

### 4 スロット Hybrid KV + Mamba-2 + Engram プレフィックスキャッシュ（`src/edama_studio/kv_cache.py`）

- `DynamicCache`（Attention KV 6 層と Mamba-2 23 層の `conv_states` / `recurrent_states`）および `EdamaEngramSidecar` の状態を同期したまま CPU RAM に保持します（`--kv-cache-slots 4`、`--no-kv-cache` で無効化）。
- `--kv-snapshot-int8` を指定すると、CPU へ退避した Attention KV スナップショットをヘッド・トークン単位の対称 INT8 で圧縮します。
- プロンプトを `<|im_start|>assistant\n` の直後で分割し（`len(prefix) <= len(full_ids) - 1`）、増分トークンだけをプリフィルします。1 回に処理する量は空き VRAM に合わせて `256` から `2,048` トークンの間で決めます。`/api/kv-cache` の `prefill_chunk_tokens` で固定もできます。

### 外部 `llama.cpp`（`Q8_0.gguf` / `TQ2_0.gguf`）の推奨起動とプロキシ

`llama-server` 単体で GGUF 版を使う場合は、コンテキスト長を絞ってシフトを無効化し、KV キャッシュを `f16` で固定します。長編小説では `-c 8192` を指定してください。

```bash
llama-server -m edama-petit-0.1-31b-a3b-roleplay-ja-Q8_0.gguf -c 4096 --no-context-shift -ctk f16 -ctv f16 --port 8080
```

モデル重みを二重に読み込まず圧縮だけを通すには、`--cpu-only --llama-server-url` を付けて起動します。`EpochAnchorStore` 圧縮、履歴途中 `system` の折り畳み、および `cache_prompt: true` / `id_slot: 0` のスロット再利用が有効になります。

```bash
edama-studio --cpu-only --llama-server-url http://127.0.0.1:8080
```

### 長文ログの圧縮結果

`18,101` トークンの長文ログを `2,669` トークン（退避 `194` ターン、維持 `29` ターン、履歴途中の `system` 1 件を折り畳み）へ圧縮し、初期の約束 3 項目（`銀の懐中時計`・`北の灯台`・`金曜`）をすべて思い出せることを確認しています。記録は [`benchmarks/kv_compaction_8gb_verification.json`](benchmarks/kv_compaction_8gb_verification.json) にあります（待ち時間の値は 0.1 のものです）。

---

## クイックスタート

### 1. インストール

#### Ubuntu / WSL2 / Google Colab（推奨）

C++17 ネイティブ CPU-MoE カーネルと Triton Mamba カーネルに必要なビルドツールを先に入れてからインストールします。

```bash
sudo apt-get update && sudo apt-get install -y build-essential python3-dev
git clone https://github.com/yebisu0529-ship-it/edama-studio.git
cd edama-studio
pip install -e .
```

`uv` を使う場合も同じ環境で `uv pip install -e .` を実行できます。

#### macOS（Apple Silicon）

macOS 14 以降の Apple Silicon では、PyTorch 2.5 以降の MPS を使い、非 Expert 層と、メモリ予算に収まる量子化 MoE Expert を Apple GPU で実行します。残りの Expert は CPU で計算します。Python 3.11 以降と、CPU カーネルのビルドに使う Xcode Command Line Tools が必要です。

##### Mac アプリ

macOS 14.4 以降の Apple Silicon では、Finder から起動できる `Edama Studio.app` をビルドできます。アプリ内に Python、PyTorch、CPU カーネル、Core ML を含むため、ビルド済みアプリの利用時に Python やコンパイラを別途インストールする必要はありません。モデルの重みは含まれません。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[macos]'
bash macos/build_app.sh
open 'dist/Edama Studio.app'
```

ビルドには Xcode Command Line Tools が必要です。`.[macos]` に CMake と Ninja を含めています。初回ビルドでは公式 llama.cpp b13743 の macOS arm64 版を取得し、SHA-256 を検証してサーバー、共有ライブラリ、ライセンスを同梱します。同じタグのソースも SHA-256 を検証して取得し、`macos/hybrid/` の変更を適用して Core ML 対応の `llama-hybrid` をビルドします。以後は `build/llama-b13743.tar.gz` と `build/llama-src.tar.gz` を再利用します。`dist/Edama Studio.app` が既にある場合は上書きせず終了します。別の出力先は `EDAMA_APP_OUTPUT`、ビルド用 Python は `EDAMA_BUILD_PYTHON` で指定できます。生成されたアプリはローカル用のアドホック署名です。他のMacへの配布には Developer ID 署名と公証が別途必要です。

ビルド環境で `.venv/bin/python macos/smoke_test.py 'dist/Edama Studio.app'` を実行すると、小型の検証用モデルを一時生成し、アプリ内エンジンでの読み込みと生成を確認できます。`--ane` を追加すると Core ML 経路、`--training` を追加すると Looped LoRA 学習も検査します。それぞれ別に実行してください。モデルのダウンロードは行いません。

- キャラクターデータや学習結果は `~/Library/Application Support/Edama Studio/Work/`、エンジンログは `~/Library/Logs/Edama Studio/engine.log` に保存します。アプリ内のメニューからログを開けます。
- 「エンジン設定・OpenAI API」でモデルを選び、「モデルをダウンロード」を押すと、読み込み前に取得できます。進捗、必要な容量、保存先を表示します。中止やアプリの終了後も、取得済みファイルは再実行時に再利用されます。通常の Hugging Face キャッシュ（既定では `~/.cache/huggingface/hub/`）を使い、既にあるモデルも再利用します。読み込み時に未取得ファイルを自動取得する従来の使い方もできます。
- 「モデルキャッシュ管理」では Hugging Face のモデルと未完了ダウンロードを一覧表示し、対象と解放見込みを確認して削除できます。対応する `huggingface_hub` では GGUF ファイルも個別に削除できます。Edama Studio での読み込み・学習・ダウンロード中は削除が制限されます。キャッシュは他のアプリとも共有されるため、他で使用していないことを確認してください。LM Studio のモデルや Xet の共通チャンクは対象外です。
- **Mac アプリ単独で GGUF を使う**場合は、「エンジン設定・OpenAI API」→「GGUF ファイルを選択…」→「モデルを読み込む」の順で操作します。信頼できる配布元のモデルを使用してください。既存のファイルをその場で読み込むため、コピーや LM Studio の起動は不要です。
- GGUF プリセットから「モデルをダウンロード」で形式を選んだ場合は、完了後に「取得した GGUF を選択」を押します。保存済みのモデルは「モデルキャッシュ管理」→「内蔵エンジンで使う」からも選べます。分割モデルはすべてのパートを同じフォルダに揃え、先頭ファイルを指定します。
- 内蔵 llama.cpp はオフラインモードで起動し、認証付きのローカル接続で小説、RP、OpenAI 互換 API に応答します。アンロード・モデル切り替え・アプリ終了時に停止します。コンテキストは 8,192 トークン、同時生成は 1 件です。Metal の配分は llama.cpp が決めます。「CPU のみ」も使用できます。PyTorch 用の VRAM バジェット、ANE、LoRA、Engram は適用されません。
- ソースから実行する場合は `llama-server` を PATH に置くか、`EDAMA_LLAMA_SERVER` に実行ファイルのパスを指定します。モデル ID 欄または `/api/load` の `model_id` にローカルの .gguf パスを指定してください。アプリ版の実モデル検査には `macos/smoke_test.py` の `--gguf /path/to/model.gguf` を使用できます。
- LM Studio で実行したい場合は「LM Studio の保存済みモデル」の「一覧を更新」でモデルを選んで「モデルを読み込む」を押してください。LM Studio のモデル一覧は Hugging Face キャッシュとは別です。
- 「アンロード」は Edama Studio からの LM Studio 接続を解除します。LM Studio 側のモデルやサーバーは、他のアプリで使っている場合に備えて停止しません。LM Studio で API 認証を有効にしている場合は `LM_API_TOKEN` を環境変数に設定してから Edama Studio を起動してください。
- アプリを終了すると内部サーバーと実行中の学習・ダウンロードジョブも終了します。OpenAI 互換 API のポートは起動ごとに自動選択され、画面の「エンジン設定・OpenAI API」に表示されます。サーバーはこのMacのループバックアドレスだけで待ち受け、ブラウザからのアクセスは `localhost` / `127.0.0.1` / `::1` のオリジンに限ります。
- PyTorch 版の共有 Expert に Core ML を使う場合は「PyTorch で Apple Neural Engine を使用」を選びます。GGUF には以下の専用設定があります。

##### Apple Silicon Hybrid Engine（GGUF・実験機能）

「エンジン設定・OpenAI API」でローカル GGUF を選び、実行モードを指定して「モデルを読み込む」を押します。初期設定は「標準の llama.cpp」です。LM Studio や外部サーバーには適用されません。「CPU のみ」との併用は標準モードに限ります。

| 実行モード | API の `apple_mode` | 動作 |
| --- | --- | --- |
| 標準の llama.cpp | `standard` | 従来の同梱サーバー。測定なし |
| 自動 | `auto` | 下の 4 構成を順番に測定して選択。利用できない構成は理由を表示 |
| GPU 優先 | `metal` | 同梱サーバーの標準 Metal 配置。速度比較の基準 |
| CPU + GPU | `cpu_gpu` | 先頭 N 層の範囲内にある MoE の重みを CPU に配置 |
| GPU + ANE | `gpu_ane` | 1 トークン生成時の共有 Expert を Core ML で並列実行 |
| CPU + GPU + ANE | `cpu_gpu_ane` | CPU への MoE 配置と Core ML の並列処理を併用 |

自動モードでは各構成を別プロセスで一つずつ起動し、4 トークンの準備生成後、固定入力で 24 トークンを 2 回生成します。生成速度が GPU 優先の 105% 以下なら GPU 優先を維持します。速度は入力長、メモリの空き、他の処理で変動します。読み込みのたびに比較するため数分かかることがあります。結果を見て次回から手動指定もできます。CPU 分担の N は `apple_cpu_layers`（1～52、初期値 4）です。MoE の個数ではなく、モデル先頭から数える範囲です。

ANE モードは単一ファイルの Nemotron-H MoE、共有 Expert が Q8_0 の 2688 → 3712 → 2688、ReLU² の構成が対象です。プロンプトの一括処理では従来の GGML 計算を使います。1 トークン時は共有 Expert を FP16 の Core ML モデルに渡し、選択型 Expert の計算と並行して進め、最後に出力を加算します。Core ML が ANE を優先する計算計画を確認しますが、実行デバイスの決定は Core ML が行います。推論回数は Core ML 呼び出し成功数です。予測失敗や非有限値を検出した層では CPU 計算に切り替えます。精度差で生成文が変化することがあります。

Apple Silicon の共有メモリを使用できるときは、Metal の共有イベントで入力の準備を Core ML に通知します。選択型 Expert の出力は GPU に残し、共有 Expert の結果が必要になる箇所で待ち合わせて GPU 上で加算します。共有イベントを利用できない場合は従来の CPU 経由で処理します。比較や切り分けには起動時に `EDAMA_METAL_EVENTS=0` を設定してください。`/api/status` の `apple_hybrid.metal_handoffs` は共有イベントを経由した層の累計処理回数です。実際の ANE 使用率は表しません。

コンパイル結果は `Work/apple-hybrid-cache/` に格納し、共有重み・macOS・Core ML Tools のバージョンに基づいて再利用します。Edama 31B の 23 層では約 0.9 GiB です。Hugging Face のキャッシュ削除とは独立しています。不要な場合はアプリ終了後にこのフォルダを削除できます。

`POST /api/load` では次のように指定します。`GET /api/status` の `apple_hybrid` に測定値、採用モード、Core ML の層数と呼び出し回数が出ます。

```json
{"model_id":"/path/to/model.gguf","apple_mode":"cpu_gpu_ane","apple_cpu_layers":4}
```

実モデルで検査するコマンドは `.venv/bin/python macos/smoke_test.py 'dist/Edama Studio.app' --gguf /path/to/model.gguf --hybrid` です。ソースから試す場合は `bash macos/build_hybrid.sh` と `bash macos/bundle_llama.sh build/llama-stage` を実行してから、`PYTHONPATH=build/llama.cpp-b13743/gguf-py EDAMA_LLAMA_SERVER="$PWD/build/llama-stage/llama-server" .venv/bin/python -m edama_studio` で起動します。

##### コマンドライン

```bash
xcode-select --install  # 未導入の場合
git clone https://github.com/yebisu0529-ship-it/edama-studio.git
cd edama-studio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
edama-studio --preload rp-ternary --open-browser
```

- 厳密 3 値化 RP モデルは初回に約 12.2 GiB をダウンロードします。モデル、依存パッケージ、一時ファイルのため十分な空き容量が必要です。モデルのキャッシュ先は起動前に `HF_HOME` 環境変数で変更できます。
- Apple GPU と CPU はシステムメモリを共有します。モデル本体に加え、OS、コンテキスト、Engram、学習時の勾配などの余裕が必要です。必要量と速度はモデル・入力長・実行する機能で変わります。
- Mac でも「VRAM バジェット」または `--vram-budget-gib` に従って Expert の GPU 配置を決めます。「Expert は CPU」を選ぶと非 Expert 層は GPU のまま Expert を CPU に置けます。自動設定では MPS の推奨ワーキングセットから、このプロセスが既に確保した GPU メモリを引いた値を使います。指定値が推奨残量を超える場合も残量に制限し、推論用の余裕を確保します。これは配置の目安であり、実行中の GPU メモリ使用量を制限するものではありません。他のアプリとメモリを共有するため、実際の空き容量にも注意してください。CUDA Graph と CUDA 専用の高速カーネルは使用しません。
- GPU が使えない環境や macOS 13 以前では CPU が選択されます。`--cpu-only` を付けると、画面から後で読み込むモデルも含めて CPU のみで実行します。CPU 実行の速度と必要メモリは環境によって大きく変わります。
- LoRA 学習には MPS または CUDA が必要です。学習は別プロセスでモデルを読み込むため、推論モデルと同時に置くと共有メモリを多く使います。必要に応じて画面から推論モデルをアンロードしてから学習してください。MPS 利用時は VRAM の空き容量による事前検査は行いません。

##### Apple Neural Engine（実験的）

Apple Silicon の macOS 14.4 以降では、追加の依存パッケージを入れると Core ML による ANE 対応を選べます。

```bash
python -m pip install -e '.[ane]'
edama-studio --preload rp-ternary --ane --open-browser
```

画面から読み込む場合は「エンジン設定・OpenAI API」の「Apple Neural Engine を使用」を選びます。`--cpu-only` との併用はできません。API から読み込む場合は `POST /api/load` に `"use_ane": true` を指定します。

ANE 対応の対象は **MoE の共有 Expert** で、入力が 1 トークンの推論時に限ります。ルーテッド Expert、Mamba、Attention、複数トークンの入力処理は従来の CPU / MPS 経路で実行します。モデル読み込み時に層ごとの Core ML モデルを一時作成・コンパイルするため、追加のディスク容量と待ち時間が必要です。31B 厳密3値化モデルでは、23 層の一時モデルだけで約 0.9 GiB を使用しました。一時ファイルはアンロード時に削除します。モデルや Mac によっては転送やコンパイルのコストが速度向上を上回ります。

各層について Core ML の計算プランで 2 つの投影演算が ANE 優先と判定された場合だけ採用します。Core ML が実際の実行先を決めるため、プランは実機での ANE 使用を保証するものではありません。`/api/status` の `ane` には、プラン上の対象層数、現在互換な層数、Core ML 呼び出し回数、フォールバック回数、エラーを表示します。計算プランを取得できない場合は ANE を有効化しません。

FP16 演算のため、通常の BF16 経路とは生成結果が異なることがあります。学習時や、LoRA などで共有 Expert の投影が変更された層では、変更を無視しないよう元の PyTorch 経路へ戻します。Core ML 実行時にエラーや非有限値が発生した層も元の経路へ戻ります。

#### Windows（PowerShell）

通常の `uv pip install -e .` や `pip install -e .` では CPU 専用版の PyTorch が入ることがあるため、必ず CUDA 版（例 `cu128`）を明示指定してインストールします。

```powershell
git clone https://github.com/yebisu0529-ship-it/edama-studio.git
cd edama-studio
uv pip install --torch-backend=cu128 -e .
```

`pip` を使う場合は先に CUDA 版 PyTorch を入れます。

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Windows ネイティブでは Linux 専用の `kernels-community/causal-conv1d` および `mamba-ssm` ハブカーネルを自動でスキップし、PyTorch 参照実装へ安全にフォールバックします。同じ 8 GiB の条件で実モデルを動かし、8,024 トークンの入力でも `6.86 GiB` に収まることを確認しています。また x86_64 Windows 向けに静的 CRT リンク済みのネイティブ AVX2+FMA CPU-MoE DLL（`src/edama_studio/prebuilt/edama_cpu_moe_win_amd64.dll`、`rust-cdylib+avx2+fma+multithread`）を同梱しているため、Rust や C++ コンパイラを入れずにそのまま高速動作します。

- `EDAMA_CPU_MOE_BACKEND=pytorch` はフォールバックの計測用です。通常利用時は未設定（または `auto`）にしてください。`pytorch` を指定したまま CUDA / ROCm GPU で実行した場合も、CPU FP32 展開ではなく pinned PCIe 経由のアクティブ Expert GPU `bmm` へ委譲します。
- モデルを再ダウンロード・更新する場合は、`huggingface_hub >= 1.0` に同梱される `hf` コマンドを使います（Windows は `hf.exe`）。例として `hf download StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary --force-download` を実行します。
- `EngramEdit` の編集元パスは、ロードしたモデル（Hugging Face キャッシュ内のスナップショットを含む）に同梱された `adapters/edama-rp-engram` を自動検出します。
- `EngramEdit` の記憶 JSON は `{"edits": [{"system": "...", "prompt": "...", "answer": "..."}]}` だけでも実行できます。`eval_paraphrases` と `unrelated_controls` を省略すると、自動で `edits` と既定の一般知識コントロール 2 件を補完します。
- Gemini 4 Neon でのキャラ会話合成スクリプトも使う場合は `pip install -e ".[neon]"` を実行します。

#### 推論のオプション

[sora2005-dev さんの PR #1](https://github.com/yebisu0529-ship-it/edama-studio/pull/1) をもとに、GPU での Expert 計算、CUDA Graph による生成、INT4 変換結果の保存を追加しました。いずれも既定では無効です。使う機能の環境変数を起動前に設定します。

- `EDAMA_GPU_MOE_BACKEND=cuda` で GPU 上の 3 値・INT4・W4A8 の Expert をまとめて計算します。初回は同梱の CUDA ソースを `nvcc` と C++ コンパイラでビルドします。Windows では Visual Studio の C++ ビルドツールも使います。ビルドできない環境や対象外の入力では従来の計算を使います。`/api/status` の `hybrid_engine.gpu_backend` と `patched_gpu_layers` で選択された実装と対象層数を確認できます。丸めや加算順の違いで、同じプロンプトやシードでも標準版と文章が変わることがあります。
- `EDAMA_GPU_MOE_BACKEND=cuda` と `EDAMA_FAST_DECODE=1` を併用すると、対応するモデルで 1 トークンずつ生成する際に CUDA Graph を使います。初回はグラフの準備に時間と VRAM を使います。CPU に一部の層を置く構成にも対応しています。生成上限が 1 トークンの場合や Engram の記憶に対する Attention が有効な場合などは標準の生成処理を使います。
- `EDAMA_INT4_CACHE=1` で、BF16 の重みを読み込み中に INT4 に変換したときだけ、その結果をユーザー別のキャッシュに保存します。小説版 31B では 1 モデルあたり約 18 GiB の空き領域に加え、保存時に 2 GiB の余裕が必要です。保存先は通常 `~/.cache/edama-studio/int4-cache/` です。Linux で `XDG_CACHE_HOME` が絶対パスならその下の `edama-studio/int4-cache/` に置きます。重みの変更やキャッシュの破損を検出すると元のモデルを読み直します。配布済みの 3 値版・W4A8 版・GGUF 版には使いません。

設定を外して再起動すると標準の動作に戻ります。キャッシュのファイルは残ります。

### 2. 起動

8 GiB GPU で厳密 3 値化モデルを自動プリロードしてブラウザを開く例です。

```bash
edama-studio --preload rp-ternary --vram-budget-gib 7.3 --open-browser
```

起動後にブラウザで `http://127.0.0.1:7860` を開きます。OpenAI 互換 API のベース URL は `http://127.0.0.1:7860/v1` です。

- 複数 GPU 環境では `--gpu <番号>` で **必ず単一 GPU** を指定します（マルチ GPU 分散は使用しません）。
- GPU を使わず確認したい場合は `--cpu-only` を指定します。
- ネイティブ CPU-MoE バックエンドを明示切替したい場合は環境変数 `EDAMA_CPU_MOE_BACKEND=cpp|rust|pytorch` を指定します。

### 3. SillyTavern / OpenAI Python SDK からの接続

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="EMPTY")
stream = client.chat.completions.create(
    model="edama-studio",
    stream=True,
    messages=[
        {"role": "system", "content": "あなたは自由な設定のオリジナルキャラクターです。"},
        {"role": "user", "content": "雨の夜ですね。少しお話ししませんか？"},
    ],
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

---

## 対応モデル（Hugging Face `StudioYebisu-ship-it`）

| モデル | リポジトリ | 形式 | Edama Studio 内蔵エンジン |
| --- | --- | --- | --- |
| ロールプレイ 厳密3値化（推奨） | [`edama-petit-0.1-31b-a3b-roleplay-ja-ternary`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary) | `Q2_0 {-1,0,+1}` (12.2 GiB) | 対応（Engram + Looped LoRA） |
| ロールプレイ `W4A8` | [`edama-petit-0.1-31b-a3b-roleplay-ja-w4a8`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-w4a8) | Group-64 INT4 × FP8/INT8 (19.0 GiB) | 対応（Engram + Looped LoRA） |
| ロールプレイ BF16 + キット | [`edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja) | BF16 (59.6 GiB) | 対応（低VRAM時は自動INT4化） |
| 日本語小説 BF16 | [`edama-petit-0.1-31b-a3b-novel-ja`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja) | BF16 (58.3 GiB) | 対応（低VRAM時は自動INT4化） |
| ロールプレイ GGUF バンドル | [`edama-petit-0.1-31b-a3b-roleplay-ja-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-gguf) | `TQ2_0`/`MXFP4_MOE`/`Q4_0`/`Q8_0` | Mac 内蔵 / 外部 `llama.cpp` 対応 |
| 日本語小説 GGUF `Q8_0` | [`edama-petit-0.1-31b-a3b-novel-ja-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-gguf) | `Q8_0` (30.9 GiB) | Mac 内蔵 / 外部 `llama.cpp` 対応 |
| ロールプレイ 厳密3値化（低拒否版 v1） | [`edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated) | `Q2_0 {-1,0,+1}` (12.2 GiB) | 対応（Engram + Looped LoRA） |
| ロールプレイ BF16 + キット（Uncensored v2） | [`edama-petit-0.1-31b-a3b-roleplay-ja-abliterated`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-abliterated) | BF16 (59.6 GiB) | 対応（再較正済み Engram + キット） |
| 日本語小説 BF16（Uncensored v2） | [`edama-petit-0.1-31b-a3b-novel-ja-abliterated`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated) | BF16 (58.3 GiB) | 対応（低VRAM時は自動INT4化） |
| ロールプレイ GGUF（Uncensored v2 / v1） | [`edama-petit-0.1-31b-a3b-roleplay-ja-abliterated-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-abliterated-gguf) | `MXFP4_MOE` (16.39 GiB) / `Q8_0` (30.92 GiB) / `TQ2_0` (9.55 GiB) | Mac 内蔵 / 外部 `llama.cpp` 対応 |
| 日本語小説 GGUF（Uncensored v2） | [`edama-petit-0.1-31b-a3b-novel-ja-abliterated-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated-gguf) | `MXFP4_MOE` (16.39 GiB) / `Q8_0` (30.92 GiB) | Mac 内蔵 / 外部 `llama.cpp` 対応 |

---

## ディレクトリ構成

- `csrc/edama_cpu_moe.cpp` は常駐 C++17 スレッドプール + AVX2/FMA 対応の CPU-MoE カーネルです（Linux / WSL2 / macOS / Colab 向け。PyTorch の OpenMP ランタイムとの競合を避けるため `-fopenmp` は使わず `-pthread` を使用）。
- `rust_cpu_moe/` は同じ計算を行う Rust `cdylib` カーネルです（外部クレート依存ゼロ、Rust 1.86 以降、AVX2 必須）。同梱の Windows 用 DLL はこのソースからビルドしています。
- `src/edama_studio/` はハイブリッドパッチ (`cpu_moe.py`)、ランタイム状態管理 (`runtime.py`)、ストリーミング生成 (`generation.py`)、長文コンテキスト圧縮 (`compaction.py`)、Hybrid KV + Mamba-2 + Engram キャッシュ (`kv_cache.py`)、ゼロ依存 HTTP/SSE サーバー (`server.py`)、および Warm-Paper UI (`static/`) を収めています。
- `src/edama_ft/` は `EdamaEngramSidecar`、`EngramEdit`、`Looped LoRA`、3 値化 / W4A8 / INT4 ローダーと共通の Expert 計算 (`routed_experts.py`)、キャラクターデータセット変換のランタイム群です。
- `AI_AGENT_HOWTO_JA.md` と `CHARACTER_GUIDE_JA.md` はオリジナルキャラクター作成ガイド、`examples/` はサンプルデータです。

---

## テスト

```bash
pip install -e ".[dev]"
CUDA_VISIBLE_DEVICES=-1 pytest tests/                                               # CPU だけで動く試験
CUDA_VISIBLE_DEVICES=0 pytest tests/test_routed_experts.py tests/test_loaders.py   # GPU を使う試験
```

GPU 用の追加テストは `CUDA_VISIBLE_DEVICES=0 pytest tests/test_cuda_moe.py tests/test_fast_decode_and_hotswap.py` で実行します。CUDA カーネルの検証には対象 GPU に対応した `nvcc` が必要です。キャッシュの生成・再利用・破損時の動作は `pytest tests/test_int4_cache.py` で検証できます。

---

## ライセンス

Apache-2.0（[LICENSE](LICENSE)）。ベースモデル `third-intelligence/edama-petit-0.1-31b-a3b` のライセンス（Apache-2.0）に準拠しています。本リポジトリには学習データセットやモデル重みは含みません。
