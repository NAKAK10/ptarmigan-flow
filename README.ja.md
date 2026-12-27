<div align="center">
  <img src="https://github.com/user-attachments/assets/2d14cfd0-ec79-4b31-b634-e7c995528726" alt="ptarmigan flow banner" width="800">
</div>

# ptarmigan-flow

macOS向けの Push-to-talk 文字起こしデーモンです。
グローバルホットキーを押している間だけ録音し、離したら Moonshine で文字起こししてアクティブアプリへ貼り付けます。
音声認識には公式リポジトリの Moonshine を利用しています: https://github.com/moonshine-ai/moonshine

[English](./README.md)

日本語向け Haas Q8_0 は speech.cpp を使う追加バックエンドです。Apple Silicon
（Rosetta で動作するアプリも含む）では、設定画面の Haas カードの
**Install speech.cpp** / **Retry** から固定バージョン 0.20.0 を導入できます。
手動での speech.cpp >=0.20.0 の導入も引き続き利用でき、Intel Mac では互換性のある
ソースビルドが必要です。GGUF モデルのダウンロードは別途行います。
[設定手順と制限](docs/haas.md)を確認し、設定画面または `pflow list model` から
明示的に選択してください。現在のモデルや言語は自動では変更されません。

詳細な運用メモ、トラブルシュート、完全なコマンド/設定リファレンスは [README.llm.md](./README.llm.md) を参照してください。

## For LLM Agents
インストールガイドを取得して、それに従ってください:

```bash
curl -s https://raw.githubusercontent.com/NAKAK10/ptarmigan-flow/main/README.llm.md
```

## クイックスタート
```bash
brew install ptarmigan-flow
ptarmigan-flow doctor
ptarmigan-flow check-permissions --request
ptarmigan-flow run
```
`pflow` は短縮エイリアスなので、`pflow doctor` / `pflow run` も同じように使えます。

録音開始音は既定でオフです。macOS の **設定 → 録音開始音** でオンにでき、**録音開始音の音量** で
0〜100%（既定 40%）に調整できます。`pflow config audio` で両方を対話的に設定できます。
`pflow config audio --recording-start-sound-volume 0.65` を実行すると音量を 65% に設定できます。
変更後は音声入力を再起動してください。

録音中に音楽再生の音質が落ちる場合（Bluetoothヘッドセット利用時など）は、
`audio.input_device` を未設定のまま `audio.input_device_policy = "playback_friendly"` を使ってください。

## Mac アプリのダウンロード
GitHub Releases から利用中の Mac 向けの署名・公証済みビルドをダウンロードできます。

- Apple Silicon: https://github.com/NAKAK10/ptarmigan-flow/releases/latest/download/PtarmiganFlow-macos-arm64.zip
- Intel: https://github.com/NAKAK10/ptarmigan-flow/releases/latest/download/PtarmiganFlow-macos-x86_64.zip

Intel 向けビルドは、固定している `moonshine-voice==0.0.49` に合わせて
`moonshine-ai/moonshine` をチェックアウトし、Moonshine を source-build したうえで
公式の `onnxruntime-osx-x86_64` バイナリを同梱します。リリース workflow はその後で
ネイティブライブラリのアーキテクチャを検証します。

`PtarmiganFlow-macos-arm64.zip` または `PtarmiganFlow-macos-x86_64.zip` を展開し、`PtarmiganFlow.app` をアプリケーションフォルダへ移動して開いてください。セットアップ画面からマイク、アクセシビリティ、入力監視の権限状態を確認できます。

アプリの更新は、メニューバーの `Pt` メニューから **アップデートを確認…** を選びます。起動直後にも 1 回だけ確認し、新しいリリースがあればメニューに **vX.Y.Z に更新…** が表示されます。更新時は Mac に合ったリリースをダウンロードし、コード署名・Gatekeeper・Team ID・Bundle ID・バージョンを検証してからアプリを置き換えて再起動します。署名が同じため権限はそのまま引き継がれます。アプリ自身を置き換えられない場合（書き込みできない場所にある、ローカルの開発ビルドなど）は、代わりにリリースページを開きます。

Pages と Apple 署名 secret を含むメンテナー向け配布準備は [docs/release-prep.md](docs/release-prep.md) にまとめています。

### System Settings では「ON」なのにアプリが「未許可」と言う場合

これは **ローカルビルド／未署名（ad-hoc 署名）のアプリだけ**で起きます。上記の署名・公証済みリリースビルドでは発生しません。

macOS はアクセシビリティ・入力監視の許可をアプリのコード署名に紐づけます。ad-hoc 署名のビルドは安定した識別子を持たないため、**リビルドのたびに変わるハッシュ（`cdhash`）**で照合されます。リビルド後も System Settings には「ON」と表示されますが、その許可は前のビルドに紐づいているため、新しいバイナリは実際には信頼されず、セットアップ画面はアクセシビリティ／入力監視のステップで止まります。

現在のビルドに対して許可をやり直してください:

```bash
tccutil reset Accessibility com.ptarmiganflow.app
tccutil reset ListenEvent com.ptarmiganflow.app
```

その後アプリを再起動し、**システム設定 → プライバシーとセキュリティ → アクセシビリティ／入力監視**で改めて許可します（一覧の項目を「−」で削除してから再追加すると確実）。これでオンボーディングが許可を検出して自動で進みます。安定した署名 ID で署名しない限り、リビルドのたびにこの作業が必要です。

## 利用サンプル動画

https://github.com/user-attachments/assets/f763be1b-54af-4342-886d-016837be7884

## コマンド一覧
### 主要コマンド
| コマンド | 説明 |
| --- | --- |
| `ptarmigan-flow init` | 現在値をデフォルトとして `config.toml` を対話的に編集します。 |
| `ptarmigan-flow run` | バックグラウンドデーモンを起動します。 |
| `ptarmigan-flow update` | Homebrew 版を更新し、導入済みなら launchd エージェントも更新します。 |
| `ptarmigan-flow install-launch-agent` | 初回セットアップ用: launchd エージェントをインストールします。 |
| `ptarmigan-flow restart-launch-agent` | 新しく許可した macOS 権限を反映するために launchd エージェントを再起動します。 |

コマンドの全一覧とオプション:
- `ptarmigan-flow --help`
- `ptarmigan-flow <command> --help`

## インストール（Homebrew）
### 最短（推奨）
```bash
brew install ptarmigan-flow
```

### 任意ヘルパー（旧名移行 + リトライ付き）
```bash
./scripts/install_brew.sh
```

### インストール失敗時の対処
`brew install ptarmigan-flow` が次のようなエラーで失敗する場合:
`Broken Python installation, platform.mac_ver() returned an empty value`

Formula は `/usr/local/opt/python@3.11` を検証し、利用可能なら
`/opt/homebrew/opt/python@3.11` に自動フォールバックします。
両方とも不健全な場合は、次で復旧して再実行してください:

```bash
brew reinstall python@3.11
./scripts/install_brew.sh
```

同じエラーが続く場合、tap 側に古い Formula が残っている可能性があります。
tap を更新してから再インストールしてください:

```bash
brew untap nakak10/ptarmigan-flow
brew tap nakak10/ptarmigan-flow https://github.com/NAKAK10/ptarmigan-flow
brew update
brew reinstall ptarmigan-flow
```

更新・削除:
```bash
pflow update
brew uninstall ptarmigan-flow
```
`pflow update` は内部で `brew upgrade ptarmigan-flow` を実行し、導入済みの launchd エージェントも更新します。

## モデルと言語の選択
`pflow list model` で検証済み STT プリセットを選択できます。公開されている Hugging Face Hub の ASR モデルを検索する場合は次を使います。

```bash
pflow list model --hub-search whisper --backend mlx --limit 20
```

Hub 検索結果には `unverified Hub result`（未検証）と表示され、設定値は従来通り `stt.model = "<backend>:<repo_id>"` 形式で保存されます。`HF_TOKEN` は任意で、rate limit 対策やアカウントで閲覧可能なモデルへのアクセスが必要な場合だけ使われます。

`pflow config language` または `pflow init` では、説明付きで `en`、`ja`、`zh`、custom を選択できます。

### TinyASR

[TinyASR](https://github.com/dkaraush/tinyasr) は 75 言語に対応した INT4 量子化の小型音声認識です（モデル 1 つあたり約 30〜39 MB）。モデル指定に言語コードを 1 つ使い、`stt.model = "tinyasr:ja"` のように設定します。文字起こしは録音終了後にまとめて行います（録音中の逐次表示には未対応）。

Mac アプリでは **設定** で **言語**（英語・日本語・中国語）を選ぶと、TinyASR カードがその言語のモデルに切り替わります。**ダウンロード** を押し、完了後に選択して保存します。TinyASR を選択中に言語を変えると選択も一緒に移りますが、新しいモデルを自動でダウンロードすることはありません。初回のダウンロードでは、ライブラリのビルドとモデルの取得をまとめて行います。Xcode Command Line Tools と [Rust](https://rustup.rs) 1.85 以上が必要で、足りないものはカードに表示されます。CLI では次のとおりです。

```bash
pflow config language                     # TinyASR を選択中なら、モデルも言語に合わせて変わる
pflow download-model --model tinyasr:ja   # 同じビルドと取得（git・C ツールチェーン・Rust が必要）
pflow list model                          # 設定中の言語の TinyASR が一覧に出る
```

ほかの言語は `config.toml` に `stt.model = "tinyasr:ko"` のように直接指定できます。英語には上流の `en-ru-uk` モデルを使います。

ライブラリのビルド結果とモデルは `~/.cache/ptarmigan-flow/tinyasr` に置かれます（`PTARMIGAN_TINYASR_HOME` で変更可）。上流の版は固定しており、モデルファイルはその版と照合して検証します。`PTARMIGAN_TINYASR_REF` で別の版を、`PTARMIGAN_TINYASR_LIB` でビルド済みライブラリを指定できます。

**ライセンス:** TinyASR（モデルファイルを含む）は **GPL-3.0-or-later** です。このリポジトリにはコミットせず、Mac アプリにも同梱しません。各自がビルド・取得して使います。

## オプションの AI テキスト補正

**設定 → LLM補正** または `pflow config text` から有効にできます。Ollama と LM Studio に加え、
Codex、Claude Code、OpenCode の CLI を選択できます。OpenCode 1.19.0 には、
OpenCode に保存済みのプロバイダー API キーと `provider/model` 形式のモデル名が必要です。
CLI は文字起こしや用語集の内容をクラウドサービスに送信する場合があります。
[CLI の設定手順](README.llm.md#agent-cli-correction)を参照してください。

**読みやすく整形（改行・段落）**（`[text.llm_correction] readable_format = "off" | "email" | "chat"`）を設定すると、
LLM が改行を入れて整えます。`"email"`（メール向け）は冒頭の挨拶を独立した行にし段落を空行で区切り、
`"chat"`（チャット向け）は1文ごとに改行して話題が変わるところだけ空行を入れます。
従来の `true`/`false` も使えます（`true` は `"email"` 扱い）。LLM 補正が実際に走るときだけ効きます。改行を含む結果は、
チャットで途中送信されないよう `direct_typing` でもクリップボード経由で（内容を置き換えて）貼り付けます。
`max_input_chars`（既定 500 文字）を超えた部分は整形されません。

### LLM 補正の用語集
LLM 補正で優先する表記（`[text.llm_correction].glossary`）を CLI から管理できます。

```bash
pflow glossary list                  # 登録済み用語を表示
pflow glossary add issue PR          # 用語を追加（重複はスキップ）
pflow glossary remove PR             # 用語を削除
```
