# トラブルシューティング

[READMEへ戻る](../README.md)

## 最初に確認する

MCPから `server_status` を呼び出します。ターミナルでは設定状態を確認できます。

```bash
uv run scripts/setup_wizard.py --status
```

ログ:

- MCPツール: `get_debug_logs`
- ファイル: `data/zotero-rag.log`
- 要約バッチ報告: `data/quality/maintenance-summary-report.json`
- Citation Graph: `data/citation-graph.stdout.log`、`data/citation-graph.stderr.log`
- Citation Graph OAuth: `data/citation-graph-remote.stdout.log`、`data/citation-graph-remote.stderr.log`

## よくある問題

DB監査が不合格の場合は、管理画面上部の「直近のDB監査」と、失敗した実行履歴の理由・ログを
確認してください。DB監査では、文書構造の更新漏れ・本文との参照不整合・全文索引の欠落を、
修復前検査とバックアップ後に対象限定で自動修復し、同じ監査を再実行します。修復は1回までです。
文書構造・ライブラリ差分更新の後にもDB監査を実行します。
原本欠落、本文抽出不足、取込途中、有料OCR待ちは自動承認せず、必要な対応を表示します。

クイック実行は、未取得・空の添付を保留し、取得済みの資料から更新します。
ログに「同期待ち」と対象資料が表示されたら、自動同期・ダウンロード完了後に再実行してください。
保留資料が残る間は全DB監査に合格しません。同期後も取得できない場合は、Zoteroで添付を開き、
同期エラーと保存場所を確認してください。
「更新状況を確認」は読み取り専用で、修復や監査再実行ではありません。

| 症状 | 対応 |
|---|---|
| ChromaDBが見つからない | `CHROMA_DIR`を確認し、ライブラリ更新を実行 |
| コレクションが空 | 初回インデックスを実行 |
| 埋め込みモデルエラー | ウィザードをオンラインで再実行してモデルを取得。`EMB_MODEL`が別マシンの絶対パスなら削除して再実行 |
| 更新後の検索結果が古い | MCPの `force_reload_index` を実行 |
| S2の429 | 時間を置いてCitation更新を再実行。必要ならAPIキーを設定 |
| LLM処理が停止する | APIキー/CLIログインと送信ポリシーを確認 |
| ローカルCitation Graphを開けない | `manage_citation_graph_service.py status`で`local_launch_agent`と`local_graph`を確認 |
| 外部Citation Graphを開けない | `local_oauth_proxy`、`public_oauth_proxy`、`tailscale funnel status`を確認 |
| Googleログイン後に403 | ログインした確認済みメールが`REMOTE_MCP_ALLOWED_GOOGLE_EMAILS`に含まれるか確認 |
| Googleからredirect URIエラー | `CITATION_GRAPH_PUBLIC_URL/auth/callback`をGoogle Cloud Consoleへ完全一致で登録 |
| 管理画面が「別のjobを実行中」と表示 | `/admin/`の実行中stepを確認し、完了を待つ。必要時だけ停止ボタンと確認画面で停止 |
| 更新状況が「再確認待ち」 | 書込みjob後の読み取り専用確認が待機または実行中。実行履歴を確認し、他jobがなければ完了を待つ |
| 更新状況が「期限切れ」 | 定期確認Agentと直近jobを確認する。`manage_citation_graph_service.py status`で`update_check_launch_agent=loaded`を確認し、必要なら画面から即時確認 |
| 管理jobが`interrupted` | OS再起動等でrunnerが失われた。ログ末尾とDB状態を確認してから同じ処理を再実行 |

Citation Graphの常駐状態と再起動:

```bash
uv run python scripts/manage_citation_graph_service.py status
uv run python scripts/manage_citation_graph_service.py restart
tailscale funnel status
```

LaunchAgentが未登録なら、7234・7244番を使う手動プロセスを終了してから`install`します。plistへ秘密値は
保存されないため、OAuth設定はGit管理外の`.env`を確認します。

ブラウザ管理jobの記録とログは`data/admin_jobs/`です。画面に出ない詳細を確認するときも、実行中PIDを
手作業でkillする前に管理画面の停止を使ってください。停止APIはrunner本人と確認できないPIDを拒否します。

## 日本語PDFの文字が崩れる

フォント復号に失敗したページだけは、Tesseractを追加すると改善する場合があります。
画像だけのPDF全体を処理する主OCRではありません。

Customで`Setup.command`を実行すると、Tesseract本体と日本語言語データを検出し、
不足していればHomebrewからインストールするか確認します。手動で導入する場合:

```bash
# macOS
brew install tesseract tesseract-lang

```

索引品質の確認:

```bash
uv run src/index_from_zotero.py --check-quality --progress
```

高品質パーサーで再処理:

```bash
uv run src/index_from_zotero.py --reparse-corrupted --progress
```

## 更新を途中で止めた

ライブラリ更新はロックとmanifest、Citation更新はDBステータスを使って再開できます。通常の統合commandをもう一度実行してください。

## それでも解決しない

`server_status`、最新ログ、実行したコマンド、エラーメッセージを添えてIssueを作成してください。秘密値や本文データは含めないでください。
## DB監査に時間がかかる場合

管理画面には、Zotero照合、PDF原本照合、索引の整合性検査、検索公開のどこを処理しているか表示されます。PDF原本照合は、PDFの内容が前回の計測と同じ場合にページごとの計測結果を再利用します。初回やPDFを差し替えた後は文字層を読み直します。すべてのPDFを読み直したい場合は、`uv run python scripts/run_db_audit.py --full-source-check` を使います。

## 管理画面でDB監査が失敗した場合

実行履歴の失敗したジョブに、失敗理由と必要な作業が表示されます。「実行ログを見る」で詳細を確認できます。
本文の欠落が表示されたら、対象資料の取込状態を確認してください。OCR待ちの場合はMistral OCRの
送信を行い、完了後に通常のライブラリ更新またはクイック実行を行ってください。送信済み結果の確認・回収と品質合格分の取込は通常更新でも行います。この回収は新しいOCR送信を行いません。
新規送信とAPI失敗分の再送信は有料のため、別途Mistral OCRを選んで課金に同意してください。
管理画面ではBatchの成功・失敗件数、回収済み結果の取込待ちを確認できます。本文欠落などが残る未解決の資料は監査通過資料の部分公開から除外され、全体監査は未合格のまま残ります。

外部OCR済みPDFを取り込み、監査・検索公開まで完了した場合、再送は不要です。解決済みの案内や対応不要のBatchカードは、処理状況・メンテナンス画面に常時表示しません。過去の結果の記録は保持します。未解決の問題・取込待ち・実行中のBatchは引き続き表示します。タグを付けただけで取込や監査が終わっていない場合は、解決済みにはなりません。
旧履歴では資料名が記録されておらず、件数だけ表示される場合があります。
## 更新中の検索

検索用の保存コピーがある場合、ライブラリ更新中も更新前の資料を検索できます。
管理画面の「検索用の添付」に、検索対象の件数と保存時刻を表示します。
全DB監査が不合格でも、個別監査を通過した資料だけを部分公開できる場合があります。
「検索用の添付」に部分公開と表示し、不合格資料やOCR待ちは検索対象から除外します。
全体不整合がある場合は部分公開せず、検索は以前の保存コピーを使い続けます。
全DB監査に合格すると全資料を含む検索世代へ切り替わります。

初回の索引構築や、まだ検索用コピーがない場合は、検証済み索引ができるまで検索できません。

### 管理記録と本文索引の添付が一致しない

監査結果の対象資料名・添付IDと理由を確認してください。「OCR待ちのため本文は未索引」と
表示される場合は、原本の取得記録があり、本文抽出は保留されている状態です。
有料OCRを利用する場合は明示的な同意が必要です。外部でOCR済みなら、Zoteroの添付を
文字層付きPDFに置き換え、`ocr-complete`を付けてライブラリ差分更新・DB監査を実行します。
別の場所へ保存しただけの場合や同期中の場合は、Zoteroが参照する添付への反映を待ってください。
OCR待ち以外の不一致は取込ログと原本を調査し、管理記録や本文を削除して合格にしないでください。
未OCR資料が残っていても、監査通過した資料は階層要約単独で処理できます。
既存監査が古い場合は「DB監査」を実行してから要約を選択してください。
