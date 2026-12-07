# Tasks

## 2026-12-07 階層要約とDB監査・検索公開の差分処理

- 階層要約索引では本文と埋め込み設定が一致するベクトルを再利用し、欠落・変更だけを計算する。メタデータのみの変更はベクトルを保持し、照合範囲の不要行を削除する。埋め込み設定の記録が付いていない既存行は、次回の対象照合時に一度だけ再計算する。
- 原本監査では対象Chroma索引から本文と照合に必要な項目を一度に読み、メタデータが欠けた行も検査に残す。公開済み世代での独立計測は28.08秒（PDF 517件、514件の計測値を再利用、3件を再計測、照合エラー0）。
- 監査直後の公開は同じ書込みロックの下で行い、公開用の全件指紋の再計算を省く。単独公開時の指紋検証、外部監査報告の検証、公開コピーのネイティブ検索確認は維持。
- 通常テスト2,296件合格、7件skip、10件対象外。coverage予算、compileall、fatal Ruff、CLI importが合格。
- Herdr w1:t1R / w1:p10（全テスト）・w1:p1Z（実DB全監査・公開）。有料OCR・LLMは実行していない。

## 2026-12-07 DB監査で同一PDFのページ計測を再利用

- 通常のDB監査でPDFの全バイトをSHA256照合し、同じPDF・計測コード・PyMuPDF版の場合だけ、前回の原本報告に保存したページ文字数を再利用する。索引との照合と全体の整合性検査は毎回実行。変更/未計測/読取不能のPDFは再検査し、計測中の差替えは失敗として扱う。対象限定の監査はこのキャッシュに載せない。明示的な再計測は `--full-source-check`。
- 工程別に状態と所要時間を記録。全監査が合格しても、検索公開中は完了扱いにしない。公開に失敗した場合はその段階を表示する。
- 回帰検証では、原本が同一でも索引側のページが欠落すると不合格になること、同じサイズとmtimeでもPDFの内容が変われば再計測することを確認。
- Herdr w1:t1Q / w1:p1X・w1:p1Y。実資料比較は公開済み世代を参照し、監査レポートの出力先を分離。

## 2026-12-05 階層要約の索引化後に検索用DBを公開

- 本文監査時の先行公開を保ち、管理画面とメンテナンスウィジェットの要約工程が索引化成功後に検索用DBを更新する。要約単独の実行でも適用。
- 要約工程は書込みロックを解放してから公開を起動し、同じ監査証明を公開側の排他下で再検証する。部分監査では既存の許可集合に限定。生成・索引化失敗やdry-runでは公開しない。
- 要約工程・通常/部分公開・管理画面・ウィジェットの関連検証88件合格、1件skip。Herdr w1:t1P / w1:p1W。

## 2026-11-21 解決済みBatchを通常画面から非表示

- 解決済み説明への置換だけでは通常画面に案内が残ったため、処理状況/メンテナンス共通rendererのresolved_issues描画を廃止。回収済み・未解決なし・採用待ちなしのBatchカードも非表示にした。実行中/未解決/採用待ちは表示を維持。
- raw履歴・APIのresolved_issues・監査判定・課金guardは変更しない。静的assetはno-storeのFileResponseで配信されるため、画面再読込で反映。サービス再起動/DB処理/有料処理は実行しない。
- Node DOMで案内文/不要カードの不在、採用待ち/実行中/未解決の表示維持、既存の工程選択/同意/旧server警告を検証して合格。文書参照検査7件、diff検査合格。JS/文書のみの変更につきPython全体/slowのローカル再実行は不要。
- Herdr w1:t1N / w1:p1Vでpush後CIを確認する。実ブラウザ目視は未実施。

## 2026-11-21 解決済みBatch失敗の警告表示を修正

- 過去のAPI失敗が、その後の取込・監査・公開と無関係に有料再送の警告として残っていた。管理APIは未解決issuesとresolved_issuesを分離し、Batch件数・reports・paid retryのreview guardは変更しない。旧frontendも次回pollで解決済み警告が消える。
- 解決判定は、監査済み公開世代（全件/合格部分集合）に当該添付とocr-complete policyが存在し、現在と公開側の保存原本署名/mtime/size/pipelineが一致、現ファイルstatも一致する場合だけ。タグ単独、未公開取込、初期未監査copy、原本変更/欠落/不明な記録は警告を保持する。status pollでPDF全体hash・native DB・外部APIを呼ばない。
- 解決済みは中立色のBatch履歴と「取込・監査済み、再送不要」に表示し、成功/失敗件数は履歴と明記。全体gate合格でもindexed_gate合格のためdetailが「全体は未合格」になる条件も修正し、監査completedの案内は警告色にしない。
- 関連46passed、全体2,281passed/7skip/10deselected（116.05秒）、coverage予算・compileall・fatal Ruff・src.cli import合格。Nodeの実DOMハーネスで未解決/解決済み両表示、再送案内抑止、合格/未合格表示を検証。監査や取込・課金ロジックは変更せず、slow再実行は不要。
- 実状態のBatch未解決0・解決済み履歴1を確認し、raw BatchのSHA256不変を確認。管理画面サービスを再起動、local/public health正常、実行中の利用者階層要約は同一PIDで継続。本文・vector・監査合格証明の書換えや有料処理の追加実行なし。
- Herdr w1:t1N / w1:p1V。ログはdata/quality/batch-status-ui-20261121/。実ブラウザ目視は未実施、画面の分岐はNode DOMで検証。利用者には画面の再読込を案内する。

## 2026-11-21 PDF差替え後の全DB監査・検索公開を完了

- 読取不能だった資料は新しい書誌/添付として再登録されていた。208頁の正常PDFと本文/表紙を確認し、新添付だけ855chunkをローカル取込、構造/本文metadataを同期した。新たな除外タグや原本の書換え、有料OCR/LLM実行はない。
- 対象限定更新では削除済み旧添付のmanifest記録が残るため、通常の全体差分更新でstale1件を整理。他資料はPDF502/HTML44/EPUB219・note48をskip、再抽出/再埋め込みなし。Zotero required/manifest765/765一致、未索引0。
- 修復後の全DB監査がexit0。全740資料のgate合格、failed/global failures0。全原本照合は本文欠落・孤立本文・dangling・検索不能・原本読取不能すべて0。既存監査基準は維持。
- 全体公開世代20261120T185831Z-c51c96cdを公開。765添付、本文724,225・要約9,320行、audit_passed=true/partial=false。前回修復資料14,902行と今回855行が検索コピーに存在することも確認。対象以外732,690行のID/本文SHA256一致（全vectorのbitwise比較は未実施）。
- 管理画面向け状態はgate passed、監査completed、索引残り0/新規0/OCR待ち0/要確認0、writer lockなし。公開処理がサービスを再起動しMCP/Graph local/public health正常。実ブラウザ目視は未実施。
- 監査済み現世代をbackup・SQLite/native検索/reopen検証し、復旧用1世代だけ保持。今回と前回の取込前backupを検証後に整理、空き約86GiB。検索世代は既存管理処理がcurrent/previousだけ保持。一次証拠はdata/quality/mekong-replacement-20261121/。
- runtimeコード変更なし。前回0016409のFTS修正を使用。今回の検証は実DBの全監査、公開コピー/backupのnative検証、既存ID/本文照合、管理状態/health、文書参照検査。Herdr w1:t1M / w1:p1S・w1:p1T。

## 2026-11-20 外部OCR済みPDFの取込復旧とFTS更新の高速化

- 外部OCR置換済み1資料で、白紙画像17/480頁がscan残率上限に掛かり、本文0件のまま再OCR待ちになっていた。短文/白紙ページと本文サンプルを紙面照合し、PDF SHA256を固定、Zotero Local APIの既存認可とversion条件でocr-completeを付与。原本は変更せず対象1添付だけforce-reparseし、14,902chunkを登録した。有料OCR/LLMの新規実行なし。
- 実行中だった利用者の要約/Citation更新の正常終了を待って、全世代backupを作成・SQLite/native検索・reopenを検証。取込中の遅さをsampleで診断し、FTS5のUNINDEXED IDに対する1IDごとの全件走査を特定。今回のwriterだけを通常割込みで終了し、無改変backupから排他下でcold restore・再検証してから修正版で再開した。完了済み利用者ジョブの結果は保持。
- FTS upsertの削除を最大900 IDずつのIN句へ変更。置換/重複除去/無関係行保持/単一transactionを維持し、挿入失敗時のrollbackを検証。2,048既存行・32 IDのfixtureでVM実行量約1,113,000→44,000。旧実装で回帰テストが失敗することも確認。修正版の実取込は443.7秒で完了した（fixture以外の厳密な同条件速度比較ではない）。
- 初回原本再照合で対象の見出し参照10,685件の同期漏れを検出。既存のbounded derived repairで事前検査・backup後、当該1資料の構造/本文metadataだけを同期。再抽出・再埋め込みなし。修復後の全索引原本照合は本文欠落/孤立本文/dangling/検索不能/原本読取不能すべて0で合格。native検索・reopenも合格。
- 本文723,370・要約9,320行。対象以外717,788行のID/本文SHA256は修復前後で一致。全vectorのbitwise比較は未実施。更新確認は残り索引1・新規1・OCR待ち0・要確認0。
- 全DB監査は、途中で同期された別の未索引1添付でZotero照合が停止。実ファイルはPDFヘッダ/obj無しでMuPDF読取不能、記録MD5と現物は一致。原本やタグは変更せず、当該添付だけの一時除外か正しい原本への差替えか利用者確認待ち。検索用公開世代は更新していない。全DB合格・検索反映済みとは扱わない。
- 全体2,259passed/7skip/10deselected（83.19秒）、slow5passed（393.78秒）、関連38passed。coverage予算・compileall・fatal Ruff・src.cli import・diff検査合格。監査基準/予算は緩和していない。
- 検証済み取込前backup1世代を保持し、旧世代・途中コピー・今回のderived repair用一時backupを検証後に整理。空き約87GiB。一次証拠はdata/quality/handbook-repair-20261120/。Herdr w1:t1M / w1:p1S・w1:p1T。MCP/Graph再起動後のlocal/public health正常。実ブラウザの目視確認は未実施。

## 2026-11-19 OCR結果回収と部分監査の復旧

- 未完了の主因は既存Mistral Batchの結果未回収。通常更新・両シェル入口で既送信結果だけを回収し、品質合格分をローカル設定で採用する。照会障害時は通常更新を継続し、書込み障害は停止。別データplaneの誤採用とjob入替えを拒否する。
- 品質不合格・非一時エラーの添付を次の新規Batchへ再混入させない永続review guardを追加。同一親の添付も個別に除外し、明示した再審査だけ解除する。管理画面でAPI失敗・品質不合格・採用待ちと全体/部分監査を区別する。監査基準・coverage予算は緩和していない。
- 既存結果2資料中1資料を採用して本文1,654chunk追加。残る1資料は提供側HTTP504で出力なし、新しい有料再送は未承認のため保留。全原本監査はその1資料463頁欠落で不合格を維持し、737資料/762添付を部分公開。更新残り1件、要確認0件。新規有料OCR・LLM実行なし。
- 全体2,253passed/7skip/10deselected、slow5passed、coverage予算・静的検査合格。DOMハーネスをNode環境で別途実行して合格。既存715,498行のID/本文署名一致、新規対象だけ増加を確認（全vectorのbitwise比較は未実施）。native検索・close/reopen検証済み。
- push後CIはテスト合格後に既存update_citationsの未到達予算で失敗（CIはcorpusも除外）。資格情報なしの書込み禁止、DOI書戻しのversion条件とHTTP412時の無条件再試行禁止をmockで追加検証し、関連17件合格。予算は維持。runtime変更なし。
- 約11GiBの検証済み新backupを1世代保持し、旧backupを排他下で整理。MCP/管理画面は再起動後local/public正常。一次証拠はdata/quality/ocr-resume-20261119/。Herdr w1:t1K / w1:p1Q・w1:p1R。実ブラウザ目視は未実施。

## 2026-10-08 隔離検索索引の検証と排他

- 全ID/本文/metadata/dimensionのSQLite署名、全vectorの照合、実検索、close/reopenを検査する
  scripts/verify_vector_recovery.pyを追加。vector再正規化のfloat32丸めだけを許容し、既存DB監査の
  条件は変更しない。途中停止・不一致時はverified=falseの証明を残す。関連28テスト合格。
- 隔離copy作成のmetadata読取りをsegmentとIDのindex検索へ変更。初回の遅い試作は中断・保存し、
  新copyで再開。稼働DBの変更や再embeddingはない。
- 復旧中は共有writer lockを保持。Graph・OAuth proxy・定期確認Agentを再登録してrestart完了、
  Graph/health HTTP200を確認。検索MCPは停止中。Native原本HNSWのhandleなし。
- 現在は隔離copy作成中。全監査は未索引12添付で不合格のまま。検証合格前の切替えはしない。

## 2026-10-08 HNSW再障害と保存vectorの隔離復旧（進行中）

- threads=1の復旧copyでも3添付目の書込みでSIGSEGVが再発した。Chroma Rust bindingの
  先頭4frameは前のSIGBUSと同じoffset。thread制限単独で解消したとは扱わない。
- 最初の2添付はcommit済み、manifest674・inflight1・HNSW未検証。全監査再実行は
  required686/manifest674・未索引12添付でexit2。管理画面statusもfailed12を確認。
- writer lock下で追加の障害保存を作成。検索MCPは再び停止。GraphとOAuth proxyは稼働、
  定期update-checkは停止中。自動service restartは停止済みAgent不足で未完了。
- nativeを開かず、persisted HNSWのphysical labelとIDの双方向map、SQLite WALを照合した。
  本文557,112・要約8,127の全IDがSQLite正本と一致。dimension1024・有限非零vectorを検証し、
  ID/vector SHA256を保存した。本文WAL128・要約WAL88操作を反映。原本・manifestは変更しない。
- scripts/export_persisted_vectors.pyとscripts/rebuild_chroma_from_vectors.pyは完成済み障害保存だけを
  入力とし、新しい隔離artifactだけを作る。embedding_function=Noneで保存vectorを明示投入する。
  欠落vector・不一致map・不明WAL・不完全proof・既存outputは拒否する。原本の全再抽出や
  再embedding・有料OCR/LLM・稼働DB切替は行っていない。
- 関連25テスト合格（実native tiny copyの検索・close/reopenを含む）。隔離copyで全文557,112件と
  要約8,127件の検索索引を作成中。Herdr w1:tX/w1:pZ。全監査の合格はまだ未確認。
- 次は隔離copyの全ID/本文/metadata/vector照合、native close/reopenと実検索検証。
  同一データを証明できた場合のみbackup済みの稼働元を保持して切替え、残り差分取込と全再監査へ進む。
  記録と一次ログはdata/quality/sigsegv-*、旧診断はsigbus-*を保持。

## 2026-10-08 要約索引のmetadata欠落検出

- SQLiteでの要約照合ではmetadata行がないembedding IDも独立して全件列挙する。
  本文・metadata読取りのinner joinで未知IDを見落とさない。監査基準は維持する。
- metadataなしの余分な要約IDを持つ実SQLite fixtureで不合格を確認。関連21テスト合格。
  差分取込と後続全監査は引き続き実行中、有料OCR/LLMは無効。

## 2026-10-08 Graph読取りと取込の競合防止

- Graphのitem vector読取りは、native clientのcloseまでwriter公開を排他するread leaseを取得する。
  writer稼働中・manifest未検証時は保存済みlayout用vectorを使用し、Chromaを開かない。
  既存writerのlock所有者検証・更新処理は保持した。SIGBUSの根因確定とは扱わない。
- 要約索引の状態確認はSQLiteからID・本文・metadataを照合する。監査条件は変更せず、
  定期確認によるnative HNSW openを除去した。
- 関連37テスト合格。実取込中のGraph復帰後、HTTP 200とHNSW handleがindexerのみであることを確認。
  OAuth管理画面は未認証時302、proxy health 200。実ブラウザの目視確認は未実施。
- 差分取込と後続全DB監査は継続中。全DB合格はまだ未確認。有料OCR/LLMは無効のまま。

## 2026-10-08 SIGBUS復旧作業（進行中）

- 権限制限解除後、Zotero API HTTP 200を確認。全inventory 689添付、ローカル原本欠落0。
- writer lock下で障害時点のChroma、manifest、lexical、relationsを全コピー。
  data/backups/pre-sigbus-recovery-20261008は障害保存であり、健康なrollback世代ではない。
  Chromaを開く検証はSIGBUSを再現。SQLite quick_checkはok。
- 隔離copyでnative num_threads=1設定後、本文547,325・要約8,127件の実検索、close/reopen、
  保存vectorによる128件×5回のupsertが成功。稼働元への設定のみでは再クラッシュしたため、
  設定単独での完全解決とは扱わず、復旧copyを使用した。詳細root causeは未確定。
- SQLite識別子555,452行・本文/metadata18,856,370行を全件SHA256比較し同一を確認。
  seq_id等の操作履歴は比較対象外。コピーをwriter lock下でactiveへ切替え、旧activeも
  data/recovery/chroma-before-activationへ保存。切替後の本文・要約実検索成功。
- indexerのHNSW threadsは既定1、CHROMA_HNSW_NUM_THREADSで明示変更可。設定拒否は停止する。
  原本・抽出・embedding model・audit基準・fingerprintの手修正はしていない。
- 復旧前監査は未索引14添付で不合格。14添付は合計11,147頁。現在、全差分取込をHerdr
  w1:tX/w1:pZで実行中。保存済み設定は保持し、childでhosted featureを強制off。
  リモート検索・Graph・定期update-checkは競合回避のため一時停止。完了後に復帰する。
- 関連133テスト合格、追加embedder18合格、fatal Ruff/compileall/diff check合格。
  slow5件skipは手元baseline未生成。Herdr検証tab w1:tZ/pane w1:p11。
  Browser skillで接続を試したが利用可能browserなし。実画面の目視検証は未実施。
- 次は取込終了・全DB監査再実行・必要時backup済み安全修復・サービス復帰・表示状態確認。
  今回の復旧後全DB合格はまだ未確認。一次ログと比較証明はdata/quality/sigbus-*。

## 2026-10-08 差分更新のネイティブ異常終了

- 最新クイック実行は原本列挙と2添付の抽出を通過し、12,219チャンクの書込み中にexit -10。
  macOS crash reportのEXC_BAD_ACCESS/SIGBUSとfaulting threadのChroma Rust bindingを確認。
  原本同期待ちの停止とは別原因。ネイティブ障害の詳細原因は未確定で、GPU障害とは断定しない。
- manifestはhnsw_validated=false、inflight 2添付。書込み途中のため正常完了とは扱わない。
  実DBの削除・修復・再取込・有料処理は行っていない。バックアップ後の状態監査が次の作業。
- runnerは非ゼロ終了にも日本語の理由と対応をログへ記録し、管理画面は旧履歴の負の終了コードにも
  シグナル名と監査・バックアップ案内を表示する。今回のChromaクラッシュ自体の修復ではない。
- 関連44合格/Node依存2skip、Node runtimeでSIGBUS旧履歴の表示を直接確認。
  fatal Ruff・function/lint ratchet・diff check合格。実ブラウザ表示・実DB監査は未確認。

## 2026-10-08 同期待ち添付の保留と取得済み資料の先行更新

- 差分取込は未取得・空・原本解決時のOSエラーを添付単位で保留し、取得済み資料を続行する。
  全inventoryは維持し、保留添付を削除扱いにしない。既存本文・manifestを上書きせず、
  次回実行で再判定する。列挙自体の失敗と全rebuildの原本不足は引き続き停止する。
- 同期待ちの対象・未処理・同期完了後の再実行をログへ表示。管理画面の監査失敗説明にも表示する。
  全DB監査は既存基準を維持。照合の未索引添付dictを正しく表示し、同期後の再実行を案内する。
- 先行更新・inventory保持・空path・空file・同期後の再判定・OSエラー・rebuild拒否を合成fixtureで検証。
  最終関連134合格/Node依存2skip。slowはAPI接続不可で5skip。
  fatal Ruff・compileall・function/lint ratchet・diff check合格。関数サイズ上限を1087→1082へ縮小。
- 有料OCR/LLM・実DB更新は実行していない。Herdr socket拒否で通常runner使用、tab/pane作成不可。
  実Zotero再実行とブラウザ描画は現在の権限制限により未確認。変更は既存作業とともに未コミット。
  下記の「原本欠落で停止する条件は維持」は初期修正の履歴で、この差分取込方針へ変更した。

## 2026-10-08 原本取得失敗の対処法表示

- 原本取得失敗時に資料名・添付IDと日本語の停止理由、Zoteroでのダウンロード・同期・保存場所確認、
  原本の再配置・再添付、添付を開ける状態でクイック実行を再実行する案内をログへ出す。
  原本欠落で停止する条件は維持し、本文抽出・DB更新・有料処理の動作は変更しない。
- 管理画面は旧ログの原本取得失敗も認識し、URIのファイル名を復号して理由・対処法を表示する。
  不正なURI文字列は添付IDへfallback。新しい明示メッセージを優先し、HTMLとして解釈しない。
- 関連33テスト合格・Node依存2件skip。Node runtimeで保存済み実ログと不正URI、新メッセージ、
  無関係なエラーを直接検証。fatal Ruff・function/lint ratchet・diff check合格。
  Herdr socket拒否のため通常runner使用。予算は変更していない。
- 管理画面JavaScriptはno-storeで配信されるため、ページ再読込で旧失敗履歴への案内が反映される。
  原本取得処理は毎回新しいindexer子プロセスで読み込まれ、次回実行から適用される。
  サービス再起動の試行は拒否されたが、この変更の適用には不要。実ブラウザ描画は未確認。

## 2026-10-03 修正版の反映と全DB監査合格

- [x] 既存未コミット変更を保持し、Zotero Local API HTTP 200を確認。管理画面サービスを再起動し、
  local/public health正常を確認した。
- [x] `scripts/run_db_audit.py`全件監査はexit 0。Zotero照合658/658添付、原本539,031 chunkの
  欠落頁・原本読取不能・orphan・dangling・unretrievableは0、cutover633/633資料の失敗0。
  基準は変更せず、自動修復不要。有料OCR/LLM実行なし。世代合格証明を更新し、writer lock解除を確認。
- [x] 管理画面用状態はgate合格・audit completed・失敗0。内蔵ブラウザが利用不能のため、
  実ブラウザ描画の目視確認は未実施。一次結果はdata/qualityの監査レポートと
  full-db-audit-20261003.log、admin-audit-display-20261003.json。

- [x] 監査・限定修復・診断・原本パス・管理画面の関連回帰テスト127件合格、Node依存1件skip。
  差分の空白検査も合格。既存変更と今回の記録は未コミットのまま保持。

## 2026-10-02 DB監査の限定自動修復と処理フロー点検

- [x] 共有writer lock下で監査・修復・全監査再実行を行う。既知の構造不整合とFTS欠落・内容不一致だけを
  dry-run検証、SQLite・元chunk metadataバックアップ後に限定修復する。修復は1回、上限20資料/10,000行。
  本文再抽出、外部有料処理、coverage承認、処理中記録の削除、HNSWフラグ変更は行わない。
- [x] 原本欠落・抽出不足・途中取込・未知原因は日本語の対象・理由・必要な作業を表示。
  gate未生成時も独立した監査状態を管理画面上部に表示し、終了済みPIDなら中断を示す。
  構造・ライブラリ更新後の監査を追加し、子の異常終了後に合格gateが残る経路を遮断した。
- [x] 点検で発見した原本PDF欠落のskip、lock確認PermissionErrorの死亡扱い、不正lock自動削除を修正。
  FTSはIDだけでなく本文・書誌・重複を検査し、全内容を世代fingerprintへ含める。監査条件は緩めない。
  範囲・限界・復旧点を`developer/database-audit-repair.md`に記録。
- [x] 最終関連237テスト合格・Node依存1件skip。新規診断/修復moduleは100% coverage、予算0を登録。
  compileall・致命的Ruff・CLI import・function/lint ratchet・差分検査に合格。
  全件coverageはMPS empty_cacheでsegfault。無効化して1883合格/2失敗/7skip/5deselected、workerの失敗は
  通常設定の単独検証で合格。既存maintenance transcript空の1件は再現継続。
  coverageは無効化したindexerの未到達8行で不合格。監査対象moduleの悪化はなし、予算は緩めない。
- [x] サービス反映・実DB全監査は2026-10-03に完了し合格（同日節参照）。自動修復は不要だった。
  前回のlocalhost/Herdr socket・git index.lock制限は今回解消。既存未コミット作業は保持した。

## 2026-10-01 目次全体補正後の構造監査不一致

- [x] 全文が目次等の除外zoneとなった際の本文回復後も、fingerprintが補正前のまま残る不具合を修正。
  canonical leaf metadataから算出し、保存済みchunkとの照合を維持する。監査条件は緩めない。
- [x] 実資料1590chunkで、原本からの構造refresh後の算出値と保存済み本文の算出値が一致することを
  読み取り専用で確認。実DB修復・監査再実行・有料OCRは行っていない。
- [x] 管理画面上部に直近gateの資料単位の理由・対象ID・対応を表示。新規レポートは資料名も保持。
  構造不一致を再OCR不足と混同せず、構造差分更新と監査再実行を案内する。
- [x] 関連196テストとUI関連31テスト合格（Node依存1件skip）、slow取込5件は環境条件でskip。
  compileall・致命的Ruff・CLI import・function/lint予算に合格。全件coverageはMPS cacheで異常終了し、
  TORCH_EMPTY_CACHE=0で1843合格・2失敗。再検証でGPU設定由来のworkerテストは合格、既存maintenance
  transcriptが空になる1件は再現継続。coverage予算は無効化したGPU処理のindexer未到達8行で不合格。
  無関係な予算は緩めず、全件合格とは扱わない。

## 2026-10-01 空のMistral準備状態からの再開

- [x] 候補0件の未送信prepared状態だけを最新候補から再準備する。候補なしなら送信せず終了し、
  maintenanceも送信済みとは表示しない。uploaded/submittingや候補ありpreparedは再準備しない。
- [x] 空状態の更新・送信なし・既存状態保持の回帰テストを追加。実Batchの送信は実行していない。
- [x] 追確認で、候補数が0以外でも未送信preparedの候補一覧が古くなり得ると判明。
  preparedは毎回現待機列から再作成し、uploaded/submittingは固定して重複送信を避ける。
  候補0件なら送信せず正常終了する。

## 2026-10-01 DB監査失敗の理由・対応表示

- [x] 監査子プロセス失敗時に、その実行で更新されたレポートだけから資料名・添付・欠落頁、
  未索引添付、整合性検査の理由を日本語でログへ出す。古いレポートや壊れたJSONは原因として扱わず、
  終了コードとログ確認を案内する。本文欠落時は取込状態確認とOCR待ちの場合の回収・採用を案内する。
- [x] 管理画面の失敗履歴に理由・必要な作業・展開できるログを表示する。旧ログの失敗集計も表示し、
  定期更新でログの展開状態を失わない。実DB監査や有料OCRは実行しない。
- [x] 対象・静的asset・文書参照・選択規則・function/lint予算の82テスト合格、Node依存1件skip。
  compileall、致命的Ruff、CLI import、JavaScript構文検査、差分検査に合格。

## 2026-09-30 DB監査の出力先保護

- [x] `run_db_audit.py`の3出力を削除・mkdir・子プロセス起動前に検証する。manifest、
  lexical/relations DBとSQLite補助ファイル、pipeline config、Chroma配下への衝突を拒否する。
  相対パス・symlinkを解決した同じ絶対パスを子へ渡し、hardlinkと出力同士の衝突も拒否する。
- [x] 一時ディレクトリの既存データが拒否後も保持される回帰テストと、通常監査の順序・失敗停止・
  安全な旧gateの無効化を検証する。実DBへの監査・書込みは行わない。
- [x] 対象・文書参照・選択規則・function/lint予算の63テスト、compileall、致命的Ruff、
  CLI import、差分検査に合格。変更はscripts配下のためsrc/citation_graphのcoverage予算は変更なし。

## 2026-09-29 re-OCR adoption audit completeness

- [x] **再OCR採用後もDB監査契約を満たす。** prepared OCRの品質情報でmanifestを置換した際に
  `source_coverage`を保存せず、全頁処理済みでも`incomplete_source_coverage`となっていた。採用する
  chunkからcoverageを再構成・検証し、不完全な結果は正本を書き換える前に拒否する。
- [x] **索引済み段落と構造fingerprintを一致させる。** 構造メタデータ付与前の段落からfingerprintを
  作っていたうえ、リスト型メタデータを通常取込と異なるChroma表現で保存していた。付与後の正規形から
  構造を確定し、リストは監査読取と互換のJSON scalarで保存する。対象再採用後のDB監査は614/614、
  failed 0、global failure 0で合格した。

## 2026-09-28 vertical Japanese PDF reading order

- [x] **縦組みPDFを本文の読み順で段落化する。** PyMuPDFの座標を横組みと同じ規則で並べ替えると、
  縦組みの列が左から右へ逆転し、1列ずつ断片化していた。line directionで縦組み優勢ページを判定し、
  PDF content streamの右から左の順序を保持する。連続する本文列は段落へ結合し、短い幅広ブロックは
  見出し境界として残す。画像ブロックを挟んでも詳細blockをnumberで対応づける真偽テストを追加した。
- [x] **差し替え添付を対象限定で再取込し、旧添付を退役。** 203頁すべてを503 chunkへ抽出し、報告箇所が
  263字の連続段落として正しい順に並ぶことを原文で確認した。通常同期で削除済み旧添付のChroma・FTS・
  manifestを0件にし、新添付は両索引503件に一致。報告3 queryはいずれも段落5件・資料1件を返す。

## 2026-09-28 compact CJK retrieval and targeted re-OCR

- [x] **短い日本語本文を検索結果から落とさない。** 共通の200字floorが、縦組みPDFから得た30〜40字の
  正常な日本語source regionをsemantic検索・資料検索の双方で全件除外していた。日本語・中国語には
  30字floorを適用し、FTSの直接一致は長さだけでは除外しない。実資料の報告3 queryで段落・資料検索を確認した。
- [x] **対象限定re-OCRの採用経路を復旧。** queue runnerが採用関数へ旧引数名を渡していたため、品質gate後の
  本番採用だけが開始前に失敗していた。正規引数名へ合わせ、別engineの48頁・540 chunkをgate通過後に採用した。
  報告された誤読3組は新結果で正字が現れ、誤字は0件。構造は`exact`、要約は再生成待ちの`stale`。

## 2026-09-28 summary freshness excludes empty structures

- [x] **階層要約の実候補と管理画面の件数を一致させる。** `rag:exclude`で本文・nodeが0件になったitemも
  空の`unavailable`構造ヘッダとstale summary状態を持つため、要約監査だけが更新候補として数えていた。
  監査対象を1件以上の構造nodeを持つitemに限定し、本文起点の実バッチ選択と一致させた。

## 2026-09-28 Laokoon RAG exclusion

- [x] **LaokoonのPDF添付をRAGから除外。** Zotero添付へ`rag:exclude`を付与後、除外同期を実行した。
  manifest、本文Chroma、要約Chroma、FTS、構造node、要約、添付artifactはいずれも0件。構造ヘッダは
  `unavailable`・空source fingerprintで検索対象を持たない。未解決artifact全体は0件。

## 2026-09-28 readable sparse OCR pages

- [x] **章扉・短い章末を未解決スキャン頁に数えない。** ページ文字数だけでscan判定していたため、
  正常なOCR文字層を持つ80字未満の章扉等がMistral OCR待ちになっていた。十分な文字率、制御文字なし、
  文字化けなしを満たす短文をreadable sparse textとして保持し、空画像・短いラベル・記号ノイズは従来どおり
  疑わしい頁とする。文書全体の2%許容値は変更しない。対象PDFは再判定で未解決scan頁7→0、対象限定
  再取込後にextraction success、203頁・2,362 chunk・90,585字、未解決artifact全体は2→1となった。

正本: `SPEC.md`。実装・検証の永続的な履歴はこのファイルに残す。
`evaluations/`のローカル生成レポートはZotero識別子や絶対パスを含み得るため追跡しない。

### 2026-09-28 Apple Silicon検索モデルのMPS利用

- [x] **BGE-M3の明示モデルパスでもMPSを既定にする。** `EMB_PROFILE=bge`と`EMB_MODEL`を併用すると、
  モデル明示指定の分岐がmacOS用既定値を迂回してCPUへ落ちていた。macOSのBGEでは明示パスでも
  `mps`を選び、明示的な`EMB_DEVICE`は従来どおり優先する。ローカル設定を`EMB_DEVICE=mps`へ変更し、
  Remote MCPを再起動した。関連59テスト、MPS availability、公開OAuth healthを確認した。

### 2026-09-27 Research Workspace向け根拠契約

- [x] **検索結果へEvidence Referenceを追加。** 独立したResearch MCPへ安全に渡せるよう、
  item・attachment/note・chunk・ページ等・引用文をversion付き共通形式で返す。ローカル絶対パスは含めない。

### 2026-09-27 coverage予算のOS差修正

- [x] **macOSで縮めた予算をLinux CI実測へ合わせる。** 任意依存が手元だけにあるモジュールで、
  macOSの到達行数をLinuxへそのまま要求してCIを失敗させていた。失敗した5モジュールだけを
  GitHub Actionsの実測上限へ戻し、新規外部探索・保守処理のcoverage改善は維持した。

### 2026-09-26 外部文字資料の収書候補検索

- [x] **自動収録しない外部探索をMCPへ追加。** NDLサーチ、J-STAGE、Open Library、任意設定の
  CiNii Researchを並列検索し、写真・地図・音声等を除いた文字資料候補を共通形式で返す。
  別ツールで書誌不足、本文公開状態、Zoteroの同名候補を確認する。Zotero、外部ファイル、ChromaDB、
  候補台帳への書込みは行わない。学位・掲載先・引用数を品質保証にせず、引用情報欠落も減点しない
  MCP指示と利用者向け説明を追加した。
- [x] **実APIで判明した検索欠落を修正。** CiNiiの`prism:publicationDate`とJ-STAGEの`pubyear`を
  共通dateへ正規化し、DOI・NAID・NDL書誌ID等も保持する。複数語は`auto/all/any/phrase`を選べ、
  既定`auto`はサービス単位で0件の場合だけ語ごとへ緩和し、戦略と実際の検索語を結果へ残す。
  NDLは直列化、5分cache、429の`Retry-After`付き限定再試行を行う。J-STAGEは導出可能なPDF URLを
  未検証候補として返し、Zotero重複確認はタイトルに加えて識別子も照合する。

### 2026-09-26 ブラウザ確認語のEnter送信

- [x] **確認語をEnterでも送信。** 階層要約・Mistral OCRの確認ダイアログを明示的なform submitへ
  統一し、入力欄でEnterを押しても実行ボタンと同じ処理を開始する。キャンセルは送信されない
  `type=button`へ分離し、閉じた際の選択状態も破棄する。静的asset versionを更新した。
- [x] **Mistralクラウド進捗を常時表示。** Mistral APIが`RUNNING`等を返してもローカルphaseが
  `submitted`のままだったため、非終端状態も保存する。管理画面の現在状態へクラウドphase、
  処理済み/総件数、最終確認時刻を追加し、ローカル状態確認jobの「完了」とOCR完了を区別できるようにした。
- [x] **manifest未到達の削除添付Artifactも清掃。** 抽出失敗したEPUBはmanifestに入らないため、
  Zoteroで削除・PDFへ置換してもfailed行が残った。全件差分同期の削除候補をmanifestと
  attachment-scoped Artifact台帳の和から求め、現行Zotero inventoryにないキーを同じ大量削除guard下で
  清掃する。実データの削除済みEPUB行1件を除去し、failed 0件・blocked 2件へ戻した。
- [x] **Mistralの資料単位一時障害を再試行。** Batch全体が`SUCCESS`でも、資料単位の504等は
  `error_file`だけへ保存される。成功出力とエラー出力を両方回収し、408/409/425/429/5xxだけを
  一時障害として対象item限定で再送する。恒久的な4xxは自動再送しない。実データの504資料1件は
  旧結果を回収後、新しいBatchへ1件だけ再送済み。

### 2026-09-25 Citation同定の一般タイトル誤採択修正

- [x] **著者なし候補の緩いタイトル一致を拒否。** `Introduction`という章を、著者情報のない
  `An Introduction to the Bootstrap`へ誤同定し、無関係な被引用9,000件の照合を始める問題を修正した。
  S2候補に著者がなければ、資料の完全タイトルまたは副題を除いた主タイトルとの実質一致を必須とする。
  著者欠落でも完全一致する正しい書籍レコードは維持する回帰テストを追加した。
- [x] **誤採択データを対象限定で復旧。** 実行中jobを停止し、当該資料へ部分保存された無関係な引用
  7,144件だけを削除して同定状態を戻した。修正版で当該資料だけを再実行し、S2未同定として正常完了、
  誤引用0件を確認した。

### 2026-09-25 Mistral OCR新規待機資料の再バッチ化

- [x] **採用済み旧バッチで新規候補を塞がない。** ブラウザのMistral OCR処理が、旧stateの
  `adoption_applied_at`だけを見て即時終了し、後から`awaiting_mistral_ocr_batch`になった資料を
  処理しなかった。採用済みstateでは現在のArtifact台帳を再確認し、待機資料があれば
  `run_mistral_ocr_batch.py --submit`へ進んで新規stateを作る。待機0件は従来どおりAPIを呼ばない。
  実台帳のread-only確認で待機2件・解決可能2件を確認し、有料送信は検証中に実行していない。

### 2026-09-03 ブラウザメンテナンスの進捗・履歴整理

- [x] **構造差分確認の無表示時間を解消。** 全資料を確認する処理中、10件ごとに確認済み件数、
  変更数、失敗数を逐次ログへ表示し、item識別子は進捗行へ含めない。
- [x] **読み取り専用確認を実行履歴から除外。** 定期・自動の`update_check`は更新状況欄だけへ反映し、
  利用者が開始したメンテナンスの直近20件を履歴に表示する。
- [x] **確認失敗と階層要約を可視化。** 最新確認が失敗した場合は前回値であることを警告し、
  階層要約の未更新・失敗と`__sum_node`索引の件数・整合性を更新状況へ追加した。デスクトップでは
  索引・構造・要約・Citationの4パネルを1行に表示する。
- [x] **原本欠落で全確認を失敗させない。** Zoteroの`file://`リダイレクトを安全に解決し、実在しない
  添付は索引対象から黙って消さず「原本欠落」として集計して残りの確認を完了する。
- [x] **Mistral OCR Batchをブラウザ実行へ追加。** `MISTRAL`確認を必須とする固定jobから、保存状態に
  応じて送信、状態確認、回収、品質gate合格分のV3採用、構造更新を順に進める。
- [x] **確認語を有料処理だけに限定。** `SUMMARIZE`と`MISTRAL`だけ入力を求め、その他の固定jobは
  クリックで開始する。実行中jobの停止は引き続き`STOP`確認を必須とする。

### 2026-09-02 利用者向け・開発者向け文書の分離

- [x] **文書の対象読者を分離。** `README.md`と`docs/`は利用者の設定・操作・トラブル対応に限定し、
  実装構造、変更理由、回帰防止、コード変更後の再処理注意は`developer/`へ集約した。
- [x] **コーディングエージェントの参照先を固定。** `developer/README.md`を入口として追加し、
  `CLAUDE.md`に文書境界と更新規則を追加した。

### 2026-09-02 ブラウザ管理機能の再レビュー修正

- [x] **DB監査の状態変更を明示。** 監査開始時に旧gateをfail-closedで無効化するため、ブラウザ実行に
  `AUDIT`確認語を追加し、説明にも影響を表示した。
- [x] **DOI・ISBN削除を差分同期。** Zoteroで識別子を空にした変更も未更新へ数え、Citation更新時に
  台帳の旧値を明示的に削除する。実変更があった場合だけメタ同期件数へ数える。
- [x] **自動再確認の失敗を隠さない。** 単一job競合を専用例外に分け、その競合だけを次回へ延期する。
  Python不在など他の起動障害はrunner失敗として表面化する。
- [x] **GitHub Actionsのcoverage／Node警告を修正。** 新規adminモジュール3件をcoverage予算へ登録し、
  `Check nothing lost its tests`をCI条件で通過させた。`actions/checkout@v5`と利用可能な
  `astral-sh/setup-uv@v8.3.2`へ更新し、Node.js 20の強制実行警告を解消する。v9はタグ解決に失敗したため不採用。

### 2026-09-02 ブラウザDB監査のlaunchd互換修正

- [x] **LaunchAgent環境のDB監査を修正。** admin runnerはproject venvで起動済みなのに、
  `run_db_audit.py`が子監査を`uv run`で再起動し、launchdの限定PATHでは`uv`不在で失敗していた。
  同じ`sys.executable`を再利用してCLI利用との実行環境を統一した。
- [x] **実DBで復旧を確認。** Zotero照合622/622、原本欠落頁・orphan chunk・dangling node・
  検索不能itemはいずれも0、cutover監査597/597合格でDB gateを再作成した。対象テストとlint品質予算も合格。

### 2026-08-27 利用資料・引継ぎの現行化

- [x] **利用手順を現行実装へ合わせる。** READMEのSetup挙動、Maintenance項目6の退役表示、
  Citation Networkの選択番号を実装に同期した。readinessはM5前の判断記録であり再実行手順では
  ないことを明記した。relation reportはMaintenanceではなく明示CLIで確認する現行手順へ揃え、
  CLAUDEの現況値を監査済み593 item / 618添付 / 516,077 chunkへ更新した。
- [x] **引継ぎの時制を修正。** Objectiveを監査済みV3の維持へ更新し、manifest 352・MCP拒否は
  M5前の履歴、clean rebuildは完了済みであることを明示した。
- [x] **検証。** 文書参照・Maintenance契約・既定test選択の28件と差分検査が合格した。

### 2026-08-27 差分要約の不要な全件再埋め込みを停止

- [x] **limited batchを全件索引更新へ昇格させない。** Maintenanceの`--all --limit 10 --embed`で
  10件全てが`skipped_current`でも、`args.all`だけを見て約7,932要約を再埋め込みしていた。
  limited runは実際に要約が変化したitemだけを更新し、全件currentなら埋め込み0件とする。
  `--all`かつlimitなしの明示的な全件実行だけは、全索引reconciliationを維持する。
- [x] **limitをcurrent除外後に適用。** 従来はライブラリ先頭10件へlimitしてからcurrent判定したため、
  先頭10件がcurrentだと後方のstale itemへ永久に到達しなかった。全itemのcurrent判定後に未更新の
  先頭10件を選び、候補確認中と選択件数を表示する。実DB dry-runはstale 4件だけを選択した。
- [x] **埋め込み進捗を表示。** 要約索引の埋め込み済み件数/総件数をbatchごとに表示する。
- [x] **安全確認と回帰検査。** 不要な実行は中断し、要約索引が期待/実在7,779 IDで一致することを
  確認した。監査不合格は前段更新でstaleになった4 itemだけで、索引欠損は0。実DB dry-runは
  その4件だけを選択し、canonical write・API callは0。関連66件、coverage付き既定suite
  1,657件（7 skip、5 deselect）、compileall、fatal Ruff、品質予算、差分検査が合格した。

### 2026-08-15 直近変更レビューの修正

- [x] **candidate要約をverifiedと表示しない。** 複数segmentまたは親要約では、最終reductionが
  根拠確認に合格しても子にcandidateがあれば全体の`quality_status`はcandidateになる。
  Citation Graphのtrust判定も最終verificationだけでなく保存済み全体品質を要求し、
  `candidate + accepted final reduction`を`limited`とする真偽テストを追加した。
- [x] **引継ぎの古いDB開始点を更新。** M5前のmanifest 352・検索不可・rebuild待ちという記述を、
  manifest 618・監査済みactive V3・M5完了へ置換し、DB書込みと有料callの承認境界を現運用に揃えた。
- [x] **検証。** 関連39件とcoverage付き既定suite 1,647件が合格（7 skip、5 deselect）。
  coverage予算、compileall、fatal Ruff、差分検査も合格した。

### 2026-08-15 GitHub SSH remoteの優先

- [x] **GitHubのGit操作はSSHを優先する。** HTTPSで権限エラーになった場合はSSH認証を確認し、
  remoteを`git@github.com:<owner>/<repo>.git`へ切り替える規則を、Claudeのリポジトリ指示と
  Codexのglobal custom instructionsへ追加した。

### 2026-08-15 PDF生成ページブックマークの拒否

- [x] **ページ内部IDを章見出しにしない。** 174頁すべてに`00000___<32 hex>`形式の
  ブックマークを持つPDFが、167個の`chapter`として`exact`採用され、156個の偽章要約を
  生成していた。過半数が連番＋hash又はファイル名のアウトラインを、意味的目次として
  一括拒否する。`chapter`だけにあった旧ファイル名検査も共通ゲートへ移し、完全な
  `structure_path`とoutline treeも同じ判定を使う。
- [x] **実コーパスと生成物を照合。** 原本PDFのうちoutlineあり131件をread-only走査し、
  この形は1件だけと確認。対象のdry-runは584 chunkを全割当したまま、`exact` 336 node /
  167 leafから`flat_fallback` 23 node / 21 leafへ改善し、偽見出し0になることを確認した。
- [x] **対象1件を修復。** 明示承認後、検証済み15,035,319,759 byte backup
  `data/backups/pre-h2s-ai-toc-20260815-83ef402`を作成し、`H2SDTWFQ/KH6Y4Q7E`だけに
  AI TOCを再実行。9 anchorをcoverage 1.0で採用し、584 chunk（579明示mapping）を
  `recovered` 22 node / 11 leafへ更新した。正本9章を確認し、要約対象8章は全件
  `llm/accepted/searchable`、短い`About this Title`（511字）は最小長規則でskip。
  DB監査は593 item・失敗0、原本欠落0、要約索引監査は期待/実在7,932件一致で合格した。
- [x] **回帰検査。** 連番＋hashの全lookup拒否、通常章に混ざる単一内部IDの保持、
  ファイル名目次拒否、PDF reader境界の真偽テストを追加。関連fixture 93件は合格。
  全体1646件合格（7 skip、5 deselect）。slow baseline 5件はローカルbaseline不在でskipした。

### 2026-08-15 Herdrによる長時間コマンドの可視化

- [x] **Codexの長時間作業を可視ペーンで実行する。** `CLAUDE.md`に、Herdr管理下での
  全件テスト、coverage、build、server、monitorは現タブの専用ペーンへ分け、フォーカスを
  奪わず、作業ディレクトリを引き継ぎ、ペーンIDと結果を報告する規則を追加した。
- [x] **検証。** 実際に現タブのHerdrペーン`w1:p2`を`--no-focus`で作成し、同一cwdで
  文書参照テスト`3 passed`と差分検査を実行した。
- [x] **長時間作業を専用タブへ分離。** ユーザ指定により、現タブの分割ペーンではなく、
  同一workspaceの専用タブを作って再利用する規則へ更新した。実際にタブ`w1:t3`・
  ペーン`w1:p5`をフォーカス非移動で作成し、文書参照テスト`3 passed`と差分検査を実行した。

### 2026-08-15 Citation Graph書名選択の修正

- [x] **章名・ファイル名を資料名にしない。** Chromaの同一item内で、書誌タイトルと
  一部の構造境界chunkの章名が同じ`title`に入る。Citation Graphが文字列`MAX`を選んでいたため、
  `Preface`等が書名になっていた。反復数最大の書誌値を選び、同数時のみ決定的な長さ・文字列順を
  使う。現行のCitation対象576 itemのread-only監査で、旧規則と書誌最頻値が異なる399 itemを確認。
  ソースchunk、文書構造、要約、active DBは更新しない。
- [x] **添付ルートと書名を分ける。** 文書構造の618 attachment rootが全てファイル名なのは、
  複数添付の識別用ラベルであり、Citation Graphノードの資料名とは別の値。表示修正のために
  構造fingerprintや階層要約をstale化させない。
- [x] **検証。** coverage付き既定suite `1,642 passed / 7 skipped / 5 deselected`、compileall、
  fatal Ruff、coverage予算、差分検査に合格。追加した実DB非依存fixtureにより
  `citation_graph/server.py`の未到達文上限を740から732へ下げた。

### 2026-08-15 Maintenance Widget要約操作性

- [x] **全件要約の費用確認を開始前へ移動。** 項目4で`y`を入力した直後に`SUMMARIZE`を確認し、
  以後の項目選択・実行予定・最終開始確認より前に許可を確定する。ライブラリ更新や埋め込み後に
  入力待ちを発生させず、auto-approveでは従来どおり有料処理を選ばない。
- [x] **階層要約の逐次進捗を表示。** item完了数/総数とstatus内訳、DeepSeek APIの送信・正常応答・
  失敗・処理中件数をthread-safeに逐次出力し、正常応答では根拠確認済み文数/生成文数も表示する。
  TerminalとWidgetの保存ログの双方へ同じ行を残す。
- [x] **検証。** coverage付き既定suite `1,640 passed / 7 skipped / 5 deselected`、関連fixture
  68件、compileall、fatal Ruff、function/coverageラチェット、README入口上限、差分検査に合格。
  `summary_core.py`の未到達文は追加したrequest/response/error契約テストにより28から18へ下げた。

### 2026-08-14 階層要約の信憑性表示

- [x] **文単位の根拠検証を保存品質へ反映。** DeepSeek summary-only応答が既に返していた
  生成文数・根拠確認済み文数・棄却率・合否を捨てず、node summaryのinput scopeへ保存する。
  完全合格は`accepted`、根拠確認済み文が残る部分合格は`candidate`とし、どちらも検証後に
  残った文だけを採用する。既存要約は再生成せず、検証記録なしとして互換維持する。
- [x] **Citation Graphへ信憑性タグを表示。** item要約、outline、節一覧で「根拠確認済み」
  「限定的（確認済み/生成文数）」「既存要約（検証記録なし）」「AI要約なし」を区別する。
  全件再要約や有料API call、active DBの書換えは行っていない。
- [x] **検証。** coverage付き既定suite `1,636 passed / 7 skipped / 5 deselected`、関連fixture
  61件、compileall、fatal Ruff、function/coverageラチェット、差分検査に合格。要約生成本体は
  253行から243行へ縮小して上限を同じ変更で引き下げた。
- [x] **失敗6 itemだけを対象限定再生成。** 2026-08-15にuser承認後、DB gate付きの
  `--item ... --force --embed`で6 itemだけDeepSeek再試行した。5件は初回、約119万字が1章へ
  集約された1件は2回目で成功。全6件のLLM nodeは`accepted`で、根拠確認はそれぞれ
  9/9、8/8、9/9、13/13、7/7、9/9文。全体監査は要約索引8,080/8,080件で合格した。
  全件再要約、source chunk・文書構造の変更は行っていない。

### 2026-08-14 EPUB fragment TOC境界の正規化

- [x] **TOC anchorを越えて古いDOM見出しを持ち越す経路を修正。** publisher article EPUBや一部書籍で、
  fragment TOCが次の正規pathを確定した後もspine内の文書タイトル・章見出しstackが残り、
  `Abstract > 文書タイトル > Abstract`のような偽階層を作っていた。semantic extractorとleaf fallbackの
  両方でanchor境界が以前のDOM stackを閉じるようにし、同一境界を二重に主張しない真偽テストを追加。
- [x] **全EPUBをread-only再評価して8 itemだけ限定修復。** 209 itemを再解析し、意味のあるpath差分は
  8 item・1,893 chunkだった。3 itemは現行chunk完全一致またはusable TOC条件を満たさずfail-closedで
  未変更。対象backup後に8 itemだけ更新し、4,154保存行のID・本文は更新前後で同一、再埋め込みなし。
  全canonical structureを再走査し、Abstract・概要・摘要をrootとする別見出しの子孫は0件。
- [x] **検証。** coverage付き既定suite `1,630 passed / 7 skipped / 5 deselected`、関連fixture 103件、
  compileall、fatal Ruff、coverage予算に合格。slow 5件はローカルbaseline不在でskip。実DBの
  Zotero照合618/618、原本欠落頁・orphan・dangling・検索不能0、cutover 593/593に合格し、
  DB gateを現世代へ再発行した。

### 2026-08-14 AI TOC階層levelの正規化

- [x] **先頭見出しが文書全体の偽親になる構造を修正。** 文書タイトルはtree外のmetadataなので、
  AI TOC anchorの最小levelを1へ正規化する。さらに`abstract`は有界な機能領域として、後続本文が
  deeper levelで始まる誤応答では、その連続runを同じ幅だけ上げてAbstract配下から外す。既存の
  正しいchapter/section相対階層と、既に同levelのAbstract/Introductionは不変とする真偽テストを追加。
- [x] **採用済みAI TOCを全件read-only再評価して限定修復。** 47件中22件に階層差があり、20件は
  visible heading multiset不変で偽親だけを解消、1件は本文を持たない偽親を除去する改善だったため、
  backup後に21 itemだけ更新した。既存重複見出しが表面化する1件は保留して未変更。対象21,520保存行の
  ID集合・本文は前後で同一、構造は全件dry-runと一致、metadata同期20,373件、再埋め込みなし。
- [x] **検証。** coverage付き既定suite `1,628 passed / 7 skipped / 5 deselected`、関連fixture 73件、
  compileall、fatal Ruff、function/lint/coverage予算、差分検査に合格。slow 5件はローカルbaseline不在で
  skip。実DBのZotero照合618/618、原本欠落頁・orphan・dangling・検索不能0、cutover 593/593に合格し、
  DB gateを現世代へ再発行した。

### 2026-08-14 Mistral構造のMaintenance再投影

- [x] **構造だけのMaintenanceがMistral OCR由来の階層を消す経路を修正。** PDF内蔵outlineが
  ないMistral資料では、content-addressed raw OCR cacheを追加API callなしで再解析する。再生成した
  chunk ID集合が保存済み集合と完全一致し、全chunkに構造pathがある場合だけsource metadataを
  再投影する。ID差分や部分mappingは採用せず、従来の保守的な復元へ送る真偽テストを追加した。
- [x] **影響資料1件だけを構造修復。** 書込み前dry-runで2,904 source chunkの完全割当と
  `flat_fallback`から`exact`への復元を確認し、対象metadataとrelations DBをローカル退避してから
  item scopeで更新した。chunk ID・本文は更新前後で同一、埋め込み再計算なし、Citation Graphへ
  112 visible nodesが返る。全件rebuildと有料OCRは行っていない。
- [x] **検証。** coverage付き既定suite `1,625 passed / 7 skipped / 5 deselected`、source refresh
  fixture 52件、compileall、fatal Ruff、coverage予算、差分検査に合格。slow corpus 5件はローカル
  baseline不在で全件skip。実DBのZotero照合618/618、原本欠落頁・orphan・dangling・検索不能0、
  cutover 593/593に合格し、DB gateを現世代へ再発行した。
- [x] **flat fallbackを安全ゲート付きで限定修復。** 現行199件をread-only inventoryし、Mistral由来
  23件だけdry-runした。raw cache、chunk ID完全一致、全chunk mapping、`exact/recovered`を全部満たす
  14件だけを退避後にitem scopeで更新し、残る9件と非Mistral 176件には触れていない。25,897保存行の
  ID集合と本文は更新前後で同一（source metadata同期25,895件、注記2件は構造外）、埋め込み再計算なし。
  14件は全て`exact`となり、Citation Graph visible nodesは最小16・最大383・空0。構造分布は
  exact 174 / recovered 233 / flat fallback 185。

### 2026-08-13 clean rebuild完了後の警告検証

- [x] **Zotero reconciliationのEPUB優先判定を取込規則と一致させた。** manifest済みEPUB siblingも
  attachment-local tagを個別取得し、現在`rag:exclude`ならusableと見なさず、欠落PDFをrequiredへ戻す。
  除外EPUBがmanifestに残る回帰fixtureは監査失敗を確認し、実Zotero照合はrequired/manifest 618で合格。
- [x] **M5 clean generationを監査可能な状態へ修復。** 619添付のうちEPUB優先PDF 1件を
  正当に除外し、manifest 618添付とZotero required 618添付を一致させた。過去Batchの
  content-addressed Mistral cacheから48件を追加課金なしで採用した。構造再構築後に見つかった
  dangling node参照2,857件は、unchanged treeでもChroma metadataを再同期するよう修正して0件に
  した。最終3監査は欠落頁・孤立chunk・dangling node・検索不能item・失敗itemがすべて0、
  HNSW queryも合格した。
- [x] **Graniteの不透明な失敗を再現・診断可能にした。** 失敗資料をfresh processで再実行し、
  `Pipeline VlmPipeline failed`の原因がMLXメモリではなく、Granite出力の不正crop座標を
  `DoclingDocument.load_from_doctags`がPillowへ渡した
  `ValueError: Coordinate 'lower' is less than 'upper'`であることを確認。runnerが例外chainを
  8,000文字上限でJSON応答へ保持し、親workerがfallback警告へ含めるようにした。
- [x] **Graniteの崩壊doctagをDB書込み前に回復する。** 同一picture/bboxが大量反復する出力は、
  本文を保持できるsuffixだけ安全に切り、画像タグだけの崩壊は大きな暗色scanner matteを持つ頁だけ
  cropした一時PDFで1回再試行する。本文を含む正常出力の少数bbox反転だけ正規化し、大量反転は
  fail-closedで従来のDocling fallbackを維持する。最小失敗資料は隔離再実行でGranite 5/5頁・
  43 chunkまで回復。active DBは変更せず、全件rebuildも行わない。
  対象8件の再取込で、初版の一時PDFがcrop不要頁まで再画像化して別の生成崩壊を誘発すると判明。
  `pypdf`で非対象頁の元PDF objectを保持し、matte頁だけ置換するよう修正した。最小資料の保持版は
  Granite 5/5頁・41 chunkで再合格し、先頭4頁のcontent streamとMediaBoxが原本と一致した。
  修正版で8添付だけを`--force-reparse`し、1件はGraniteで回復、7件は安全検査後Docling fallback、
  全8件を更新した。failed/deferred/inflight 0、manifest 618、HNSW validated、3監査合格。全件rebuild、
  Mistral、query expansion、LLM summary/reference extractionは実行していない。
- [x] **Docling workerのtimeout後清掃を強化。** 811頁資料で停止しないpreprocess thread、
  closed output queue 105件、後続監視でdefunct workerを確認した。worker交換時はpipe closeと
  `terminate → join → kill → join`を必ず行い、既に死んだprocessもreapしてからspawnする。
- [x] **EPUB補助spineの誤coverage警告を狭く修正。** 実データ69冊・欠落扱い276 spineを原本
  profileで全件照合し、270 spineが可視文字100字以下、非画像・非nontextのnav/title/wrapper
  だった。この条件だけblankとして正にaccountし、非書込み再抽出で69冊中67冊がcomplete、
  残る2冊6 spineは101〜700字のためfail-closedを維持した。本文chunk境界は変更しない。
- [ ] **画像のみPDF頁を本文coverageと別artifactで表す。** 部分coverage PDF 32件・163頁を
  原本とMistral応答で照合し、157頁は原本text layerなし、123頁はMistral markdownも空、
  残りの大半も写真・図版だった。本文欠落として黙って採用せず、画像検索・caption生成の
  契約を先に設計する。現DBの原本監査は欠落頁0なのでM5 validityは変更しない。
- [ ] **RapidOCR空検出を文書単位に集約する。** rebuild logでは274回。空頁・図版頁にも出る
  upstreamのstdout/loggerが混在するため、単純なstderr redirectは行わない。Docling subprocess
  境界で頁別countをqualityへ返す方式を実装してから抑制する。
- [ ] **AI TOC失敗12件とflat fallback 200 itemを実物評価する。** 本文は索引済み。件数だけで
  alignment thresholdや構造heuristicを緩めない。
- [x] **検証。** coverage付き既定suite `1,612 passed / 7 skipped / 5 deselected`、対象worker・
  EPUB・監査fixture 60件、compileall、公開CLI import、fatal Ruff、function/lint/coverage予算、
  `git diff --check`に合格。slow corpus 5件はローカルbaselineが無いため全件skipし、代わりに
  active原本69 EPUBを非書込みで再抽出して上記67/69 completeを確認した。

### 2026-08-10 Codex向け入口・検索分解・テスト網の整理

- [x] **`rag_search`を責務別に分解。** 432行のMCP handlerを110行に縮め、request準備、
  bounded Chroma retry、semantic RRF、lexical融合、policy filter、近傍context、response整形を
  独立helperへ移した。batch横断順位、post-filter後のdeepening、hybrid条件などの公開挙動は
  維持し、再試行・候補重複排除・不正requestの早期拒否・context障害時のhit保持を真偽テスト化。
  `tests/function_size_budget.json`からこの関数を外し、150行超は23件から22件へ減った。
- [x] **未テストだったCitation Graph build境界を固定。** item/top選択、参照無効化、空結果、
  正常snapshot、DB読取例外時のconnection closeを
  `tests/test_citation_graph_graph_service.py`で直接検査。`graph_service.py`の未到達文は27から0、
  `rag_mcp_server.py`は664から621へ下がったためcoverage予算を同じ変更で引き下げた。
- [x] **並行テストで衝突する固定一時ディレクトリを撤去。** `test_pdf_provenance.py`を
  test instanceごとの`TemporaryDirectory`へ変更し、同じテストファイルの2プロセス同時実行で
  両方が通ることを確認した。
- [x] **Codexの追跡対象入口を追加。** 短い`AGENTS.md`から毎回`CLAUDE.md`全体を読むよう
  必須化し、規則本文は複製しない。文書参照テストにも入口を加えた。廃止済みServer workflowと
  「要約索引が承認待ちで空」という古い利用者向け記述を現行V3契約へ更新し、残る構造負債を
  `developer/post-refactor-followups.md`へ優先度・工数・着手フェーズ付きで記録した。
- [x] **検証。** coverage付き全体テスト`1484 passed, 4 skipped, 5 deselected`、公開CLI import、
  compileall、致命的Ruff、function/lint/coverage各ラチェット、文書参照、`git diff --check`に合格。
  ローカル計測は88モジュール・5,482未到達文。環境差が既知のモジュールはローカル値へ下げず、
  今回直接改善した2モジュールだけを採択した予算は5,496文。

### 2026-08-10 PDF取込経路の決定的テスト網と最初の分離

- [x] **取込テストの到達範囲を測定。** 合成E2Eは通常のテキスト層PDFと、3種の
  source typeを通る一方、`_extract_pdf_chunks`内の明示NDLOCR/Docling、scan replacement、
  頁patch、OCR layer audit、Mistral defer、Docling escalationはCIテスト未到達と確認。
  実extractorをfakeに置き換えるorchestration testを新設した。
- [x] **明示parser overrideを最初のseamとして分離。** NDLOCR優先、明示Docling、
  Docling worker失敗時の空結果、通常routeへの非介入を直接固定し、
  `_extract_pdf_override`へ切り出した。同時に抽出成功/部分成功のartifact statusが、
  欠落頁・出力文字数・retryable性・AI-TOC理由を正確に記録する契約を追加した。
  `_extract_pdf_chunks`は705行から685行、`index_from_zotero.py`の未到達文予算は
  558から549へ下げた。
- [x] **検証。** 既定suiteは`1,521 passed / 4 skipped / 5 deselected`、実資料取込baselineは
  `5 passed`。coverage付き既定suiteで追加契約が実行され、公開CLI import、compileall、
  fatal Ruff、function/lint/coverage各ラチェット、`git diff --check`も合格した。
- [x] **PDF gate decisionを純粋関数化。** 通常PDF抽出後の
  `disabled / keep / defer / local_ocr_exhausted / docling_escalation`を、構造復元可否、
  chunk有無、local OCR試行、fast-path gate、頁数、Mistral queue可否だけから選ぶ
  `_pdf_gate_plan`へ分離。全actionと、構造復元無効時にfast-path/queueの環境照会すら
  行わない短絡条件をfixtureで固定した。経験則・threshold・chunk境界は不変。
  `_extract_pdf_chunks`は685行から679行、同モジュールの未到達文予算は
  549から542へ下げた。coverage付き既定suiteは`1,530 passed / 4 skipped / 5 deselected`、
  実資料取込baselineは`5 passed`。
- [x] **Mistral deferの非正本commit境界を分離。** 実extractor・実DB無しの統合fixtureで、
  `blocked/awaiting_mistral_ocr_batch`のartifact payload、従来のcanonical qualityとchunkの保持、
  audit/provenanceだけのmanifest更新、inflightに限定した部分書込み清掃、gate reasonの優先順を
  固定し、`_defer_pdf_to_mistral`へ切り出した。`_extract_pdf_chunks`は679行から625行、
  同モジュールの未到達文予算は542から515へ下げた。coverage付き既定suiteは
  `1,536 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **OCR layer auditの結果処理を分離。** scan-derived textの実測前条件と、
  audit無効、同一sourceのcache hit、LLM一時障害のre-audit、原本読取障害の非retryable status、
  標本不足時のsearchableなquality-uncertain採用を、有料呼出し無しのfixtureで固定。
  `_audit_pdf_ocr_layer`へ切り出し、`_extract_pdf_chunks`は625行から553行、
  同モジュールの未到達文予算は515から493へ下げた。coverage付き既定suiteは
  `1,541 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **born-digital PDFの画像頁patchを分離。** text layerが正本の場合だけ適用し、
  Docling回復chunkの読順splice、quality再計算、worker失敗時の元chunk保持、文字0件でも
  「試行済みのfigure頁」として解決する既存契約をfakeで固定し、
  `_patch_born_digital_scanned_pages`へ切り出した。`_extract_pdf_chunks`は553行から499行、
  同モジュールの未到達文予算は493から482へ下げた。coverage付き既定suiteは
  `1,544 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **scan-derived OCRの欠落頁修復を分離。** 無文字・過少文字頁の選択は既存純粋helperを使い、
  attempted pageの古いchunkを全置換して読順に戻すこと、後段の破損文字修復と衝突しない
  `scanrepair` namespace、blank/empty page再計算、worker失敗時の元chunk保持をfakeで固定。
  `_repair_scan_derived_pages`へ切り出し、`_extract_pdf_chunks`は499行から450行、
  同モジュールの未到達文予算は482から469へ下げた。coverage付き既定suiteは
  `1,546 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **corrupted text page patchを分離。** garbledな旧chunkの全置換、読順splice、
  corruption内訳・ratioの再計算呼出し、worker失敗時の元chunkとquality保持を
  実extractor無しのfixtureで固定し、`_patch_corrupted_text_pages`へ切り出した。
  `_extract_pdf_chunks`は450行から402行、同モジュールの未到達文予算は469から457へ下げた。
  coverage付き既定suiteは`1,548 passed / 4 skipped / 5 deselected`、
  実資料取込baselineは`5 passed`。
- [x] **initial scan replacementを分離。** OCR layerの無いscanだけを対象に、
  Mistral Batchの非正本defer、Docling/Granite置換、source provenanceと
  OCR audit非適用タグの付与、local worker失敗時の空抽出をfixtureで固定。
  `_run_initial_scan_replacement`へ切り出し、`_extract_pdf_chunks`は402行から379行、
  同モジュールの未到達文予算は457から443へ下げた。coverage付き既定suiteは
  `1,551 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **empty PDFのgeneric Docling fallbackを分離。** PyMuPDFが頁数を取得したが
  chunkを返さず、scan replacementが先行していない場合だけDoclingを一度起動する。
  provenance付与、local OCR試行済み状態、worker失敗時の空抽出、頁数0の短絡を
  fixtureで固定し、`_extract_empty_pdf_with_docling`へ切り出した。`_extract_pdf_chunks`は
  379行から371行、同モジュールの未到達文予算は443から435へ下げた。coverage付き既定suiteは
  `1,554 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **post-audit scan replacementを分離。** 劣化・未検証OCR layerの測定後に、
  Mistral Batchならlocal engineを起動せずdefer、Docling/Graniteならsource provenanceと
  audit fieldsだけを置換後qualityへ継承する契約、worker失敗時の空抽出をfixtureで固定。
  `_run_post_audit_scan_replacement`へ切り出し、`_extract_pdf_chunks`は371行から352行、
  同モジュールの未到達文予算は435から421へ下げた。coverage付き既定suiteは
  `1,558 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **generic gateのDocling escalationを分離。** Doclingの正常採用とsource provenance付与、
  最小content gate不採用時のPyMuPDF chunk保持、worker例外時の元抽出保持、
  既存のquality-uncertain理由に`rejected`/`unavailable`を追記する契約をfixtureで固定。
  `_escalate_pdf_to_docling`へ切り出し、`_extract_pdf_chunks`は352行から300行、
  同モジュールの未到達文予算は421から399へ下げた。coverage付き既定suiteは
  `1,561 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **AI TOC fast path orchestrationを分離。** 同一mtime/sizeで確定したno-structure verdictは
  有料LLMを再実行せず継承し、acceptedならstructured chunkへ置換、rejectedなら元chunkを保持して
  status・body coverage・matched count・diagnosticsを記録する契約と、頁数thresholdの短絡をmockで固定。
  `_recover_pdf_outline_with_ai_toc`へ切り出し、`_extract_pdf_chunks`は300行から265行、
  同モジュールの未到達文予算は399から385へ下げた。coverage付き既定suiteは
  `1,565 passed / 4 skipped / 5 deselected`、実資料取込baselineは`5 passed`。
- [x] **PDF gate action dispatchを分離。** 純粋planの`disabled / keep / defer /
  local_ocr_exhausted / docling_escalation`を実行する境界を`_dispatch_pdf_gate_action`へ集約。
  disabledの明示qualityタグ、local OCR尽き時にDoclingを再実行しないことを追加固定し、
  既存fixtureでkeep/defer/escalationも再検証。`_extract_pdf_chunks`は265行から214行へ縮小。
  未到達文予算385とcoverage付き既定suite
  `1,565 passed / 4 skipped / 5 deselected`を維持し、実資料取込baselineは`5 passed`。
- [x] **通常PDFのpre-gate sequenceを状態化。** 個別fixtureが届いた初回抽出、initial scan置換、
  empty fallback、三種の頁修復、OCR layer audit、post-audit置換を、呼出し順を変えず
  `_prepare_pdf_for_structure_gate`と`_PdfPreGateState`へ分離。前者は129行、
  `_extract_pdf_chunks`は214行から113行になり、150行超ラチェットから外れた。
  150行超は17件から16件へ減少。未到達文予算385、coverage付き既定suite
  `1,565 passed / 4 skipped / 5 deselected`、実資料取込baseline`5 passed`を維持。

### 2026-08-10 埋め込み開始までのマイルストーン

到達点は、現行V3へ書き込まずに準備を完了し、`Setup.command`の`REBUILD`確認直前で
停止した **Ready to Embed** 状態とする。全件clean rebuild（抽出・chunk生成・BGE-M3埋め込み・
Chroma/FTS書込み）の実行は、このマイルストーンとは別の明示承認を要する。

優先度は、**必須**が埋め込み開始を遮るgate、**高**が必須gateと並行できるリスク低減作業を表す。

- [x] **M0（必須）: 埋め込みruntimeと安全機構のpreflightを通す**（2026-08-10）
  - 現行BGE-M3/MPSを合成3文で2回実行し、`3 x 1024`、vector norm
    `0.99999994`、最大差`0.0`を確認した。
  - embedder設定、pipeline互換性拒否、attachment batch補償、Chroma/FTS一致、HNSW実query、
    DB gate、実データ書込み防壁を含む対象52テストがpassした。
  - 保存済み16文書の再計算vectorが全件cosine `1.0`だった既存測定と合わせ、モデル空間の
    互換性には強い証拠がある。ただし保存済みfingerprintは変更せず、現V3も品質正本にしない。

- [x] **M1（必須）: `_index_library`の書込み前責務を決定的fixtureで固定して分離する**（2026-08-10）
  - まずattachment種別dispatch、次に抽出結果からpending batch・artifact status・manifest候補を
    組み立てる境界を棚卸しし、実extractor・実DBを使わないfixtureが届く順に1 seamずつ分離する。
  - flush、attachment別ID照合、post-index pending、失敗時補償の既存順序を変えず、抽出heuristic、
    OCR route、chunk境界には触れない。
  - **進捗1**: 強制Mistral採用とは分けた通常HTML/EPUB/PDF dispatchを
    `_extract_attachment_by_source_type`へ分離し、各routeが他extractorを呼ばないことと、
    PDFのdeferred結果を同一objectのまま返すことを合成fixtureで固定した。
    `_index_library`は1,104行から1,103行へ縮小し、function-size予算を採択した。
    対象59テスト、coverage付き既定suite`1,570 passed / 4 skipped / 5 deselected`、
    実資料取込baseline`5 passed`を確認した。次はpending候補の純粋組立を分離する。
  - **進捗2**: 抽出・coverage・structure検査を通過した1 attachment分を
    `PendingAttachmentCandidate`として副作用なしに組み立て、`PendingIndexBatch.add_attachment`で
    chunk列、manifest/status候補、delete対象、source/item keyを一括stageするようにした。
    重複IDは従来どおり候補段階では保持し、flush境界で処理する。empty、coverage rejection、
    quality-only、flush、post-index、補償の順序は変更していない。
  - `_index_library`は1,103行から1,092行へ縮小してfunction-size予算を採択した。
    対象16テスト、coverage付き既定suite`1,574 passed / 4 skipped / 5 deselected`、
    実資料取込baseline`5 passed`、compileall、fatal Ruff、公開import、function/lint/coverage各予算、
    差分検査を確認し、M1を完了した。
  - 完了条件: 対象契約テスト、coverage付き既定suite、`uv run pytest -m slow`、function-size/
    coverage/lint各品質予算、compileall、fatal Ruff、公開import、差分検査がpassし、縮小値を採択する。

- [x] **M2（必須）: 抽出・chunk境界を今回のrebuild世代向けに凍結する**（2026-08-10）
  - `_index_library`分割後、`pdf_extract.extract_chunks_from_pdf`の決定フェーズに既存の合成fixtureと
    実資料baselineがどこまで届くかを測り直す。届く責務の挙動不変分割だけは完了してよいが、
    614行全体の分割自体を埋め込み開始条件にはしない。
  - 実資料を読まずに決められないheuristic、OCR route、chunk境界変更へ到達した場合は実装せず、
    現行/候補の生成物、影響範囲、選択肢を提示する。
  - 完了条件: rebuild対象コードを固定し、同じ世代内でchunk本文・chunk IDを変える未解決変更が
    ないと明記する。抽出コード変更済み資料はclean rebuildで全件再抽出し、旧chunkを流用しない。
  - coverage付き既定suiteで`pdf_extract.py`は745 statements中541到達（73%）。本体を
    `init/TOC`、open/extract、fallback/OCR、page quality、集約/repeat、chunk emit、finalizeへ
    区切った到達率は順に82%、60%、6%、67%、84%、70%、28%だった。実資料baselineは通常の
    PDF/HTML/EPUB生成物を固定する一方、corrupted/OCR routeは決定性と費用のため対象外であり、
    chunk生成・fallback/OCR本体を安全に移動できる網ではないと再確認した。
  - 唯一十分に局所的な最終確定処理（重複chunk ID拒否、最終chunk本文の抽出欠陥検査）を純粋な
    `_finalize_pdf_output`へ分離し、入力qualityを変更せず同じchunksを返す契約を合成fixtureで固定した。
    `extract_chunks_from_pdf`は614行から607行へ縮小し、function-size予算を採択した。
  - 今回のrebuild世代では現行の抽出heuristic、OCR route、language別閾値、chunk ID形式、short
    chunk merge/rescueを凍結する。同じ世代内でchunk本文・chunk IDを変える未解決変更はない。
    P3のflat-PDF候補は実資料評価を要する次世代変更として扱い、今回の開始条件には含めない。
    clean rebuildでは全資料を現行コードで再抽出し、旧chunkを流用しない。
  - 最終確認は対象22テスト、coverage付き既定suite
    `1,576 passed / 4 skipped / 5 deselected`、実資料baseline`5 passed`。compileall、fatal Ruff、
    公開import、function/lint/doc/coverage各予算、差分検査もpassし、直接改善した
    `pdf_extract.py`の未到達予算だけを207から202へ採択した。

- [x] **M3（高・M1/M2と並行可）: 隔離collectionで埋め込みscale pilotを通す**（2026-08-10）
  - active V3とは別の一時data planeに、短文・長文・多言語を含む合成chunkをBGE-M3/MPSで書き、
    batch throughput、peak RSS、安定する`UPSERT_BATCH_SIZE`とHNSW sync条件を記録する。
  - 正常完走に加え、中断後の再開、途中upsert失敗の補償、close/reopen後のcount・ID集合一致、
    HNSW実queryを確認する。現V3、manifest、fingerprint、FTS孤立行には触れない。
  - 完了条件: clean rebuildに使うbatch設定、停止条件、概算所要時間・空き容量を再現可能な
    コマンドと測定値で残す。
  - `scripts/embedding_scale_pilot.py`を追加した。既定テストは明示`--fake`だけを使い、
    実モデルは`--real-bge`、出力先は一時planeを明示しない限り自動削除される。active V3と
    重なるdata plane/report pathはfail-closedで拒否し、HNSW環境値も実行後に復元する。
  - 60合成chunk・sync 100の比較ではbatch 8=`2.48 chunks/s`、32=`2.44`、128=`4.50`。
    batch 128・sync 10000は`4.60`で、peak RSSは864MB前後。300 chunkの確認値は
    `4.59 chunks/s`、peak RSS `900.53 MB`、close/reopen後300 IDs一致、HNSW query成功。
    暫定設定は`UPSERT_BATCH_SIZE=128`、bulk時`CHROMA_HNSW_SYNC_THRESHOLD=10000`とする。
  - batch 8・30 chunkの中断fixtureは8件書込み後に再開して30 IDsへ収束した。途中upsert失敗も
    旧vector/FTS行へ補償され、両storeのIDが一致した。再現例:

    ```bash
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/embedding_scale_pilot.py --real-bge --device mps --batch-size 8 --sync-threshold 10000 --chunks 30
    ```

  - 300 chunkからの単純外挿は約31.1時間・Chroma増分約7.49GB。ただし長文を意図的に多くした
    小規模pilotなので運用保証ではない。M4では現V3実サイズと空き容量からbackup・新世代を
    同時保持できることを改めて確認する。対象14テストとcoverage付き既定suite
    `1,572 passed / 4 skipped / 5 deselected`、compileall、fatal Ruff、各品質予算を確認した。

- [x] **M4（必須）: clean rebuildの実行前チェックリストを確定する**（2026-08-10）
  - M1〜M3の完了、worktree clean、対象commit固定、Zotero inventory dry-run、現在V3のbackupと
    読取確認、必要空き容量、indexing lock、BGE-M3/1024次元/正規化設定を確認する。
  - 有料LLM/OCRを無効のままにし、現V3への増分取り込み、fingerprint手修正、孤立FTS行の
    先行修復、保存済みchunkだけの再埋め込みを行わない。
  - 完了条件: go/no-go表が全項目goになり、実行コマンドとrollback点を提示して、
    `Setup.command`の`REBUILD`入力前で停止する。この状態を **Ready to Embed** とする。
  - `developer/embedding-rebuild-readiness.md`にgo/no-go表、実行入口、rollback点を固定した。
    rebuild runtimeは`4b58d6b18a07e4e10373ad17fb3dc7f698290923`。dry-run inventoryは
    590 items / 616 attachments（PDF 364、EPUB 208、HTML 44）で、canonical writeなし、
    legacy OCR reuse候補0だった。
  - `scripts/backup_v3_generation.py`を追加し、indexing lock保持中にChroma/manifestをcopy、
    lexical/relationsをSQLite backup APIでsnapshotした。rollback snapshotは
    `data/backups/pre-clean-rebuild-20260810-4b58d6b`（8,672,747,653 bytes）。別copyから
    Chroma 513,683、FTS 513,684、manifest 614を読め、SQLite quick checkも両方`ok`。
    既知のFTS孤立1行は修復せず、そのまま保存した。
  - backup保持後の空きは70.6GB。pilotのChroma増分見積7.49GBと現世代一式8.67GBのどちらにも
    十分で、lockは解放済み。Chromaのread-only health checkもrepairなしでpassした。
  - local `.env`の有料LLM/OCR feature 6種を0へ固定した。keyは保持しているが、AI TOC、OCR layer
    audit、query expansion、LLM summary/reference extraction、Mistral queueはいずれもoff。
    現runtimeはlocal BGE-M3/MPS/1024次元/normalizeあり、batch 128・sync 10000。
  - **Ready to Embed**。M5の明示承認までは`REBUILD`を入力せず、active V3への増分取込、
    fingerprint修正、孤立行修復、旧chunkだけの再埋め込み、有料callを行わない。
  - backup contract対象3テスト、coverage付き既定suite
    `1,579 passed / 4 skipped / 5 deselected`、compileall、fatal Ruff、公開import、
    function/lint/coverage/doc各予算、差分検査がpassした。M2で通した実資料baseline
    `5 passed`もこのrebuild runtimeの検証結果として維持する。

- [x] **M4.1（必須）: AI目次の負キャッシュを対象限定で再評価可能にする**（2026-08-11）
  - 同一mtime/sizeで保存済みの`insufficient_inferred_headings`／
    `insufficient_body_headings`を通常は従来どおり再利用し、明示
    `--refresh-ai-toc`時だけ迂回するようにした。独立したmanifest手術は行わず、通常の
    attachment commitが再評価結果へ置き換える。
  - `--force-reparse`と`--item`または`--attachment`を必須にし、PDF以外のsource type、
    Docling/re-OCR override、`--check-quality`、`--retry-failed`との併用をfail-fastで拒否する。
    構造復元またはAI目次featureがoffの場合も起動前に拒否する。通常運用は兄弟添付を
    巻き込まない`--attachment`を推奨する。
  - 実LLM無しのfixtureで、既定時は負キャッシュを維持し、refresh時はAI目次を1回呼んで
    accepted結果を採用し、cached markerを残さない契約を固定した。CLIの正・負組合せ、
    force reparseによるunchanged skip回避、attachment exact scopeも決定的テストで確認した。
  - 初回の実資料baselineがlocal `.env`変更後に1件差分になった。対象は全3頁でAI目次の
    最小30頁未満、`ai_toc_recovery_status`も無く、OCR-layer auditもoffだったためhosted callは
    発生していない。今後のfixture変更でもテストが有料機能を起動しないよう、baseline子プロセスで
    hosted ingestion feature 6種を強制offにする防壁と真偽テストを追加した。差分を読んだ結果、
    既存baselineが記録していたOCR-layer auditの
    `acceptable/measured`と標本情報4項目が`audit_disabled`になるだけで、chunk数・本文・ID・
    階層は不変だったため、gitignore配下のbaselineを採択した。
  - 対象93テスト、coverage付き既定suite
    `1,587 passed / 4 skipped / 5 deselected`、hosted feature強制off後の実資料baseline
    `5 passed`、compileall、fatal Ruff、公開import、function/lint/coverage各予算、差分検査に合格。
    `index_from_zotero.py`の未到達文上限385、150行超16件、lint 309件は悪化せず、品質予算の
    採択変更は不要だった。検証済みruntime `012ad35a06aadcca28fdc5941ac1cfb446b7a189`を
    readinessへpinし、Ready to Embedへ戻した。

- [x] **M4.2（必須）: reviewで見つかった稼働データ防壁とrefresh scopeを修正する**（2026-08-11）
  - embedding scale pilotの`--output`保護対象へ、設定済み`RELATIONS_DB_PATH`とSQLiteの
    `-wal`／`-shm`／`-journal`を追加した。report path検査はembedder生成・pilot directory作成より
    前に行い、拒否時に既存bytesが不変であることを失敗注入テストで固定した。
  - V3 backupはdestinationとsource Chromaを`expanduser().resolve()`した実パスで比較し、
    source Chroma自身または配下へのsnapshot作成をlock・directory作成・copytreeより前に拒否する。
    失敗時に再帰destinationが存在せず、source segmentが不変であることを固定した。
  - `--refresh-ai-toc`はparse時の明示filterだけでなく、Zotero discoveryと全scope filterの後に
    解決対象が非空かつ全件PDFであることを検証する。EPUB/HTML、mixed item、存在しないkeyを
    正本write前に拒否し、通常ingestionには影響しない契約を合成fixtureで固定した。
  - 対象42テスト、coverage付き既定suite
    `1,598 passed / 4 skipped / 5 deselected`、hosted-off実資料baseline`5 passed`、
    compileall、fatal Ruff、公開import、function/lint/coverage各予算、文書・差分検査に合格。
    refresh scopeの真偽テスト追加で`index_from_zotero.py`の未到達文上限を385から380へ下げた。
    active V3、rollback snapshot、孤立FTS行、有料LLM/OCR、rebuildには触れていない。
    検証済みruntime `4c8fffce8d491cb5a0f4d999b811fb2f7aab86ed`をreadinessへpinし、
    Ready to Embedへ戻した。

- [x] **M4.3（高）: embedding scale pilotの既存plane再利用を拒否する**（2026-08-11）
  - `--data-plane`が存在し、directoryでないか1 entryでも持つ場合は、embedder生成・Chroma open・
    計測開始より前にfail-fastとした。新規または空directoryだけを開始点とし、既存ID全件skipを
    全chunk処理済みthroughputとして誤報する経路を閉じた。
  - 再開検証は同じ`run_pilot`呼出し内で初回batchを書いた後にだけ行うため、開始時の空plane検査と
    両立する。fresh planeの完走後に同じpathで2回目を実行すると拒否され、初回countは3のまま、
    既存の中断・resume・補償・reopen・HNSW query契約も維持されることをfixtureで固定した。
  - 対象9テスト、coverage付き既定suite`1,599 passed / 4 skipped / 5 deselected`、compileall、
    fatal Ruff、公開import、function/lint/coverage各予算、差分検査に合格。計測済みM3は新規の
    temporary planeを使ったため、既存の`4.59 chunks/s`を無効にしない。品質予算の変更は不要。
    active V3、既存pilot/snapshot、有料機能、rebuildには触れていない。検証済みruntime
    `781f59b461f75a3f2c9f666dc3edc46a5cbfd750`をreadinessへpinし、Ready to Embedへ戻した。
  - 初回pushのCIは製品テスト`1,593 passed / 6 skipped / 9 deselected`を通したが、Linuxでは
    `pdf_extract.py`の未到達行が205、同じCI selectorのmacOS実測は202となり、coverage予算だけが
    失敗した。M2で旧上限207をmacOS値202へ採択した際の環境差なので、CI実測の205へ補正した。
    M2以前の207より厳しいラチェットは維持し、製品コード・抽出挙動・M4.3 runtimeは変更しない。

- [x] **M4.4（必須）: clean rebuildの不完全世代を公開せず、後段writerを排他する**（2026-08-11）
  - clean rebuildの抽出失敗・defer・manifest欠落検査をHNSW最終検証より前へ移した。開始時に
    永続化した`hnsw_validated=false`を失敗時に維持し、MCPはprocess lock解放後もその世代を
    vector/FTS fallbackを含む全検索入口で拒否する。server statusにも世代ready状態を表示する。
  - `rebuild_document_structure.py`の非dry-run全体を、indexer・re-OCR adoptionと同じ
    `data/indexing.lock`で囲んだ。relationsの構造更新とChroma metadata同期が検索・別writerと
    混在しない。dry-runは従来どおりcanonical writeもlock取得も行わない。
  - 合成clean rebuildで1添付を空抽出にして、例外後もHNSW validator未実行・manifest false・
    MCP拒否となることを固定した。構造CLIはwriter開始前から例外後の解放まで共有lockを保持する。
  - coverage付き既定suite`1,607 passed / 4 skipped / 5 deselected`、実資料baseline`5 passed`、
    compileall、fatal Ruff、公開import、function/lint/coverage/doc各予算、差分検査に合格。
    `_index_library`は1,092行から1,087行へ縮小してfunction-size予算を採択した。抽出heuristic、
    OCR route、chunk本文・ID、active V3、有料call、rebuildには触れていない。indexer code
    fingerprintは`sha256:f3f1ebbac3e383b0c94d22c696caaad45c62d7eabc8b169d0b96a9ae01f5eec5`。
  - reviewで見つかった監査report出力先の一般化された保護は埋め込み処理そのものではないため
    今回は実装せず、follow-up registerへ残した。現在の3出力先は全て`data/quality/`配下である。

- [x] **M4.5（必須）: Setupからrebuildへ保存済み設定を確実に渡す**（2026-08-11）
  - 811頁と正しく計測されたPDFが、保存後のlong=Mistralではなく変更前のGraniteで処理された。
    ウィザードのGranite可用性確認が旧`.env`をprocess環境へ読み込み、その後に保存した新設定を
    `load_dotenv_native`が上書きできないままrebuild childへ継承する経路を確認した。
  - userの明示変更でlocal `PDF_MISTRAL_TOC_QUEUE_ENABLE=1`。外部送信・DB書込み無しの診断で
    811頁は`engine=mistral`、`route=mistral_batch`、feature整合性pass。queue生成だけでは
    有料OCRを送信せず、Batch実送信・採用は別承認とする。
  - `env_utils.dotenv_values_native`へruntimeと同じ`.env`→`.env.policy`のprecedenceを集約し、
    `environment_with_saved_dotenv`が親process環境へ保存済み値を上書きする。DB lifecycleはindexer、
    structure rebuild、auditの全childへこの環境を明示的に渡す。親のlong=Granite/queue=0に対し、
    保存済みlong=Mistral/queue=1が両rebuild childで勝つ回帰テストを追加した。
  - 対象54件、compileall、fatal Ruff、差分検査に合格。既定suiteは`1,598 passed / 7 skipped /
    5 deselected / 8 failed`で、失敗は停止済み部分generationの`hnsw_validated=false`を読む5件、
    local Granite設定を隔離しないrouting 1件、既存lockテスト2件。M4.5対象テストは単独再実行も合格。
  - userが修正前にclean rebuildを33/618で停止し、その後の差分更新を353/619で停止したため、
    active V3はmanifest 352件・inflight 1件・`hnsw_validated=false`の未完成世代。lockは解放済みで
    MCPは拒否する。修正前設定で生成した部分世代は再利用せず、M5はclean rebuildを最初から行う。
  - M5直前の再検証で、以前記録したcomplete generationのrollback snapshotが実在しないことを検出。
    activeは既に検索不可なので正常世代を失うrebuildではないが、開始前状態を診断用に
    `data/backups/pre-m5-incomplete-20260811`へ一式退避した。Chroma/FTS 272,007行、manifest 352件、
    SQLite quick checkはいずれも`ok`。これは未完成世代へのrollbackであり品質正本ではない。

- [ ] **M5（必須・ユーザー承認待ち）: clean rebuildと全件埋め込みを実行する**
  - M4.5完了後の別作業。明示承認を得てからのみ実行し、完了後は
    `uv run python scripts/run_db_audit.py`でZotero・原本・DBの3監査を通す。
  - **開始時監視**: user承認後の初回clean rebuildは8/619で停止した。実ログのOCR layer audit
    `measured`から、保存済み`.env`がreadinessと逆に`OCR_LAYER_AUDIT_ENABLE=1`であることを検出。
    OCR layer auditを0へ戻し、この部分世代は再利用せずclean rebuildを最初からやり直す。
    query expansion、LLM summaries/reference extraction、Mistral OCRはuser確認により1でよい。
    再実行childは開始時environment固定のため前3機能は0のまま完走させ、後段で利用できるよう保存設定を
    1へ戻した。Mistral queue deferredは1件発生したが、Batch送信・採用は行っていない。

## Active

### 2026-08-09 事故: テスト実行が実 relations.db を消した

合成蔵書での in-process 取込テストが、データプレーンのうち `RELATIONS_DB_PATH` だけ
リダイレクトし忘れた。取込は「3件以外はZoteroから削除された」と判断し、実
`data/relations.db` から **574アイテム・205,538 citations・41,133 references** を消した。
同じ実行のチャンク側は `STALE_DELETE_MAX_RATIO` で同じ削除を拒否している。**同じ規則が
片方のストアにしか付いていなかった。**

- [x] **復旧は不要と判断（2026-08-09）。** サーバーに完全なコピーがあるため、そこから
  複製する。カービング（引用80%・参照82%・`item_citation_status` 11%）より完全。
  - **テストは実DBを必要としない。** DBが空のままフルスイート（CI 1,417 passed）・取込
    ベースライン（`-m slow` 5件）・構造復元の実コーパス照合（84冊）が通ることを実測済み。
    `tests/conftest.py` が `RELATIONS_DB_PATH` をテストごとの一時ファイルにするため、
    テストは構造的に実DBを見ない。構造復元が読むのは Chroma で、そちらは無傷。
  - 要約テーブルは**元から空**だった（ユーザー確認。404MB全体に `deepseek`/`gemini` が
    0件で裏付け）。当初「復旧不能」と報告したのは誤りで、失われていない。
  - 複製時: `data/relations.db` を直接上書きせず別名で置き、行数を確認してから入れ替える。
    入れ替え後に `scripts/run_db_audit.py`（非破壊）で現 Chroma 世代との整合を見る。
    サーバー側が古いと `source_fingerprint` の不一致が stale として報告される。
- [x] **防壁を入れた**（2026-08-09）
  - `tests/conftest.py`: `sys.addaudithook` で `data/` 配下への書き込みと `mode=ro` でない
    DB接続を例外にする。加えて `RELATIONS_DB_PATH` の既定をテストごとの一時ファイルにする
    （`db_relations.DB_PATH` はimport時に凍結するので、fixtureでは1インポート分遅い）。
  - **導入直後に既存の漏れを3件検出**: `citation_mapper` のデバッグログ、indexing lockの
    解放が取得時と別のパスを見ていた件、`test_attachment_batch_atomicity` が
    モック先を間違えて**実 lexical DB に書き込んでいた**件。いずれも修正済み。
  - `db_relations.purge_removed_items`: チャンク側と同じ fail-closed ガード
    （`PURGE_MAX_RATIO=0.05` / `PURGE_MIN_KEYS=10`、`force=True` で明示的な一括削除）。
    事故そのものを再現するテストを `tests/test_real_data_is_protected.py` に置いた。
  - 検査対象を「宣言したリスト」ではなく「実際の書き込み操作」にした。今回空振りしたのは
    リダイレクト検査が `IngestPaths` のフィールドしか見ていなかったため。


### 2026-07-30 全コードレビュー: 検出された欠陥の修正

`src/`全体＋Setup/Maintenance-Widgetから呼ばれるscriptsを5並列agentでレビューし、
明確かつ重大な瑕疵を検出（詳細はセッション記録参照）。利用制限による中断に備え、
1件直すごとにここへ進捗を反映してコミットする。

- [x] **F1: `reocr_adoption.py`のChromaロールバックフラグ順序**（2026-07-30）
  `adopt_prepared_reocr`が`collection.delete()`成功後・`upsert()`失敗時に
  ロールバックせず、チャンクが永久消失する。src/reocr_adoption.py:154-203
- [x] **F2: `docling_extract.py`の破損ページzoneタグ付け**（2026-07-30）
  `_patch_pages_with_docling_ocr`が`corrupted_unresolved`プレースホルダーに
  `zone="body"`を付けて索引化し、検索・要約にゴミ文字列が混入する。
  src/docling_extract.py:721-736
- [x] **F3: `rag_mcp_server.py`の`search_items` FFIデッドロック＋品質フィルタ欠落**（2026-07-30）
  `rag_search`/`_hierarchical_search_v2`にある「クエリ埋め込み事前計算」共通化を
  `search_items`にも適用し、`retrieval_policy_allowed`フィルタも揃える。
  src/rag_mcp_server.py:1630-1741
- [x] **F4: `verify_against_source.py`の読み取り失敗fail-open**（2026-07-30）
  ソースPDFが読めない場合、監査结果から除外されて`passed: true`のまま通過する。
  scripts/verify_against_source.py:132-161
- [x] **F5: `index_from_zotero.py`の削除失敗の握りつぶし**（2026-07-30）
  `_delete_by_attachment_keys(strict=False)`の例外が呼び出し側の空`except`で消え、
  削除失敗でも成功扱いでmanifestから孤立キーが消える。
  src/index_from_zotero.py:230-246,1669-1674
- [x] **F6: `rag_mcp_server.py`のグローバルChromaクライアント状態の排他制御**（2026-07-30）
  `_reset_col`/`_col`がロックなしで並行呼び出しされ得る。src/rag_mcp_server.py:232-508
- [x] **F7: `run_mistral_ocr_batch.py`の`create_job`冪等性チェックポイント**（2026-07-30）
  課金ジョブ作成後に状態保存前でクラッシュすると再実行で重複課金が起こり得る。
  scripts/run_mistral_ocr_batch.py:191-211
- [x] **F8: `item_vectors.py`のアイテム単位キャッシュ無効化**（2026-07-30）
  再取込後も古い埋め込みベクトルがキャッシュされ続け、`related_items`が古い結果を返す。
  src/item_vectors.py:44-99
- [x] **F9: OCR系extractorの`ocr_pages`/`missing_pages`集計を共通化**（2026-07-30）
  yomitoku_extract.pyを修正（実際にchunkを産出したページのみ`ocr_pages`に計上）。
  rapidocr_extract.pyは調査の結果ndlocrと同じ「`ocr_pages`=試行ページ、
  `missing_pages`は別途`pages_with_text`から算出」という設計済みの規約に
  従っており、ゲートは`missing_pages`しか見ないため実害なし。変更不要と判断。
- [x] **F10: `db_relations.py`の`resolve_work()`曖昧一致の決定性**（2026-07-30）
  `resolve_work()`を全候補走査＋最高スコア採用に変更。`is_owned_work()`は
  真偽値のみを返す関数のため（どのレコードが一致したかは無関係）調査の結果
  変更不要と判断。
- [x] **F11: `chunk_store.py`のCHROMA_DIRパス解決バイパス**（2026-07-30）
  `DEFAULT_CHROMA_DIR`に`.expanduser()`を追加。加えて`audit_v3_cutover.py`に
  `--chroma-dir`を新設し、全chunk_store呼び出しに明示的に受け渡すよう変更
  （`run_db_audit.py`からも渡すよう更新）。デフォルト頼みをやめ、
  `v3_data_plane.chroma_dir()`が唯一の解決経路になるようにした。

これで今回のレビューで見つかった11件すべてに対応完了。

### Phase 0: ゼロ再構築前の取り込み完全性修正

依存順: `Z0` → (`Z1`, `Z2`, `Z3`) → `Z4` → `Z5` → `Z6`。相互に独立する
extractor修正は並行実装する。修正完了まで埋め込み・正本DB再構築は行わない。

- [x] **Z0: source coverageの共通契約と回帰fixtureを定義する**（2026-07-29）
  - PDF page / EPUB spine / HTML EOFを
    `expected_units / attempted_units / text_units / blank_units / failed_units / truncated`
    で表現する。
  - 説明不能な欠落を含む部分成功をcanonicalへ渡さない純粋validatorを追加する。
- [x] **Z1: PDFページ例外・反復ヘッダ除去の欠落経路を閉じる**（2026-07-29）
  - `load_page`/text抽出例外を真正な空ページと分離し、再試行またはfail-closedにする。
  - `page`の前ページ参照を防ぎ、除去で全滅したページを成功扱いしない。
- [x] **Z2: NDLOCRの実出力ページcoverageを正しく報告する**（2026-07-29）
  - render済み、JSON出力済み、本文あり、missingを別々に記録する。
  - 欠落JSONを全ページ処理済みと偽装せずlocal OCR gateで拒否する。
- [x] **Z3: HTML/EPUBの部分欠落を検出・拒否する**（2026-07-29）
  - HTMLのサイズ打切りとcase-insensitiveなstyle/script閉じタグを修正する。
  - EPUBをOPF spine期待集合と照合し、章例外・image-only/mixed spineを記録する。
  - 少量DOMテキストだけでfixed-layout OCR fallbackを回避できないようにする。
- [x] **Z4: インジェスト成功判定をcoverage validatorへ一本化する**（2026-07-29）
  - `pages_without_chunks`を記録するだけで`success`になる経路を廃止する。
  - extractor固有のqualityを共通coverageへ正規化し、不完全結果は書き込まない。
- [x] **Z5: clean rebuildを旧成果物から独立させ、保存境界を整理する**（2026-07-29）
  - `--rebuild`ではlegacy OCR/chunk/manifest/summaryを再利用しない。
  - `extract → validate → prepare → write → verify`へ限定的に分割する。
  - 書込み前後のID集合・attachment/item identity不変条件を一箇所へ集約する。
- [x] **Z6: 構造・検索・citationの到達性と構築前gateを完成する**（2026-07-29）
  - node/zone/policy同期、複数添付item、検索後段filterのunderfillを修正する。
  - citation mapperをactive collectionへ固定し、世代変更時にcacheを破棄する。
  - Zotero/manifest/Chroma/FTS/source coverage/node到達性の全gate合格を再構築条件にする。
- [x] **Z7: 実資料の非書込みスモークテストを行う**（2026-07-29）
  - PDF 2件・HTML 2件・EPUB 2件を、埋め込み・DB更新なしで抽出する。
  - 構造化EPUBはDOM本文が取れた時点で直行し、表紙・ロゴ・挿絵をOCRしない正本workflowを
    再確認。短いtitle/colophon spineをchunk下限で全損させず、画像のみのspineは
    `ignored_image_spines`として明示する。OCRは全ページ画像の固定レイアウトEPUBだけに限定。
  - PDF 1件・HTML 2件は直接抽出合格。234ページPDFは表紙1ページだけを未回収として
    fail-closedに検出し、部分抽出を成功扱いしないことを確認。
  - 埋め込み・canonical DB再構築は未実施。
- [x] **Z8: AI・OCR外部経路を実資料で非書込み検証する**（2026-07-29）
  - AI目次: outlineなし312ページPDFでaccepted、本文coverage 100%、構造化率99.34%。
    p9/p25/p261のIntroduction/Chapter 1/References見出し位置を原画像と照合。
  - AI構造要約: 英語2節は全8文のevidence検証を通過（discard 0）。日本語資料は3 nodeを
    実LLMで生成し、主題・日韓差・階級/政治・復讐/管理の論点を目視確認。DB保存関数は隔離。
  - Mistral Batch: 実スキャン1ページで1/1頁、7,595文字、12 chunks、原画像5箇所と読順一致。
    固定レイアウトEPUB `CAXCWCQB` 130頁も実Batch完走（job
    `b4d15390-6b6b-4d17-9da1-38e95f0c65c1`）。短いOCR頁の全損を修正し、空応答の図版頁は
    `quality_uncertain`なnon-text markerにして、309 chunks・130/130 spine coverage合格。
  - スキャンPDF Docling: 抽出後の`torch.mps.empty_cache()`がSIGSEGVする実バグを修正。
    同一persistent workerで2回連続、各13 chunks・1/1頁coverage合格。
  - 固定レイアウトEPUBのRapidOCR/Docling部分出力を文字数だけで採用しないstrict page-text
    gateを追加。Rapid空10頁のうち9頁に可読文字があることを目視し、Mistral fallbackへ送る。
  - 最終目視QA後の全テスト `870 passed, 2 subtests passed`。外部成果物はscratchのみで、埋め込み・
    canonical DB・manifestへの書込みは未実施。

### サーバー再構築の確定手順

- [x] **V3唯一化とサーバーDB構築を完了する**（2026-07-30、直後の項目で置き換え）
  - 旧collection・旧manifest・旧FTSへのruntime rollbackを廃止し、V3以外の設定をfail-closedにする。
  - ~~`Setup.command` / `setup_wizard.py --server` は設定だけを行い、DB構築・埋め込み・有料APIを実行しない。~~
    （2026-07-30 ユーザー判断で撤回。Setup自身がDB構築を案内・実行する形に変更。詳細は次項。）
  - ~~`Server-Database-Workflow.command` を `1) DB再構築 → 2) Zotero/原本/DB監査 →
    3) 有料階層要約 → 4) 要約監査` の順に別実行する。~~（同ファイルは廃止。次項参照。）
  - DB世代gateがなければ有料要約のAPI呼出しを開始しない、という制約自体は維持
    （`scripts/run_db_audit.py`が作成するgateに変更なし）。Custom設定でAI目次fast pathは
    DB構築時でも課金し得るため、必要に応じて明示的に無効化する。
- [x] **運用スクリプトを`Setup.command`/`Maintenance-Widget.command`の2本へ集約する**（2026-07-30）
  - `Server-Database-Workflow.command`を廃止。理由: 「初回構築」と「その後の運用」しか
    実際には無く、この2つには元々自然な置き場（Setup/Maintenance）があった。危険な操作
    （`--rebuild`・全件要約の一括課金）はファイルを分けて守るのではなく、個別の入力確認
    （`REBUILD`/`SUMMARIZE`手打ち）で守る形に変更（ユーザー判断）。
  - フェーズ2（Zotero照合＋原本照合＋DB完全監査＋gate作成）を`scripts/run_db_audit.py`に
    1本化。Setup（構築直後）・Maintenance-Widget（日常項目）の両方がこれを呼ぶ。
  - `Setup.command`: 設定保存後に`db_lifecycle.existing_database_state()`でDB有無を判定し、
    真の初回は`REBUILD`確認を省略、既存DBがある状態でのプロファイル変更時は確認を必須のまま
    維持（`db_lifecycle.run_rebuild()`/`run_audit()`を呼ぶ。DB構築・監査ロジック自体は
    `src/db_lifecycle.py`に切り出し、対話UIだけ`scripts/setup_wizard.py`側に残した。
    実行主体は`uv run src/index_from_zotero.py --rebuild`等へのサブプロセス呼び出しで、
    フェーズ1〜2のように別の`.command`ファイルへシェルアウトすることはなくなった、の意）。
  - `Maintenance-Widget.command`: 項目「DBを監査する」を追加。非破壊・無料なので既存の
    差分更新・引用ネットワーク更新と同じ既定onの区分に入れ、既定値は前回合格gateの有無で
    自動判定（無い/失効していれば既定yes、最新なら既定skip）。旧フェーズ3・4
    （全件要約一括生成・要約監査）も「全件要約を一括生成する」項目としてオプトイン統合
    （`SUMMARIZE`手打ち確認、既定off、auto-approve対象外）。
  - `docs/`・`README.md`・`TASKS.md`内の旧ファイル参照を更新。

### Phase 3: V3並行再取込とカットオーバー監査を完走する

- [x] ~~**V3全件再取込を小分けで実行する**~~ (2026-07-28)
  - manifest 586件（EPUB 200 / PDF 342 / HTML 44）。全件cutover監査が521/521で通過している
    ことが完了の根拠（監査は全legacy itemのV3カバレッジを要求する）。
  - `INGEST_STRUCTURED_V3_ENABLE=1`で`--limit`を使い、item単位transactionで再開可能なバッチとして実行する。
  - 各バッチ後にmanifest件数、V3 Chroma件数、FTS件数、artifact失敗/再試行件数を照合する。
  - OCR由来PDFは既存テキストをV3境界へ再構成し、再OCRは専用queueへ分離する。
  - テストbatch: 3件成功（EPUB 1・PDF 2）。ingestion code path・metadata stamping確認済み。
  - **`--source-type` filter 追加**: 重いscanned PDFに阻まれないようepub→html→pdfの順で処理可能に。
  - **RapidOCR semaphore leak**: macOSでDoclingのRapidOCRがsemaphoreをリーク、`--limit 3`以下推奨。
  - **flushごとmanifest保存**: クラッシュ時の進捗保全を追加。
  - 2026-07-23: AI目次fast pathの初期本番rolloutを含むPDF 3件×4 batch（計12件）が
    extraction失敗0・各回HNSW query smoke test成功で完了。走査位置は62/342添付まで進行。
    完了済み添付はmtime/fingerprint一致でskipされ、再埋め込みされていない。
  - 2026-07-23 17:23時点: supervisor batch 4が実行中。走査位置132/342、
    `VJJ9HRZ6`はAI目次coverage 100%で908 chunksを抽出し、埋め込み書込み中。
    RapidOCR安定性のため引き続き`--limit 3`で実行する。
  - 引き継ぎ資料: `dev-notes/current/66_v3_batch_handover.md`
- [x] ~~**AI目次gate不合格PDFをMistral OCR専用バッチへ送るルートを作成する**~~（2026-07-27。スキャンPDFのOCR層なし／stage-2不合格も30頁基準で同じ非正本Batch defer契約へ統合）
  - AI目次fast path不合格時は通常PDFバッチ内でDoclingへ自動fallbackせず、既存index・
    manifestを変更しないままスキップする。
  - item/attachment、AI目次の不合格reason・diagnostics、ページ数、言語、source fingerprintを
    永続的な候補状態へ記録し、通常再開時に同じPDFを無限再試行しない。
  - 候補状態からMistral OCR用JSON queueを決定的に生成し、item指定・limit・dry-run・再開を
    サポートする。通常の`--reocr-candidates`と混同しないreason/provenanceを保持する。
  - （当時の仕様）資料単位の除外タグを確認した。現在このタグ機構は撤去済みで、クラウド利用は
    機能フラグと明示承認で管理する。
  - Mistral結果は既存canonicalへ即時上書きせず、ページcoverage・文字量・言語・構造・
    hallucination gateを比較してからitem単位で明示採用する。
  - 候補生成、通常batchでのskip、再実行時skip、cloud policy拒否、Mistral失敗、品質gate不合格、
    明示採用・rollbackをfixtureで検証する。
  - 2026-07-23: 通常batchでのdefer、artifact status永続化、source stat一致時skip、専用JSON
    queue生成、`target_engine=mistral_ocr` dispatchを実装。
  - 2026-07-23: 公式Mistral Batch API（JSONL upload → `/v1/ocr` job → status再開 →
    output回収）を実装。結果はsource fingerprint、全ページcoverage、ページ重複、最低文字量、
    gibberish、反復artifactを検査し、合格分だけ非正本の採用queueへ出力する。採用queueは
    既存`--reocr-candidates`経路でV3正本へ書けるため、OCR APIの二重呼出しは発生しない。
  - 2026-07-23: 合成PDF 1件の実API smokeを実施。Batch用file uploadは成功したが、
    job作成がMistral APIの`402 Payment Required`で拒否されたため、非同期完走確認は
    アカウントのBatch利用・課金状態を解消後に再開する。upload後/job作成前の失敗でも
    `input_file_id`を保存し、再試行時に二重uploadしないよう修正済み。
  - 2026-07-23: 課金有効化後に同じ合成PDFで再試験し、`RUNNING → SUCCESS`、成功1・失敗0、
    output回収、品質gate合格まで実APIで確認。Batch応答は本文Markdown 8,156文字を返す一方
    `blocks=[]`だったため0チャンクになる問題を検出し、Markdown block fallbackを追加。
    保存済み実応答の再生で14チャンク・見出し1件を生成し、関連テスト19件成功。
  - 中断された`H5B2EANF`の部分書込み（Chroma 1,024 / FTS 896）を新ルートで清掃し、
    Chroma 0 / FTS 0 / inflight解除を確認。210ページのMistral候補としてqueue化済み。
  - 残り: 実候補でBatchを送信・回収し、品質gateレポートを確認してから明示採用する。
    canonical書込み失敗時のrollback fixtureも追加する。
    詳細: `dev-notes/current/72_pdf_routing_mistral_queue.md`
  - 2026-07-27: 通常PDFのRapidOCR/NDLOCR先行routeを廃止。スキャンPDFはOCR層なし、または
    stage-2品質gate不合格なら、30頁未満はDocling、30頁以上は明示有効なBatch queueへ
    deferする。混在レイアウトとRapidOCRの短行チャンク爆発を避けるため。固定レイアウトEPUBと
    明示re-OCRは変更しない。
- [x] ~~**GROBIDを学術論文PDF向け構造・引用抽出器としてpilot評価する**~~ (2026-07-23)
  - 対象はZotero `itemType`が`journalArticle` / `conferencePaper` / `preprint`のPDFに限定し、
    書籍・既存処理済みPDFの再埋め込み条件にはしない。
  - 固定3〜5資料で現行Doclingと同じPDFを処理し、見出し・段落順、参考文献分割、書誌field、
    本文中引用marker→参考文献link、処理時間、失敗率を比較する。
  - GROBID TEIを既存V3 block/node/reference契約へ変換するadapter案と、サービス停止・timeout・
    malformed/inconsistent TEI時に現行PDF routeへ戻るfail-closed条件を確認する。
  - 採用条件を満たした場合のみ、新規・未処理の対象種別PDFでGROBIDをpipeline候補に追加する。
    既存埋め込みはそのまま維持する。
  - GROBID 0.9.0/OpenJDK 21を隔離環境で実測。英語3件は見出し・参考文献・本文中引用linkが
    有望、日本語1件は見出し/参考文献0で不採用。全4件HTTP 200、1.27〜8.32秒。
  - 結論: canonical chunk抽出は置換せず、英語学術論文の構造・参考文献・引用linkを補強する
    optional enrichmentとして採用候補にする。詳細: `dev-notes/current/73_grobid_scholarly_pdf_pilot.md`
- [x] ~~**GROBID英語学術論文enrichmentをpipelineへ追加する**~~ (2026-07-23)
  - Zotero `itemType`が`journalArticle` / `conferencePaper` / `preprint`かつ英語の新規・未処理PDF
    だけを対象にし、既存処理済み資料を再埋め込みしない。
  - local REST client、timeout/health check、TEI parserを隔離adapterとして実装し、header候補、
    section evidence、`biblStruct`、本文`ref[type=bibr]` linkを既存V3契約へ変換する。
  - GROBID停止、invalid TEI、body/section空、引用link異常時は現行pipelineを継続し、embeddingを
    blockしない。日本語その他の言語にはrouteしない。
  - TEI fixtureによるunit test、service integration test、同一source再開・provenance testを追加する。
  - 埋め込みtransactionから分離した`run_grobid_enrichment.py`を実装。既定dry-run、item/limit、
    PDF SHA-256+processor versionによる再開skip、失敗非retryableを実装した。
  - GROBID TEIのreference、著者、年、DOI、container、本文citation marker linkをparseし、
    既存`reference_review_queue`へreview-onlyでstageする。works graphへ直接書かない。
  - 実論文`FRIZY8BS`で9 references、4/4 citation linksを保存し、同fingerprint再実行がservice
    停止中でもskipされることを確認。関連19テスト成功。
- [x] ~~**GROBID enrichmentの運用方法を確定する**~~ (2026-07-28)
  - **実バグ発見**: 唯一の入口`scripts/run_grobid_enrichment.py`が実行直前に
    `os.environ["GROBID_ENRICHMENT_ENABLE"]="1"`で**flagを無条件に上書き**していた。
    flagは装飾でしかなく、「有効なのにserviceが停止している」という最も起きやすい
    運用ミスをどこも検出しなかった。上書きを廃止し、flag offまたは
    `verify_enabled_features()`が問題を返す場合は1件も処理せずexit 2。
  - `feature_gates`へ登録。GROBIDは鍵を持たないので「設定済み」＝「起動中」であり、
    判定はhealth probe（`/api/isalive`、timeout 2秒、プロセス内memo化）しかない。
    `FEATURE_REQUIREMENTS`は**有効な機能しか`available()`を呼ばない**ので、既定0の環境では
    HTTPが1回も出ない（テストで固定）。診断snapshotにもprobeを入れない。
  - 運用: launchd常駐ではなく手動起動。health checkはworker起動時のみ。実行は埋め込み直後
    ではなく`--limit`分割の全件backfill 1回＋以後は手動追い込み（SHA-256と
    `grobid:0.9.0-crf`のskipで差分のみ）。詳細は`dev-notes/current/84_grobid_and_epub_fallback.md`。
  - 以下は当初の設計方針（維持）:
  - 基本方針: GROBIDをS2引用更新pipelineのローカル前処理として位置付ける。
    `PDF埋め込み → GROBID抽出 → reference照合/審査 → S2同定・外部引用network更新`の順にする。
  - GROBIDの参考文献原文・本文中引用位置は一次証拠として保持し、S2のpaper ID・正規化書誌・
    被引用情報で上書きしない。GROBID↔S2対応にはconfidence、照合根拠、resolver versionを保存する。
  - DOI一致を最優先し、DOIなしはtitle・author・yearで候補検索する。高信頼一致だけ自動確定し、
    曖昧一致・複数候補・書誌矛盾は`reference_review_queue`へ残す。
  - 実行タイミングを、埋め込みbatch直後・日次maintenance・全件完了後の一括backfillのどれに
    するか決定する。埋め込みtransactionとは分離し、GROBID障害で索引作成を止めない。
  - GROBID serviceの起動・停止・health checkを手動、Maintenance UI、launchd等のどこで管理するか
    決定し、OpenJDK/GROBID version・モデル・設定fingerprintを固定する。
  - 新規・未処理だけを対象にするか、既存の英語学術論文も再埋め込みなしで段階的backfillするか、
    item/limit/優先順位と所要時間を見積もって決定する。
  - `reference_review_queue`へ入った候補の審査、承認後のworks graph反映、本文citation markerと
    既存chunk IDの対応付け、未対応markerの扱いを運用手順として定義する。
  - timeout、invalid/低品質TEI、0 references、service停止、version変更時の再試行・skip・rollback・
    ログ保持期間を決め、通常の`--retry-failed`と混同しない専用再試行手順を文書化する。
  - 日本語その他の非対象言語を誤処理しない監査と、削除済みZotero itemに属するGROBID派生候補の
    purge方針を決定する。
- [x] ~~**非標準・固定レイアウトEPUBのフォールバックを実装する**~~ (2026-07-28・実装済みを確認)
  - 実データ検証: manifest上のEPUB **200件すべてが索引済み、チャンク0件は0件**。
    engine内訳は`epub_dom` 192 / `epub_dom_leaf_fallback`のみ3・混在2 /
    `ndlocr-lite_epub_fixed_layout` 2 / `rapidocr_epub_fixed_layout` 1。
  - note 74の5件は全て回収済み（XASKBF88 138 / EI7JN68R 183 / CAXCWCQB 1,110 /
    CCHED4LQ 1,474 / BMKYYFCZ 1,088 チャンク）。固定レイアウト3件は`epub:spineN` locatorへ復帰。
  - **feature gateには載せない**: 外部リソース不要で、失敗時は既存経路へ落ちる。
    local OCR側に既にavailability判定があるため二重switchになる。
  - 残差は`CAXCWCQB`と`4CTI73FQ`のstructure_v3が`flat_fallback`である点のみ。本文欠落ではない。
  - 以下は当初の実装方針（達成済み）:
  - `XASKBF88` / `EI7JN68R`はSAGE系のleaf `div`本文を抽出するDOM fallbackを追加し、
    約70,990 / 87,819文字の本文を構造付きで回収する。
  - `CAXCWCQB` / `CCHED4LQ` / `BMKYYFCZ`は130 / 268 / 391ページ画像の固定レイアウト
    EPUBとして判定し、OPF spine順の画像を既存PDF OCR routerへ渡す。
  - 元EPUB・派生ページ・OCRページのfingerprint/locator対応、RTL、EPUB目次→spine対応、
    全ページcoverage、gibberish/repetition gateを保持する。
  - 実行中PDF batch完了後にコード変更し、まず該当5件だけ再処理する。既存成功EPUBの
    再埋め込みは行わない。詳細: `dev-notes/current/74_epub_fallback_design.md`
  - 2026-07-23: OCRのないPDFと固定レイアウト画像EPUBに共通のlocal OCR routerを追加。
    英語・その他はRapidOCR、日本語はNDLOCR-Liteの1種類ずつに固定し、全ページcoverage・
    最低文字量・gibberish・反復・timeout gate不合格時だけDoclingへfallbackする。
    EPUBは派生PDFのOCR後に元の`epub:spineN` locatorへ決定的に戻す。
  - 2026-07-23: 画像EPUB 3件（`CAXCWCQB` / `CCHED4LQ` / `BMKYYFCZ`）を
    `data/quality/image-epub-local-ocr-queue-v3.json`へ再取込対象として登録。
    V3埋め込み担当へ、既存inflightの整合性確認後にこの3件をitem単位で処理するよう追加済み。
- [x] ~~**Granite-Docling MLXを英語スキャン向け隔離workerとして追加評価する**~~ (2026-07-23)
  - 固定英語4資料pilotは平均+0.094997。ただし表・数式は-0.060000。
  - 50ページ英語スキャンはGranite 171.258秒、標準75.049秒でGraniteが約2.28倍遅い。
    速度目的の全面移行は行わず、標準Doclingの構造gate失敗時の選択的fallback候補とする。
  - 本番venvとはTransformers要件が衝突するため、専用venv/processから構造化JSONを返す。
  - 長文hallucination、末尾欠落、表routeを確認してからfallback実装を判断する。
  - 50ページ連続試験は50/50ページを両方式で完走し、末尾ページまで出力を確認。ただし
    Graniteは標準Doclingより約2.28倍遅く、長文ground truthなしでは追加文字の正否も
    確定できないため、現時点ではfallback workerを実装せず評価完了とする。
  - 表・数式fixtureでは標準Doclingを明確に下回るため、この資料種別をGraniteへrouteしない。
  - 再現テスト3件成功。将来、標準Doclingの構造gate失敗が実運用で蓄積した場合のみ、
    隔離worker実装を新規タスクとして起票する。
  - 詳細: `dev-notes/current/68_granite_docling_mlx_bakeoff.md`
- [x] ~~**失敗itemを理由別に回収する**~~ (2026-07-21)
  - `failed/retryable`を`--retry-failed`で再実行する。
  - `empty / blocked / degraded`を混同せず、未解消item keyとreason codeを一覧化する。
  - 新規script `scripts/list_artifact_status.py`: --unresolved-only / --retryable-only / --item で照会。
- [x] ~~**全件cutover auditを実行する**~~ (2026-07-28)
  - `passed: true` / 521件中失敗0 / global failures 0。同日朝の時点では428件が失敗していた
    （`stale_structure_fingerprint` 423 + `missing_v3_item` 5）。
  - 削除済み5件（Zoteroが404を返す）は`--exclude-item`で除外する。この5件はlegacyにのみ残る。
  - 構造状態: recovered 257 / exact 171 / flat_fallback 112 / unavailable 18。
  - **訂正**: 本日の監査結果JSONはリポジトリに保存していない（scratchpad出力のみ）。
    監査JSONはZotero識別子を含むローカル生成物としてGit追跡対象外にした。
    再現するには`--exclude-item`5件付きで再実行すること。
  - **未了分は下の2項目へ分離した**（監査の実行と、その結果の目視レビューは別作業）。
- [x] **EPUB・outline PDF・無構造PDF・論文を各3件以上目視確認する**（2026-07-29）
  - EPUB: `5PND4GEQ`（通常DOM）、`4CTI73FQ`（縦組leaf fallback）、
    `CAXCWCQB`（固定レイアウト130頁）を開始・中間・終端で照合。前2件の旧DBのspine順/
    見出し欠落は現コードで解消済み。固定レイアウトのRapidOCRに単語連結・読順・誤読を確認し、
    Latin単語境界欠落gateを追加してRapidOCR→Docling→Mistral queueへfail-closedにした。
  - outline PDF: `BPCMHQ66`、`X2CBUIHI`、`AA6WGTQU`を計20頁以上目視。狭い段間と片側1 block
    の二段組順、同一頁内TOC遷移、BOM/節番号付きReferences、zero-width文字による文字化け誤判定、
    頁番号と結合した反復footerを修正。再抽出で全件page coverage合格。
  - 無構造PDF: `AHPZ6SCS`、`AE28ZUN8`、`IMBFR28G`を確認。前2件はAI/metadata見出しと
    本文・References・Indexが一致。スキャン`IMBFR28G`の旧OCR破損を確認し、`scanned_no_text`
    provenanceを再OCR候補に残すgateを追加。
  - 論文: `FRIZY8BS`、`BPCMHQ66`、`XHMT88V7`の各3頁（先頭・中間・終端）を原画像と照合。
    全頁coverageは合格し、二段組修正後は左右列順・References遷移・日本語本文/図版captionが一致。
  - 目視QAで見つけた修正を含む全テスト: `870 passed, 6 warnings, 2 subtests passed`。
    埋め込み・canonical DB・manifestへの書込みは未実施。
- [x] **サーバー再構築と有料階層要約を段階実行に分離する**（2026-07-29）
  - `Server-Database-Workflow.command`を追加し、DBゼロ再構築、DB完全監査、階層AI要約、
    要約・要約索引監査を同一runでは選べない4フェーズに分離。
  - `audit_v3_cutover.py --new-only`の合格レポートをmanifest、pipeline config、
    Chroma/FTS chunk ID、全文書構造のfingerprintへ結び付けた。監査後にDBが変わると
    `build_structure_summaries.py --mode llm`はAPI呼出し前に停止する。
  - `audit_structure_summaries.py`でsummary status、source/prompt fingerprint、空/meta要約、
    DBのsearchable要約IDと`__sum_node` IDの完全一致を検証。
  - 日常MaintenanceでもDeepSeek要約とMistral Batchをauto-approve対象外に変更。
  - V3唯一化・セットアップ再設計・外部監査gate封印後の全テスト
    `906 passed, 6 warnings, 2 subtests passed`。
- [x] ~~**active collection切替の実行手順を確定する**~~ (2026-07-23)
  - 全件監査pass後に、active Chroma / FTS / manifestをV3へ同時切替した。
  - `.env`で`CHROMA_COLLECTION=zotero_paragraphs_v3`、`MANIFEST_PATH=data/manifest_v3.json`、
    `LEXICAL_DB_PATH=data/lexical_v3.sqlite3`、V3 ingestion/hierarchical retrievalを有効化。
  - 当時はlegacy collection / manifest / FTSを一世代保持した。このrollback方針は撤回し、
    現在はV3バックアップまたは原本からの再構築を用いる。

### 削除item・孤児レコードの整理（2026-07-27 完了）

未解消3件の調査から、purge経路の実バグ2件が判明した。**未解消は0件になった。**

- [x] ~~**削除済みitemのpurge**~~ (2026-07-27)
  - `scripts/purge_orphans.py`（dry-run既定）。Zoteroへ**item単位で直接照会し404のみを削除根拠**とし、
    それ以外のエラーは削除しない（ネットワーク断を「削除済み」と読まないためfail-closed）。
  - 削除5件。`RTVZVXT8`の**1,897チャンクをChroma・FTS双方から除去**し、構造5・ノード5・
    台帳18行・イベント69行を整理。実行前に対象を`data/backups/purged_orphans_20260727.jsonl`
    （1,897チャンク）と`_rows.json`（326行）へ退避済み。
  - 結果: Chroma 477,678 / FTS 477,678 で一致、HNSW query正常。
- [x] ~~**バグ: purgeの候補集合が`item_citation_status`限定だった**~~ (2026-07-27)
  - 1回目の`--apply`でChroma/FTSは消えたのに台帳が0件のままで発覚。citation mappingを
    通っていないitemは不可視で、**Codexが追加したV3テーブルの削除処理に一度も到達していなかった**。
  - 候補集合を「本関数がpurgeする全テーブルの和」へ修正。回帰テスト3件追加。
- [x] ~~**バグ: live集合が狭く、生存itemを削除しかけていた**~~ (2026-07-27)
  - `{a.parentItemKey for a in attachments if a.parentItemKey}`は**親を持たない添付**と
    **note-onlyのitem**を取りこぼす。citation表のみ触っていた頃は無害だったが、
    purgeがV3テーブルへ拡張された結果、次のフルスコープ実行で`FSIXT5VE`（note 42チャンク、
    Zoteroに現存）の構造・台帳が削除されるところだった。
  - `orphan_cleanup.live_item_keys()`で「パイプラインが実際に書き込むキーの導出」と一致させ、
    notes列挙に失敗した場合はpurge自体を中止する。
- [x] ~~**note-onlyitemを`excluded`へ**~~ (2026-07-27)
  - noteは仕様上canonical構造の対象外なのに`blocked/no_chunks`と記録され、未解消リストに
    永久に残っていた。`excluded/note_only_item`へ変更（`rebuild_document_structure.py`・
    `build_structure_summaries.py`）。索引全走査で該当は`FSIXT5VE`1件のみと確認し適用済み。
- [x] ~~**再parent化による台帳の孤児**~~ (2026-07-27)
  - 単独PDFは添付キーで追跡されるが、後から親itemへ紐付けると以降は親キーで記録され旧行が残る
    （`AJSX4LFZ`→`Q56RQ6H6`）。通常の運用操作なので再発する。
  - `orphan_cleanup.stale_identity_keys()`＋`db_relations.drop_stale_identity_rows()`で、
    **両キーが手元にある取込時に**旧identityを退役させる。チャンクは触らない（内容は生存）。

### セットアップウィザードの再設計（正本: `dev-notes/current/80_setup_wizard_profiles.md`）

軸は**課金の有無**であって外部送信ではない（RAGとして使う時点でチャンクはアシスタントへ渡る）。
A（PDF構造化）・B（課金LLM）は独立、C（構造抽出エンジン）はA=する のときのみ意味を持つ。

- [x] ~~**1. `audit_disabled` の導入**~~ (2026-07-27)
  - `replacement_required()` が未測定の層を一律で置換対象にしていたため、**LLMを切ると
    全スキャンPDFが再OCRへ回る**（＝LLMを止めると作業が増える）状態だった。
  - 「測れなかった」と「測らないと決めた」を区別。`DISABLED_REASON` を新設し、
    監査無効時は取込側で明示的に記録する。
- [x] ~~**2. `src/feature_gates.py`（既定0＋鍵なしエラー）**~~ (2026-07-27)
  - 当初`auto`導出で実装したが、**既定はすべて0**へ変更（ウィザードが明示的に書くため
    賢い既定は設定を読みにくくするだけ）。
  - **有効なのに鍵が無いのはエラー**。`verify_enabled_features()`が機能名と不足鍵名を挙げ、
    `index_from_zotero`起動時に停止する。黙って縮退させない
    （「有効にしたのに何も起きない」を防ぐ）。実環境で7件の不整合検出を確認済み。
  - `MISTRAL_OCR_FALLBACK_ENABLE`を**撤去**。全経路が「明示的な操作」または
    「queue登録のみ（実送信は別コマンド）」に守られており、二重確認でしかなかった。
    `mistral_ocr_fallback_available()`→鍵のみ見る`mistral_ocr_available()`へ置換。
  - 所有者の`.env`には全機能を明示的に`=1`で記載（既定0でも現行動作が変わらないよう）。
    バックアップ: `.env.bak_20260727_gates`。
- [x] ~~**3. `PDF_STRUCTURE_RECOVERY_ENABLE`（選択A）**~~ (2026-07-27)
  - `0`でDocling/Granite/Mistralを一切呼ばない。頁パッチ3種・AI目次・エスカレーション・
    局所OCR連鎖のDocling fallbackをすべてゲート。EPUB/HTMLのDOM構造化は対象外。
  - 実資料で平文経路（60チャンク・Docling不使用）を確認し、通常設定へ復旧済み。
- [x] ~~**4. `PDF_STRUCTURE_ENGINE_SHORT/LONG/PAGE_BOUNDARY`（選択C）**~~ (2026-07-27)
  - ハードコードの「短→Docling／長→Mistral queue」を置換。境界ごとに
    docling/granite/mistralを独立指定。境界は`PDF_AI_TOC_MIN_PAGES`と別設定
    （前者は「目次を持つ長さか」、後者は「どちらがコストを負うか」で問いが違う）。
  - mistralはBatch queue経由（queue無効時はDoclingへ退避し、資料が未構造化で終わらない）。
  - **未実装エンジンの選択は起動時に停止**。graniteはvenvとアダプタの両方を要求する
    （ベイクオフのvenvが残っており、venvだけ見ると呼べないエンジンを選べてしまう）。
- [x] ~~**5. Graniteアダプタ**~~ (2026-07-27)
  - `src/granite_worker.py`＋`scripts/granite_runner.py`。`mlx-vlm`と現行Doclingは
    transformers要件が衝突し同一venv不可のため、**forkではなくJSONを介したsubprocess**。
    資料ごとに新プロセス（モデル読込は数秒でGranite自体の実行時間に対して小さく、
    MLXバッファのリークがバッチ全体に蓄積しない）。
  - 正規化とチャンク化は再実装せず、`extract_chunks_from_pdf_with_docling`へ
    VlmPipelineコンバータを注入して**Doclingと同一の経路**を通す。
  - Granite失敗時はDoclingへfallback（品質のための選択であって必須要件ではないため、
    資料が未構造化で終わらないようにする）。
  - 実資料検証: 11頁を63秒で92チャンク抽出。テスト11件。
- [x] ~~**6. ウィザードのプリセット選択・詳細調整・既存構成の維持**~~ (2026-07-27)
  - 3プリセット（最小／ローカル／フル）＋「現状を維持」＋任意のエンジン個別調整。
  - 鍵が入力されなかった場合は該当機能を`0`に落とす（次回起動が止まる設定を残さない）。
  - 状態表示は編集中のconfigに対して検証を実行（`.env`の読込を一時停止するので、
    未保存の鍵が見えたり、削除した鍵が残って見えたりしない）。
- [x] ~~**6b. Minimal／Custom方式と独立した構造化設定へ再設計**~~ (2026-07-29)
  - 3プリセットをMinimal／Customへ置換。CustomはCitation Network、PDF構造化、
    AI目次・OCR監査・クエリ拡張・階層要約・参考文献抽出を一項目ずつ確認する。
  - PDF構造化ではページ境界未満／以上のエンジンを独立選択し、利用可能な環境では
    `Granite / Granite`を含む任意のDocling／Granite／Mistral組み合わせを許可する。
  - S2・Mistral・DeepSeekを有効に選んだ場合は対応キーを必須入力とし、入力文字が
    画面に表示されないことをプロンプト直前に明示する。
  - セットアップウィザードと全`.command`の利用者向け案内・質問・エラーを日本語化。
    製品名・環境変数名・確認入力語など、操作上そのまま示す必要がある識別子は維持する。
  - Granite未導入時も選択肢から隠さず、選択後の確認に応じてApple Silicon用の専用venvと
    固定依存をウィザードが導入・検証する。失敗または拒否時は該当区分をDoclingへ戻す。
  - CustomでNDLOCR-Liteを検出し、未導入なら公式GitHubの検証済み`1.0.0`タグから
    約450MBの隔離`uv tool`として任意導入する。検証した実行ファイルの絶対パスを
    `NDLOCR_BIN`へ保存する（NDLOCR-LiteはPyPI未公開のためレジストリ名では指定しない）。
  - Tesseractは画像PDF全体の主OCRではなく、フォント復号失敗ページ専用の補助であることを
    ウィザードと文書に明記する。Customでは本体と日本語言語データを検出し、不足時は
    明示同意後にHomebrewから`tesseract`／`tesseract-lang`を導入・検証する。
- [x] ~~**7. ドキュメント反映**~~ (2026-07-27)
  - `docs/configuration.md`にプリセット表とエンジンの性格比較、`llm-and-privacy.md`に
    既定0と課金対象の明示、`.env.example`に全フラグの説明。

### 取込ゲートの仕様確定（正本: `dev-notes/current/79_embedding_gates.md`）

2026-07-26にユーザーが場合分けを確定し、**同日実装完了**（全526テストpass・新規44件）。
仕様と実装記録の正本は79。較正実測18件の結果も同ファイルに記録。

- [x] ~~**U0-a: スキャン数頁をサンプリングしてLLMに品質判定させる**~~ (2026-07-26)
  - `src/ocr_layer_audit.py`。必須要件はすべて較正実測から導かれたもの:
    プロンプトに字面の例を入れない（報告83例中**23%が捏造**＝プロンプト例の反響。
    `借景と坪庭`は6例全て捏造でsevere判定）／報告語が本文にliteralに存在するか
    **機械検証して棄却**／分母は自前で数える（モデル推定は2,000語→6,452字と振れる）／
    `verdict`は使わない（1.0%でsevere、3.75%でminor）／`ocr_misrecognition`のみ計上。
  - `cloud_text_allowed()`でfail-closed、source_fingerprintでキャッシュ（再取込は無料）。
  - **Producerによる無条件再OCRは撤回**: `ABBYY FineReader 11`の*Elementary Structures*は
    0.25%＝良質、新しい`Acrobat Pro DC 17 Paper Capture`の*Japan-ness*は1.75%＝劣化。
    「旧世代OCR＝悪い」は成立しない。事前情報として記録するのみ。
- [x] ~~**U0-b: `report_chunk_quality` MCPツールと報告ループ**~~ (2026-07-26)
  - `chunk_quality_reports`テーブル（スコープは**チャンク本文hash**＝再抽出で自動retire）、
    MCPツール2種、サーバinstructionsへ報告義務を追記。
  - `candidate_assessment`と`list_reocr_candidates.py`へ配線し**ループが閉じた**:
    読者が気づく→報告→再OCR候補に浮上→再OCR。重み6点/件（上限3件分）で決定的指標より高い
    — 直接証拠であり、文字数・gibberish率が健全に見える劣化を捕まえる唯一の信号だから。
- [x] ~~**U1: 文書種別（テキスト層の信頼度）の判定**~~ (2026-07-26)
  - `src/pdf_provenance.py`。純テキスト頁の有無で判定（**標本は先頭を厚く**取る。前付は
    文書先頭にしかないため均等散布では画集の前付を引き当てられない）。
    E2cのfigure付与をborn-digital限定に、ゲートの`document_scanned`を種別ベースへ。
  - **設計修正**: ゲートが却下するのは段2が`degraded`と測定したときだけ。当初の
    「スキャン由来なら一律却下」はスキャン67件を全部再処理してしまい仕様の段3と矛盾した。
    未測定（`unverified`）は却下しない（測れなかったことは問題の証拠ではない）。
- [x] ~~**U2: スキャンPDFの部分OCR失敗に頁単位Docling**~~ (2026-07-26)
  - `_scan_pages_needing_repair`＋`patch_corrupted_pages_with_docling`。回復しない頁は
    `figure`ではなく`corrupted_unresolved`。既マーカー頁は再試行しない（ループ防止）。
  - **設計修正**: legacy OCR再利用経路が種別判定・段1・段2・頁修復を全部迂回していた。
    再利用テキストは定義上OCR出力で最も検証が必要なのに逆になっていた。
    `_audit_reused_ocr_chunks`を追加し、degradedなら再利用を放棄して通常抽出へ落とす。
- [x] ~~**段1: 決定的な抽出欠陥検出**~~ (2026-07-26)
  - 孤立1字率>5%（ラテン語優位テキストのみ）と合字脱落。実測で完全分離
    （`Writing culture`47.1% / `Writings on Art`4.5% ⇔ 他は≤3.1%、ft脱落226件⇔他≤6件）。
    **これらはOCRでなく抽出の問題**なので対処は再抽出であり再OCRではない。
  - 合字コードポイント（ﬁ/ﬂ）は`clean_extracted_text`のNFKCが既に分解済みで対応不要と確認。
- [x] ~~**U3: 破損データをタグ付きで保持し、opt-in検索モード**~~ (2026-07-26)
  - zone→policy表に`corrupted`追加、gibberish頁を保持、`rag_search(include_corrupted)`。
  - 遡及なし（以後の取込分のみ）。閾値は絶対値、figureの本文ヒットは許容。
- [x] ~~**U4: 行き止まりで失敗させず品質タグ付きで埋め込む**~~ (2026-07-26)
  - `_adopt_with_quality_uncertain`。U3の`corrupted`と違い**既定で検索可能**
    （テキストが疑わしいだけで既知の破損ではなく、注記付きで見つかる方が不在よりよい）。
- [x] ~~**U5: 実データへの適用**~~ (2026-07-28)
  - キュー92件すべて処理済み。うち31件は**2026-07-27のMistral OCR batch（37/37採用）で
    既に完了していた**。runnerには採用後に自分のキューを更新する手順が無いため、
    `deferred`ラベルだけが作業より長く生き残っていた（送信済みを未送信と読み違える原因になった）。
    DBの`artifact_processing_status`は31件すべて`success` / `processor_version=mistral_ocr`。
  - 検証: `H2SMKUJY`（*Remediation*）のV3チャンク1,909件に`righrs`/`srorage`は0件、
    `rights reserved`が21件、`storage and retrieval`が1件。`extraction_engine=mistral_ocr`。
    **追加のAPI送信は不要だった。**
  - キューの31件を`completed_via_mistral_batch`へ実測に基づいて更新済み。
- [x] ~~**U6: 構造の再構築とcutover監査の通過**~~ (2026-07-28)
  - 423件の構造がチャンク入れ替え（V3再抽出・Mistral採用）で`stale_structure_fingerprint`に
    なっていた。構造再構築は決定的でLLMを使わない（397件で29秒）。
  - **cutover監査 `passed: true` / 521件中失敗0 / global failures 0。** 朝の時点では428件が
    失敗していた。削除済み5件（Zoteroが404を返す）は`--exclude-item`で除外する。
  - 要約は再利用が効かない。既存3,916件はper-node fingerprintを持たない旧世代で、
    旧行の再利用は「文書全体のfingerprintが不変」が条件だが、**変わったからこそ再構築して
    いる**ので原理的に満たされない。これはバグではなく安全規則が正しく働いた結果で、
    要約が指す本文はもう存在しないため再生成が正しい。23,020回のLLM呼び出しで再生成。
  - `--workers 40`で1時間13分・失敗0。20では67.8要約/分、40では476要約/分（CPU使用率6%の
    I/Oバウンドなので並列度がそのまま効く）。末尾は親要約が子に依存して直列化する。
  - **注意（自分の誤診の記録）**: 作業中「legacyが配信されている」と報告したが誤り。
    cutoverは2026-07-23に完了済みで`.env`に`CHROMA_COLLECTION=zotero_paragraphs_v3`がある。
    検証スクリプトで`load_dotenv_native()`を呼ばずに`chunk_store`を使ったため、
    環境変数が空になり`embedder_config.json`（legacyのまま）へフォールバックしていた。
    **`active_collection_name()`を確認するコードは必ず`.env`を読んでから呼ぶこと。**
- [x] ~~**U7: MIN_LEAF_CHARSを400→1,000へ**~~ (2026-07-28)
  - 25,858件の実測で、要約長は本文長にほぼ依存しない（400-1,000字帯で中央値248字、
    20,000字超で448字）。したがって圧縮率は本文長だけで決まる: 400-1,000帯で0.354、
    20,000字超で0.009。716字の本文を248字で置き換えても数文しか節約できず、
    当たれば結局本文を開くので、要約レイヤーは経路を減らすどころか一つ増やす。
  - 既存の1,000字未満の要約4,385件を削除（`data/backups/small_leaf_summaries_20260728.json`）。
    チャンクは別コレクションなので本文の検索性は不変。

- [x] ~~**U5a: truncated応答からのsalvageが機能していなかった**~~ (2026-07-28)
  - `salvage_items()`にはパーサの**メッセージ**が渡されていた。メッセージは既に捨てられた
    文字列へのoffsetを指すだけなので、salvageは常に空を返し、切り詰められた監査は全て
    `llm_unavailable`で終わっていた。しかも**OCRが悪い資料ほど項目リストが長く切れやすい**ので、
    監査は本来検出すべき資料でこそ失敗していた。
  - `InvalidLLMResponse`に`raw`（復号できなかった本文そのもの）を持たせて解決。回帰テスト2件。
- [x] ~~**U5b: manifestがorphan purgeの対象外だった**~~ (2026-07-28)
  - 削除された添付のmanifest行が永久に残り、cutover監査は**それ以降に監査した全itemで**
    `manifest_chroma_attachment_mismatch`をglobal failureとして報告し続けていた。
  - `stale_manifest_keys()`を追加し`purge_orphans.py`から呼ぶ。**ファイル不在とチャンク不在の
    両方**を条件にする（外付けドライブ未接続を削除と誤認しないため）。テスト5件。
  - 実行結果: `C66HF59V`（分割版PDFで、完全版`6SRYJ3Y3`が別途索引済み）1行を削除。
    監査のglobal failureは0になった（`passed:false`は残るが、これは未移行の
    legacy 526件によるもので別件）。

- [x] ~~**U8: zone誤分類で資料が1件まるごと検索から消えていた**~~ (2026-07-28)
  - `excavating.ai.html`（Crawford & Paglen、65,000字）の全ノードが`zone=index` /
    `retrieval_policy=exclude`。`retrieval_policy_allowed()`はRRF統合後の全ヒットに
    適用されるので、階層検索だけでなく通常の`rag_search`からも**完全に不可視**だった。
  - 原因は **`<main class="Index">`** ただ1つ。Squarespaceがランディングページの
    レイアウト名に使う語で、書籍の索引とは無関係。`_semantic_tokens()`が祖先を遡るため、
    `<main>`配下の790要素すべてがこれを継承していた。
  - 対処1: 走査を`main`の手前で止める（`_CONTENT_ROOTS`）。`<main>`は定義上その文書の
    主要コンテンツなので、そこに付いたzone語は全体に等しく掛かり、何も区別しない。
  - 対処2: `_reclaim_fully_excluded_document()`。**内容を持つ葉がすべて除外zoneなら
    body へ戻す。** zone判定は文書の一部についての推測であって、全体に当たった時点で
    構造の記述をやめて文書を消している。自分の索引だけで構成された文書は存在しない。
    `corrupted`は対象外（意図的な除外であって誤分類ではない）。テスト3件。
  - 再取込・再構築後、検索1〜5位をこの資料が占める（直前まで0件）。
  - 同資料の237,831字が`endnote`（本文50,611字）である件は**調査のうえ対処しないと決めた**
    (2026-07-28)。見出しパスの引きずりではない: 資料自身が`<h1>END NOTES</h1>`（DOM位置95%）
    の下にこれらを置いており、分類は資料の構造に忠実である。注[1]だけで12,717字という
    書き方が異例なだけで、Squarespaceの1ブロックに注と散文が混在しているため、zone層では
    分離できない（分離するには`<p>`内部を解析する content 層の処理が要る）。
  - **1件のために機構を足さない根拠**: 1万字超の530件を走査し、傍題(paratext)が60%を
    超えるのはこの1件のみ。系統的な型ではない。また`endnote`は`exclude`ではなく
    `explicit_only`なので、U8の「完全に不可視」とは深刻度が違う。
- [x] ~~**U9: Mistral batch採用後にキューが更新されない**~~ (2026-07-28)
  - deferralは「これから送る」という将来についての主張だが、送信・採用後にそれを retire
    する手順が無く、ラベルが作業より長く生き残っていた。31件が未送信に見え、**同じ資料に
    二重課金する寸前**だった（実際にユーザーはこの誤報告を受けて入金した）。
  - `--reconcile-adopted`を追加。判断の権威はキューではなく台帳で、
    `artifact_processing_status`が`success`かつ`processor_version=mistral*`の行だけを閉じる。
    台帳に記録が無いdeferralは触らない（「未採用」と「採用済みだが未記録」を、作業を失う
    方向に混同しないため）。Docling成功でクラウドdeferralを閉じないこともテストで固定。

### Phase 4準備: 設計レビュー指摘の修正（backfill前・正本: `dev-notes/current/76_v3_design_review_refactoring_plan.md`）

- [x] ~~**R1（P1・pilot前必須）: 要約の差分スキップを実装する**~~ (2026-07-23)
  - `build_structure_summaries()`に`_summaries_are_current()`を追加。既存node要約の
    source_fingerprint/prompt_versionが現行構造と一致し、artifact statusがstale/failedで
    なく、`mode=="llm"`ならllm要約が1件以上ある場合に`status=skipped_current`で
    LLM呼び出しゼロで抜ける。`force=True`でこの判定を飛ばす（死にパラメータを生かした）。
  - `get_all_document_node_summaries`に`item_key`フィルタを追加。CLIに`--force`を配線。
  - 回帰テスト2件追加（同一fingerprint 2回目でLLM呼数0 / extractive既存+`--mode llm`再生成）。
- [x] ~~**R1b（V3構造再構築時の要約入力再利用）**~~ (2026-07-27)
  - `replace_document_structure()`がFK cascade前のLLM node要約を隔離cacheへ退避し、
    `build_structure_summaries()`がleaf/parentの実プロンプト入力（タイトル＋本文segment、または
    子要約列）のSHA-256一致時だけ新nodeへ再利用する。node IDの変更自体は再生成理由にしない。
  - 旧行にper-node fingerprintが無い場合はdocument全体source fingerprint一致を追加条件にして
    安全側へ倒す。変更leafは再利用せず、将来の行はper-node fingerprintで他leafへの影響を局所化する。
  - cacheは検索対象外で、再利用時も現行source fingerprint/provenanceを保存し、旧reduction partsは
    空に置換する。構造置換後のLLM API呼出し0をfixtureで検証済み。
- [x] ~~**R3（P1・pilot前必須）: 要約索引更新の失敗分離とartifact_type分離**~~ (2026-07-23)
  - `--embed`を「1件でも失敗なら全skip」から`succeeded`item分のみ実行へ変更。exit codeと
    JSONで失敗件数を報告する。
  - node要約索引の状態を`embeddings`から専用`artifact_type="summary_index"`へ分離。
    `_ARTIFACT_TYPES`とCHECK制約に追加し、既存DB向けに表を作り直す後方互換マイグレーションを
    実装（旧行を保全して`summary_index`受入れを検証済み）。
  - `--all`時は`item_keys=None`で呼び、stale差分削除経路を生かす。
  - 【インシデントと修正】初版migrationは移行先CHECKに`cases`を含めず、grandfatherされた
    `cases` 526行でINSERTがCHECK違反となり、実DBで一度migrationが失敗。全2805行は
    `artifact_processing_status_old`へ退避され消失は無かったが、liveテーブルが空になった。
    (1) 移行先CHECKに`cases`を追加（新規書込みは`_ARTIFACT_TYPES`がPython側で拒否）、
    (2) `live空 + _old有データ`を検知して自動修復する起動時パスを追加。実DBは2805行へ復旧・
    検証済み（`summary stale 559`・`embeddings success 559`・`cases 526`等がレビュー値と一致）。
    バックアップ`data/relations.db.bak_20260723_232657`を保持（不要なら削除可）。
- [x] ~~**R2（P1・pilot前推奨）: V3要約のlegacy依存を`summary_core.py`へ分離する**~~ (2026-07-23)
  - 6関数＋その私的ヘルパー・正規表現・SUMMARY_ONLY_SCHEMA（計12関数＋8定数）を新設
    `src/summary_core.py`へ移動。`build_summaries.py`は`summary_core`からの再importで
    互換維持（外部の`build_summaries.X`参照を保持）。`build_structure_summaries.py`は
    `summary_core`から直接importしてlegacy依存を解消（Phase 6 attic化の前提が成立）。
  - プロンプト文字列は不変（移動のみ）。テストのDeepSeekClientパッチ対象を`summary_core`へ
    修正。全425テストが決定順・ランダム順ともにpass。
  - 2026-07-29追記: Phase 6対応で`build_summaries.py`からDB writer・CLI・旧要約索引生成を
    撤去した。現在はモデル比較用のread-only互換helperだけを公開し、V3要約の保存と索引化は
    `build_structure_summaries.py`へ一本化している。
- [x] ~~**R5（P2）: 親要約の還元モデル役を仕様通りstandardに統一**~~ (2026-07-24)
  - ユーザー判断: 仕様§5.1通り。`_parent_summary`に`reduce_role`パラメータを追加し、
    親ノード（章・item root）の還元を`standard`役に（単一グループも含め）。leaf segmentの
    結合呼び出しは`reduce_role="cheap"`でleaf=cheapを維持。複数グループ時の中間passは
    context分割用にcheapのまま、最終synthesisのみreduce_role。回帰テスト追加（親=standard・
    leaf=cheapの役割を検証）。
- [ ] **R4+R10（P3・大規模）: PDFルーティング抽出と`index_from_zotero.py`分割**
  - 本番ルーティングは`EngineRegistry`未使用の手書き400行ネスト。`src/pdf_routing.py`へ
    純粋関数として抽出し、`main_async`（約1,200行）を`ingest_routing/flush/scope/locks`へ分割。
  - backfill・Phase 5完了後に1モジュールずつ独立実施。
- [x] ~~**R17（P1・運用）: Maintenance-Widgetの要約stepを承認前全件backfillから保護**~~ (2026-07-23)
  - widget step 2を`data/quality/summary_backfill_approved`マーカー存在チェックで保護。
    マーカー無し時は`--limit 10`のpilotのみ実行し、全559 itemが走らないようにした。
    承認後（マーカー作成）はR1差分スキップにより`--all`が現行fingerprint一致分をskipする。
  - [x] 追記（2026-07-24）: LLM要約バッチ処理を標準機能化。
    `scripts/build_structure_summaries.py`に`--workers N`（ThreadPoolExecutor、item単位並列、
    DBはWALモードへ切替）を追加し、5並列で実測約3.3倍高速化（実データ検証・失敗0）。
    widget側は承認後もバッチ上限＋並列で実行するよう変更（1回のメンテナンスで全件を
    ブロッキングしない設計）。バッチ件数・並列度は`SUMMARY_BACKFILL_BATCH_SIZE`
    （既定10）・`SUMMARY_BACKFILL_WORKERS`（既定5）で調整可能（`.env.example`に文書化）。
    大規模一括backfillは別途`scripts/detached_summary_backfill.py --workers N --limit N`
    （setsid+caffeinateでharness非依存にデタッチ実行、`--workers`/`--limit`とも引数化）。
    テスト2件追加（既定バッチ列・env上書き）、全442テストpass。
- [x] ~~**R18（P2・要ユーザー判断）: 承認済みPDFルートflagを.envへ常設する**~~ (2026-07-24)
  - ユーザー判断: 両方許可。`.env`に`PDF_AI_TOC_FAST_PATH_ENABLE=1`・`PDF_AI_TOC_MIN_PAGES=30`・
    `PDF_MISTRAL_TOC_QUEUE_ENABLE=1`を常設（section 4b）。これでwidgetのライブラリ差分更新で
    追加される30ページ以上の無構造PDFはAI目次fast pathを既定ルートにし、gate不合格分は
    Mistral OCR専用queueへ退避する（queue生成のみ）。
  - `MISTRAL_OCR_FALLBACK_ENABLE`（同期クラウド送信の別機能）は0のまま維持した。
    資料単位タグによる許可機構は後に撤去し、現在は機能フラグと明示承認を使う。
- [x] ~~**R19（P3）: widget末尾に状態台帳サマリ表示stepを追加（仕様§8）**~~ (2026-07-23)
  - widget末尾にread-onlyの`list_artifact_status.py --unresolved-only`を追加。step 1/2の
    「文書構造v2」ラベルをV3へ修正。Mistral queue候補件数の表示は
    `list_mistral_toc_candidates.py`が`--output`必須（queue書込みの副作用あり・read-only
    でない）ため見送り、artifact statusのblocked集計で代替可能。
    `rebuild_document_structure.py`の`--changed-only`scopeは将来課題として残す。
- [ ] **参照・注の取り込み時境界保持（R6の前提条件）** 正本: `dev-notes/current/77_reference_note_boundary_preservation.md`
  - [x] Part A（済 2026-07-24）: `html_extract.py`に`_entry_texts()`を追加し、
    `extract_dom_blocks`/`extract_leaf_container_blocks`を zone-aware に。参照/注zoneの
    ブロックを`<br/>`境界でエントリ分割（1エントリ=1ブロック、インライン要素は非境界）。
  - [x] Part B（済・確認のみ）: 追加改修不要。分割後は`merge_short_chunk_records`の`"\n\n"`
    結合で復元可能（`_split_reference_lines`で3件復元を確認）。PDF(Docling)は
    `_PRESERVE_SHORT_LABELS`で既に保持済み。
  - [x] Part A修正（済 2026-07-24）: `<br/>`だけでなく`<li>`/`<dd>`/複数`<p>`境界にも対応
    （`<aside><ol><li>`内包でblob化する標準EPUB向け）。非破壊検証で`2VRVDVMA`が
    旧参照の99%回収・Jaccard 0.907。非標準SAGE 2件は旧DOM抽出が壊滅で新経路が優位。
  - [x] Part D（済）: Docling連続参照が独立チャンクを維持する回帰テスト。
  - [x] Part E1（済 2026-07-24）: **AI目次/PyMuPDF PDF経路がzone未付与**だった問題
    （ユーザー指摘）。`apply_anchors`に`_KIND_ZONE`を追加し参照/注セクション配下へ
    zone付与。全430テストpass。
  - [x] Part C（済 2026-07-24）: footnote/endnoteの本文リンクを決定論化。`_entry_records`が
    `element_ids`/`noteref_targets`を記録、`merge_short_chunk_records(union_keys=…)`で結合を跨ぎ
    保持、`_resolve_note_citations`が`(chapter_index, note_id)→citing_chunk_id`（同一spine限定・
    scalar）を付与。`2VRVDVMA`で40チャンクにciting付与・`validate_metadata`通過。
    残: **別ファイル文末注**（note bodyが別spine）はhrefファイル部→spine index解決が必要で未対応（安全側で未リンク）。
  - [x] Part E2a（済 2026-07-24）: `chunk_reference_extractor`にflatten番号付き文末注/参照の
    連番マーカー分割を追加（単一参照内の数字では過分割しない）。
  - [x] Part E2b（済 2026-07-24・ユーザー選択=案1）: 参照/文末注セクションのページ範囲だけ
    Doclingで再解析し本文へmerge。`extract_reference_sections_with_docling`＋
    `_reference_section_pages`/`_splice_reference_chunks`、flag`PDF_AI_TOC_DOCLING_REFERENCES_ENABLE`
    （既定off・fail-closed）。全437テストpass。脚注（page-bottom散在）は原理的にレイアウト解析必須で
    案1対象外。
  - [x] Part E2c（済 2026-07-25・ユーザー提案＋2回の追加バグ修正）: 一部ページのみscannedな
    PDFで、全document Mistral OCR送信が過剰だった問題を修正。
    `patch_scanned_pages_with_docling`＋`recompute_scanned_quality_after_patch`実装。
    `PDF_SCANNED_PAGE_PATCH_ENABLE=1`／`PDF_SCANNED_PAGE_PATCH_MAX_PAGES=30`で`.env`に
    **常設済み**。
    - 追加バグ1: `insert_pdf`ベースのsub-PDF構築が画像xrefを破壊しレンダリング結果が白紙化。
      `_build_scanned_page_subset`（直接レンダリング→白紙なら埋込み画像を直接抽出し再描画）
      で解決。
    - 追加バグ2（ユーザー指摘）: 装飾的ポスター文字等は標準OCRで検出不可。無理に通すと
      ゴミデータ汚染のリスクがあるため、**「Doclingが試行して0件」も解決済み扱い**にする
      設計へ変更（`patch_scanned_pages_with_docling`が`(chunks, attempted_pages)`を返す）。
    - 実証: `4E9SC474`（ポスター図版含む）でscanned_ratio gateを正しく突破、
      `7XEH85I4`は`extraction_engine=pymupdf`でMistral不要のまま1743チャンク成功。
    - 追加バグ3（59件バッチ実行中に発見）: `pdf_extract.py`のPyMuPDFレイアウト
      フォールバック経路が既存に持っていた潜在バグ（`source_block_indices=[]`が
      マージされず単独チャンクとして残る）が、`_upsert_in_subbatches`のChroma
      upsertで`ValueError`となりバッチ全体を停止させた（scanned page patch機能とは
      無関係の既存バグが今回のバッチ規模で顕在化）。`_upsert_in_subbatches`の
      upsert直前に空リストメタデータ値を汎用的に除去する防御的サニタイズを追加して解決
      （個別呼び出し元を全て直すのではなく共通upsert関数で一括対応）。回帰テスト2件追加。
    全450テストpass。59件バッチ処理を再実行中（バグ修正版）。
  - [x] Part E2c追加バグ4（済 2026-07-26・ユーザー指摘）: Doclingが「本文を検出した」と
    主張してもOCR誤認識ゴミ（単語連結等）が混じるケースをM5TQ4HLZで確認。
    `_looks_like_scanned_patch_ocr_noise`（文字数下限なし＋スペース密度異常検知）を追加し、
    ノイズ判定チャンクは`block_type="figure"`扱いへ差し戻す。
  - [x] `pymupdf_fast_path_rejection_reason`の目次必須ゲート撤廃（済 2026-07-26・
    ユーザー決定）: `missing_usable_outline`を撤廃。目次無しでもテキスト品質が良ければ
    ローカルでそのまま採用（M5TQ4HLZ: 127頁無目次カタログが目次無しのみでMistralへ
    回されていた問題を修正）。
  - [x] Part E2d（済 2026-07-26・ユーザー指示: 破損頁の修復可能性調査＋実装）:
    `corrupted_pages`（`analyze_text_quality`のテキスト品質判定＝フォントエンコーディング
    不整合 or OCR/言語的ノイズ、PDF構造破損ではない）も、レンダリング自体は正常
    （グリフ描画はToUnicode/CMapに非依存）なため、スキャン頁と同じ`_build_scanned_page_subset`
    機構でDocling再OCRにより修復できることを実データ（`AX5CRKJ6`）で実証。
    - `docling_extract._patch_pages_with_docling_ocr`共通ヘルパー化＋
      `patch_corrupted_pages_with_docling`追加。未解決ページは
      `block_type="corrupted_unresolved"`マーカー（スキャン頁の`"figure"`と区別）。
    - `pdf_extract.recompute_corrupted_quality_after_patch`（姉妹関数）。
    - `index_from_zotero.py`: スキャン頁パッチ直後に挿入。破損頁は既にチャンク化済みのため
      パッチ適用ページの既存チャンクを削除してから置き換え。
      `PDF_CORRUPTED_PAGE_PATCH_ENABLE=1`で`.env`に常設。
    - **修復優先の方針明確化**（ユーザー指示）: `pymupdf_fast_path_rejection_reason`の
      `scanned_ratio`/`corrupted_ratio`はE2c/E2dパッチ後の**未解決残余**であり生の検出値
      ではないことをdocstringに明記。許容チェックはパッチが解決しきれなかった残余への
      最終フォールバックという位置づけを明示。
    - **許容閾値の非対称解消**（ユーザー指示）: 目次あり2%／目次なし0%だった非対称を
      両方2%（`PYMUPDF_NATIVE_OUTLINE_ANOMALY_RATIO_MAX`）へ統一。
    - **可視化**（ユーザー指示）: 2%許容内で見逃された残存破損/スキャン頁も
      `[RAG QUALITY WARNING]`レポートに「N unresolved …page(s) (within tolerance)」として表示。
    - 全458テストpass（新規6件）。
  - [x] E2d追加バグ修正（済 2026-07-26・レビュー指摘）: `recompute_corrupted_quality_after_patch`
    が`extraction_failure_pages`/`extraction_failure_ratio`/`content_corruption_pages`を
    再計算していなかった（`corrupted_pages`は両者の合算のため、extraction_failure型の破損頁を
    パッチ修復しても古いratioが`pymupdf_fast_path_rejection_reason`の無条件却下を発火させ続ける）。
    内訳リストも試行済み頁除去・再計算するよう修正、パッチ後にfast pathゲートを通過する
    回帰テストを追加。現行ライブラリに該当item無し（将来向けの正しさ修正）。
  - [x] 取り込み分岐監査P1〜P7の実装（済 2026-07-26・ユーザー承認）: 正本
    `dev-notes/current/78_ingestion_gate_audit.md`冒頭の実装状況ブロック参照。
    - P1: AI目次「見出しなし」判定（insufficient_*）は同一ファイル（mtime/size不変）の
      再取込で再試行しない（manifestキャッシュ）。整列失敗はartifact_status=degraded
      （ai_toc_alignment_failed）で構造化候補として可視化。
    - P2: local OCR全滅後のDocling無ゲート再実行を廃止し、ページ数下限なしのMistral queue
      退避を追加。残るDoclingエスカレーションにgibberish/repeat_artifactsの最低限ゲート。
    - P3: 頁スコア/文書ratioの1変数2役を分離（TEXT_QUALITY_SCANNED/CORRUPTED_RATIO_THRESHOLD
      新設、未設定時は旧変数から継承、値は現状維持）。
    - P4: AI目次の残余ratioゲートを0許容→2%（PYMUPDF_NATIVE_OUTLINE_ANOMALY_RATIO_MAX）統一。
    - P5: E2c/E2dパッチ後チャンクを(page, reading_order)で再ソート。
    - P6: queue退避countsにfast_path_reason/ai_toc_rejection_reasonを併記。
    - P7: queueフラグのAI-TOCフラグとのAND結合を解消。
    - 全475テストpass（新規17件: `tests/test_ingestion_gate_routing.py`新設ほか）。
    - 優先度低4項目（min_pages二重チェック・cloud policy照会キャッシュ・reason改名・
      閾値コメント明文化）は未実施（別途判断）。
  - [x] E2c/E2dページパッチのOOM修正（済 2026-07-26・再取込26/60件目クラッシュ対応）:
    AX5CRKJ6（破損頁208/413）の208頁一括200dpi sub-PDF＋Docling一括処理がOOM（SIGKILL・
    tracebackなし）で取込ジョブごと停止。`_patch_pages_with_docling_ocr`を有界バッチ処理
    （`PDF_PAGE_PATCH_BATCH_PAGES`既定24頁、バッチ間でgc+torchキャッシュ解放、
    1バッチ失敗でも残り継続・失敗頁はfigure/corrupted_unresolvedマーカー化、
    chunk idに`b{batch}`挿入で衝突防止）へ変更。回帰テスト3件追加、全478テストpass。
  - [ ] **【今後の検討事項】脚注（脚注・page-bottom）の構造化**: AI目次/PyMuPDF経路では
    脚注はページ下部・小フォント・見出し無しで散在し、見出しベースのzone付与・境界検出が
    原理的に不可能（チャンク化時に行幾何も消失）。E2b案1（参照/文末注セクションのページ範囲
    Docling）では脚注はカバーできない。選択肢: (i) 脚注が主体のPDFはDoclingへルーティング
    （脚注は全ページ散在でページ範囲切出し不可）、(ii) PyMuPDFの`get_text("dict")`幾何
    （小フォント＋ページ下部＋区切り線）で脚注zoneを自前検出。要方式検討・費用対効果評価。
  - [x] 再取込の正式な仕組み（済 2026-07-24）: `index_from_zotero.py`に`--force-reparse`を追加。
    抽出コード変更後にscope指定（`--item`/`--limit`/`--source-type`必須）でunchanged skipを
    バイパスして再抽出する。`pipeline_fingerprint`は埋め込み互換性のみで抽出コード非包含のため、
    コード変更では自動再取込されない設計への明示的opt-in。manifest手術は不要。
  - [x] 検証3件をDBへ再取込（済 2026-07-24）: `2VRVDVMA`（1件目はmanifest手術、後にforce-reparse
    実証）・`3E4ELASY`/`3N4BZVBU`（force-reparse）。DB版検証で `2VRVDVMA` bibliography 121→304
    チャンク・参照480件・Jaccard 0.907・citing_chunk_id 40件。SAGE 2件は旧DOM壊滅で新経路優位。
    manifest/DBバックアップ保持（`data/manifest_v3.json.bak_*`）。
  - [x] 本番反映（済 2026-07-24）: 全197 text-EPUBを`--force-reparse`で再取込（inflight/pending
    空のクリーン完了・失敗0）。DB検証で新境界＋citing_chunk_id反映を確認。
    速度対策として`sync_threshold`を100→10000（env化）し高速化。
    Chromaバックアップ`data/chroma.bak_20260724_103049`保持。
  - [x] **R6再挑戦→採用（済 2026-07-24）**: `citation_mapper.map_item_local_references`を
    `chunk_reference_extractor.extract_references_from_chunks`（bibliography/endnote/footnote
    zone、Part Cの`citing_chunk_id`で注の本文リンクを決定論解決）へ切替。二重パース廃止。
    `epub_reference_extractor.py`は非推奨バナーを付け本番から退役（検証ツールのみ参照）。
    DB版検証: 2VRVDVMA 480参照・Jaccard 0.907。全441テストpass。
- [x] ~~**R6（P2）: EPUB参照抽出の二重パース廃止を検証 → 採用不可**~~ (2026-07-24)
  - `src/chunk_reference_extractor.py`（`zone=bibliography`チャンク→参照候補）と検証スクリプト
    `scripts/compare_epub_reference_extraction.py`を実装し、実EPUB 3件で旧DOM抽出と比較。
  - 結果（新bib / 旧bibliography / 一致）: 2VRVDVMA 131/443/0、3E4ELASY 78/0/0、3N4BZVBU 147/5/5。
    Jaccard 0.0 / 0.0 / 0.034 と極めて低い。
  - **採用不可の理由**: (1) V3 bibliographyチャンクは参照境界が保証されずEPUBによってblob化する、
    (2) 旧DOM抽出とV3のzone分類（bibliography/footnote/endnote）が食い違い、旧が拾う
    endnote/footnote参照を再現できない。**二重パースは廃止せず現状維持**。
    `citation_mapper.py`は未変更（回帰リスク無し）。将来、取り込み時にbibliography境界を
    1参照=1行で保持する改善後に再挑戦する（新module・検証scriptは証跡として保持）。
- [x] ~~**R15（P3）: 事例DB残置レコードの退避を実行**~~ (2026-07-24)
  - ユーザー判断で`scripts/retire_case_database.py --apply`を実行。case_annotations 2027・
    case_evidence 2067・artifact_processing_status(cases) 526・events 537・Chroma
    `zotero_paragraphs__cases` 2027を`data/backups/cases-20260723T154105.917922Z`へ退避後に削除。
    退避スクリプトのartifact_processing_status再構築CHECKへ`summary_index`を追加しR3と整合
    （casesはCHECKから除去）。DB検証: cases 0行・summary_index保持・孤児テーブル無し・
    再マイグレーション不要・全426テストpass。
- [x] ~~**R7（P2）: `purge_removed_items`へV3構造・artifact状態を追加**~~ (2026-07-23)
  - `document_nodes`（node_id参照のsummaries/chunks/partsをcascade削除）・
    `document_structures`・`artifact_processing_status`・`artifact_processing_events`の
    削除済みitem行削除を追加。`counts`へ4キー追加。回帰テスト追加。実DB purgeは未実行。
- [x] ~~**R8（P2）: 階層検索応答の書誌情報を修正**~~ (2026-07-23)
  - R8-1: `candidate_items`のtitle/yearをパラグラフchunk metadata（実item書誌）から解決。
    node（章）見出しをitem titleとして返す誤り・year常時欠落を解消。
  - R8-2: `item_summary_snippet`に`item_summary_provenance`（legacy/none）を付与し、
    backfill前のlegacy要約混在をMCP利用側が識別できるようにした。
- [x] ~~**R14（P3）: 階層検索のleaf解決をSQLite直引きへ**~~ (2026-07-23)
  - `get_node_descendant_leaf_ids`を追加し、Chroma metadata往復（数千chunk hydrate）を
    廃止して候補nodeの子孫leaf node_idをSQLiteから直接解決。回帰テスト更新。
- [ ] **R11/R12/R13（P3・任意）: モジュール分割とルーティング設定一元化**
  - `db_relations.py`（3,191行）/`rag_mcp_server.py`（2,222行）のドメイン分割、
    `RoutingConfig`一元化。
- [x] ~~**R16（P3）: ドキュメント鮮度バナー**~~ (2026-07-23)
  - `developer/architecture.md` / `docs/claude-guide.md`の冒頭に「現行正本はdev-notes/current
    64・75」の注意バナーを追加。本文更新はPhase 6の`SPEC.md`改訂時。

### Phase 4: 階層要約をbackfillする

- [x] ~~**AI文書構造プロファイルのgold pilotを実行する**~~ (2026-07-23)
  - 冒頭20ページpilotでは英語書籍 title F1 0.9143、日本語書籍0.9836で有望。
  - PDF bookmarkの階層は正解とは限らないため、title・parent・level・印刷ページ・PDFページを人手確認する。
  - first-10 / first-20 / `目次全体+本文5ページ`を比較し、全文blockへの適用後にparent-edge・節境界・chunk所属を採点する。
  - AI出力はcandidate profileとし、捏造見出しをcanonical構造へ自動採用しない。
  - 問題のある縦書きPDF`4UL3USRQ`と、スキャンが歯抜けの`Q3JJQ9M8`は除外。縦書き枠は未選定とし、目次全項目・印刷ページ連続性・章末まで確認できた通常書籍だけを追加する。
  - `6YUXNA5V`『勉強の哲学』もユーザー判断でgold採点対象から除外。既存AI pilot結果は参考記録としてのみ保持する。
  - 入力済みgold 4資料のfirst-20 AI採点はmicro title F1 0.9683、level正解率0.9907。`E4PJ686A`は60/60完全一致。
  - 長い書籍のPDF page完全一致は13〜20%のため、AIのpage hintを正本採用せず、印刷ページ→PDFページを決定論的に照合する。
  - `IMBFR28G.csv`は見出しにUnicode置換文字173個があり採点不能。AI目次を直接正本採用せず、
    全文で決定論的に再照合する安全gateが実装・実資料検証済みのため、人手再入力と5件目の
    採点は費用対効果が低いと判断し中止した。
  - 詳細結果: `dev-notes/current/70_ai_outline_gold_first20_results.md`
  - 異常PDFの`BXPH3DBZ`は除外し、正常な二段組スキャン論文`IMBFR28G`（脚注・参考文献あり）へ差し替える。
  - 詳細: `dev-notes/current/69_ai_outline_sampling_pilot.md`
  - 正常4資料のfirst-20結果を回帰基準として保存し、first-10／適応sampleの追加比較は行わない。
    AI目次のprompt・採用gateを大きく変更する場合だけ、新しい正常資料でpilotを再開する。
- [x] ~~**AI目次→全文照合による長文PDF fast pathを実装し、初期本番検証する**~~ (2026-07-23)
  - clean text・outlineなしPDFだけを対象に、冒頭20ページから目次粒度の候補を生成し、
    全文で見出しを順序付き再発見できた場合だけPyMuPDF chunksへ構造を付与する。
  - 30ページ未満、スキャン・破損、抽出失敗pageあり、cloud policy確認不能、本文見出し
    coverage 90%未満、構造付きchunk 80%未満はfail-closedでDoclingへ戻す。
  - `83Z5HCN9`（312ページ）は本文見出しcoverage 100%、1,356 chunks、抽出7.3秒で
    本番V3へ格納。別の長文資料もcoverage 100%、抽出3.6秒で成功。
  - 14・21ページ論文がAIを呼ばずDoclingへ進むこと、4回の3件batchが失敗0であること、
    関連15テストと各batch後のHNSW query smoke testを確認済み。
  - feature自体の既定はoff。PDF再取込batchでは`PDF_AI_TOC_FAST_PATH_ENABLE=1`と
    `PDF_AI_TOC_MIN_PAGES=30`を明示して有効化する。
  - 実装詳細: `dev-notes/current/71_ai_toc_fast_path_implementation.md`
- [~] **V3 10件LLM要約pilot** — 全件backfill実施により目的を失った (2026-07-28)
  - pilotは「全件をやるべきか」を判断するための材料集めだったが、構造再構築が423件の要約を
    無効化したため、全件再生成が選択ではなく前提になった。実測は本番実行から得ている
    （23,020呼び出し / 1時間13分 / workers=40で失敗0）。
  - **未回収の論点が1つある**: 親要約のcheap/standard品質比較（R5＝還元モデル役の決定）は
    行っていない。現状は`_deepseek_model`の既定のまま。
- [x] ~~**承認後にLLM要約を全件backfillする**~~ (2026-07-28)
  - 22,118件（生成23,020回、うち1,000字未満の4,385件は後から削除）。
  - 差分再開は`_summaries_are_current()`が担当し、再実行はLLM呼び出し0で済む。
  - **計画と違えた点**: exact/recovered優先・flat_fallbackはsegment限定という区別はせず、
    対象423件を一律に処理した。構造が総入れ替えになったので優先度を付ける意味が無かった。
- [x] ~~**V3 node要約索引を構築する**~~ (2026-07-28)
  - `zotero_paragraphs_v3__sum_node` 12,280件。内訳: 要約22,118 − extractive 215（`searchable=0`、
    索引に入らないことをDBで確認済み）− 単一子の親9,623（子と同内容のため抑制）。
  - **未確認**: summary collection障害時のdirect fallback。下のR9の試験で扱う。

- [x] ~~**注(endnote)を通常検索の対象にする**~~ (2026-07-28・ユーザー決定)
  - 変更前は`endnote`/`footnote`とも`explicit_only`で、クエリに「注」「出典」等の語
    （`_EXPLICIT_NOTE_INTENT`の正規表現）が無ければ**9,259チャンクが検索に出なかった**。
  - 人文系では注に実質的な議論が入る。同日調べた`excavating.ai`は注[1]だけで12,717字あり、
    「テーマ外文献に埋まった事例を探す」用途では、これを語の偶然に依存して隠すのは損失が大きい。
  - `endnote`→`normal`（8,381チャンク＋201ノードを移行）。`footnote`は書誌情報中心のため
    `explicit_only`のまま。`summary_policy`は両方`exclude`を維持（注が章要約に混ざるのは別問題）。
  - **`zone`が検索結果に一切出ていなかったので`meta`へ追加した。** これが無いと注が本文と
    区別できないまま返り、そのまま引用される。
  - **注意**: `ZONE_POLICIES`の変更は取込時にしか効かない。`retrieval_policy`はチャンクの
    メタデータとDB行に焼き込まれるので、既存分は個別更新が要る。

- [x] ~~**U10: 説明不能な本文喪失2種を修正**~~ (2026-07-28)
  - outlier一覧のレビューから発見。**4件は外れ値の閾値に掛かっていなかった**（ratio 0.81〜0.95）
    ので、集計だけ見ていれば見落としていた。U8と同じ「集計では見えない」構図。
  - **巻末註の丸ごと喪失 4件**（`ZPIPI7G4` 212–251頁、`Q9N8ZL82` 142–173頁、
    `Y8D4PPNN` 251–292頁、`FUDKAS3M` 221–247頁の一部）。`_splice_reference_chunks`が
    参照ページの注チャンクを**先に全削除**し、Doclingの再解析結果で置き換える。ガードが
    「置換が空でないこと」だけだったので、**1チャンクでも残れば40頁の削除が確定**した。
    置換の目的は境界の改善であって文字数の削減ではないため、置換後の文字数が削除分の
    50%を下回るなら置換を中止して原本を残す（`MIN_REFERENCE_SPLICE_RATIO`）。テスト2件。
  - **本文13頁の喪失 1件**（`4CY8EIIB`）。`merge_short_chunk_records`の境界キーが
    `(page, reading_order)`で、`reading_order`は記録ごとに一意。つまり**ページ内で
    2つのチャンクが結合することが構造上ありえず、短い断片を救済するはずのmergeが
    最初から機能していなかった**。`_merge_layout_blocks`が1行=1ブロック（約34字）に
    崩れたページでは全行が`HARD_MIN_CHARS`を下回り、merge内部の下限適用で全滅した。
  - 境界キー自体を変えると**全PDFのチャンク粒度が変わる**ので採らず、
    「ページに本文があったのに結果が0チャンクになった場合だけ」章単位の境界で
    やり直す（`_reclaim_fully_excluded_document`と同じ原則: **規則がページを丸ごと
    消すなら、それは規則の誤適用**）。既存の粒度は不変。テスト1件。
  - **未了**: 修正は今後の取込にしか効かない。該当5件の再取込が必要。
- [ ] **U11: itemKeyを持たない1,774チャンク（17添付）**
  - V3コレクション内に`itemKey`も`chunk_scheme`も`zone`も`retrieval_policy`も持たない
    チャンクが1,774件ある。V3移行時にlegacyから採用した分（`adopted_existing_chunks: 242342`）
    のうち、メタデータのスタンプが漏れたもの。
  - 影響: 既定`normal`なのでベクトル検索には出るが、**itemに紐づかないため
    item単位の監査・引用・階層ルーティングからは見えない**。cutover監査が
    `passed: true`を出したのは、監査がitem単位で回るためこれらを一度も見ないから。
  - `document_nodes`も0件。該当添付の再取込が必要。

- [x] ~~**P3-1: 主要PDF経路のzone未判定を解消**~~ (2026-07-28)
  - `pdf_extract.py`はzoneを`corrupted`しか付与せず、paratext判定はAI-TOC/Docling
    経由の資料限定だった。実測: 約1,060万字・29,147チャンク・217アイテムが本来
    paratext（文献リスト・索引・後注）なのに`zone=body`のまま検索に出ていた。
  - 見出し→zoneの語彙が`html_extract.py`・`docling_extract.py`・`pdf_toc_recovery.py`の
    3ファイルに独立して存在し（P3-5）、しかも末尾の見出ししか見ない実装だったため
    「Notes」配下の「Chapter 3」がbody扱いになる欠陥（P3-4、実測2,715チャンク）もあった。
  - `src/heading_zone.py`を新設し単一定義に統合。`classify_heading_path()`は祖先を
    outermost-firstで辿り、最初に一致したparatext zoneを返す。
  - `pdf_extract.py`は既に`chapter_detect.py`経由で`structure_path`/`chapter`/`section`を
    持っていたので、それをそのままこの分類器に渡すだけで済んだ（`corrupted`は優先）。
    合成PDF（PyMuPDF目次に"Bibliography"見出し）で実証: 該当頁の全チャンクが
    `zone=bibliography`になることを確認。
  - `docling_extract.py`の`_heading_zone`は独自語彙・`fullmatch`だったため
    "Notes to Chapter 3"型が全滅していた。共有関数への委譲に置換。
  - `html_extract.py`の`_zone_for_element`は末尾の見出しだけを見ていたため
    祖先を辿る形に修正（P3-4を解消）。既存の正規表現定数は`heading_zone`への
    エイリアスとして残し、既存テストとの互換を維持。
  - テスト: `heading_zone`単体18件、PDF実抽出1件（合成PDFで実証）、
    HTML祖先辿り1件。いずれも修正前に失敗することを確認済み。

- [x] ~~**P1-08: linked_url添付の無言消失を解消**~~ (2026-07-28)
  - `linked_url`（外部URLへのポインタでZoteroがファイル実体を持たない）が
    通常添付として扱われ、ローカル解決・Local APIダウンロードが両方失敗した末に
    `except Exception: continue`で無言消失していた（`DEBUG_ZOTERO_LOCALAPI=1`の
    ときしか見えない）。`75QYJJYK`がZotero上の適格添付585件中manifestに無い唯一の1件。
  - `linkMode`を早期に見て明示的にスキップ・常時警告出力するように変更。
    一般の解決失敗も同様に常時警告するよう変更（同じ握り潰しパターン）。
- [x] ~~**P1-10: ファイル差し替え検出に内容指紋を追加**~~ (2026-07-28)
  - skip判定が`mtime`と`size`の一致だけを見ており、同じ場所への差し替えが
    たまたま同じサイズなら永久に検出できなかった。manifestに差し替えを
    検知する情報が一切保存されていなかった。
  - `src/manifest.py`に`content_signature()`を追加。全文読み込みは全ファイルへの
    I/Oコストが高すぎるため、先頭・末尾各1MiB＋サイズのハッシュに留める
    （前付け・奥付が変われば通常検出できる）。
  - `mtime`/`size`が一致した場合のみ計算（本当に変わったファイルへの余分なI/Oを
    発生させない）。指紋を持たない旧行は、それだけを理由に再解析を強制しない
    （以後の書き込みから記録する）。
  - 判定を`_source_content_unchanged()`として純粋関数に切り出し、5テストで固定。

- [x] ~~**P1-06: パイプライン指紋の無条件スタンプに監査痕跡を追加**~~ (2026-07-28)
  - `bind_manifest_pipeline(adopt_existing=True)`は既存資料に指紋を無条件でスタンプし、
    以後の再解析skip判定を永久に「一致」させていた。**指紋を押した行為自体が、
    それが正しいかを検証する機会を奪う自己封印**。次回の再構築（新collection）でも
    `ensure_pipeline_config`が新規config作成＝`created_pipeline=True`となり再発する。
  - 挙動は変えず（既存の安定動作を壊さない）、`pipeline_fingerprint_adopted: true`を
    追加して信頼採用と実測確認を区別できるようにした。
- [x] ~~**P1-11b: Zoteroを真とする照合チェックを新設**~~ (2026-07-28)
  - `scripts/verify_zotero_reconciliation.py`。Zotero側の適格添付一覧
    （`list_pdf_attachments`の生データを共有関数`classify_attachment_source_type`で
    分類）とmanifestを比較し、欠落を報告する。読み取り専用。
  - 実行結果: 25件欠落。うち24件は`imported_file`で、`dateAdded`が全て本日06:07〜06:08
    （作業中にユーザーがZoteroへ追加した分、まだ取込未実行）。残り1件が`linked_url`の
    `75QYJJYK`（P1-08で既に経路修正済み、再取込待ち）。**バグではなく、チェックが
    正しく機能した結果**。

- [x] ~~**P3-9: `HARD_MIN_CHARS`を言語対応に**~~ (2026-07-28)
  - 他の長さ定数（`MIN_CHUNK_CHARS`/`MAX_CHARS`/`TARGET_CHARS`）は全てCJK版を持つのに、
    mergeの最終フィルタ`HARD_MIN_CHARS`（既定40）だけが言語盲のまま
    `merge_short_chunk_records`内部で固定参照されていた。
  - `HARD_MIN_CHARS_CJK`（既定20、他の定数と同じ比率で半分）を追加し、
    `merge_short_chunk_records`に`hard_min_chars`引数を追加（既定値は従来通りなので
    後方互換）。5経路（pdf_extract・html_extract×2箇所・docling_extract・
    mistral_ocr_extract・rapidocr_extract）全てに配線。各経路は元々CJK判定
    （`is_cjk`/`no_space`）を`min_chars`/`max_chars`の選択に使っており、同じ判定を
    そのまま渡すだけで済んだ。

- [x] ~~**P5: `PersistentClient`構築がHNSWキャッシュを不必要に無効化**~~ (2026-07-29)
  - `rag_mcp_server.py`の`_col()`は`chroma.sqlite3`+manifestのmtime合計が上がったら
    indexerが書き込んだと判断し`_reset_col()`（~2GBのHNSWセグメントを破棄・再mmap）を
    呼んでいた。しかし`chromadb.PersistentClient`を**構築するだけ**で（読み取り専用の
    監査スクリプトでも）`chroma.sqlite3`のmtimeが上がることを確認済み——このチェックは
    「indexerが新規ベクトルを書いた」と「誰かが読み取り用にクライアントを開いただけ」を
    区別できていなかった。P5監査で測定されたp95約20秒・最悪30〜90秒のクエリ遅延の
    直接原因。
  - 修正: mtime上昇を「疑い」のトリガーとしては維持しつつ、`_reset_col()`実行前に
    実際のembedding行数（`chroma.sqlite3`を`mode=ro`の生SQLiteで直接読む
    `_collection_row_count()`。行数確認自体がmtimeを乱さないよう`chromadb`クライアントは
    経由しない）で裏付けを取るよう変更。行数が変化していなければ誤検知と判断し
    `_reset_col()`をスキップするが、`_COL_INIT_MTIME`はその場で新しい値へ更新し、同じ
    誤検知シグナルが以後のクエリ毎に再トリガーし続けることを防ぐ。行数取得自体が
    失敗した場合（DB読めない等）はfail-safeでリセットを実行する。
  - `tests/test_col_staleness_corroboration.py`を追加（5件）。修正前のコードに戻すと
    全件失敗することを確認済み。全779件のテストスイートが通過。

- [x] ~~**P2-01: Docling merge前破棄でページ全損**~~ (2026-07-29)
  - `docling_extract.py`の`split_long_paragraph`直後にあった
    `if len(part) < HARD_MIN_CHARS: continue`が、`_merge_docling_chunks`（同一
    block_type/zone/heading の連続片を結合してから`hard_min_chars`で最終判定する）
    に断片が届く前に個別に破棄していた。1ブロック1行のようなページでは全断片が
    しきい値未満になり、結合の材料が一つも残らずページ全体が消えていた
    （pdf_extract.py側で既に直した劣化ページ復帰と同型の欠陥）。
  - 事前フィルタを撤去し、空文字列のみ弾くよう変更。断片は全て`_merge_docling_chunks`
    へ渡り、そこで結合・最終しきい値判定を行う。
  - 副次的に発見: `tests/test_pdf_extract_layout.py`で、`if __name__=="__main__"`
    ガードの後ろに追記された2テスト（P3-1zone確認・P3-9 CJK確認として本日
    「確認済み」と報告していたもの）が、実際にはガード直後の別関数の**本体内に
    ネストして定義され、一度も収集・実行されていなかった**ことが判明。クラスへ
    戻して復活させ、両方とも現行コードで通過することを確認。`tests/test_no_orphaned_test_methods.py`
    をこの形（`if __name__`ガード内だけでなく、任意の関数内にネストした`test_*`定義）
    まで検出するよう拡張。

- [x] ~~**P2-02: 反復ヘッダ除去でページ消失**~~ (2026-07-29)
  - `pdf_extract.py`の反復行・反復prefix除去で`layout_records`が空になった場合の
    `continue`が2箇所とも無言でページを捨てており、`empty_pages`にも
    `low_text_pages`にも記録が残らなかった。`quality_info["repeated_header_dropped_pages"]`
    を追加し、除去によって空になったページ番号を記録するよう修正。

- [x] ~~**P2-04: Mistral OCR網羅偽装**~~ (2026-07-29)
  - `mistral_ocr_extract.py`の`quality["ocr_pages"]`が応答内容に関わらず常に
    `range(1, page_count+1)`だった。応答から欠落したページ・ブロック0件のページを
    `ocr_pages`から除外し、差分を`missing_pages`として記録するよう修正。

- [x] ~~**P2-08: ローカルOCR Doclingフォールバック型バグ**~~ (確認のみ・既に解決済み)
  - コミット`3b9e2d3`（本セッション前半）で既に修正済みと確認。テストも存在。

- [x] ~~**P2-09/P2-14: gibberish判定・default_qualityが健全体を装う**~~ (2026-07-29)
  - `html_extract.py`のHTML/EPUB両抽出関数、6箇所の早期return全てが
    `default_quality`（健全な空1ページ文書に見える形）をそのまま返しており、
    「読めなかった」「DOMブロック0件」「gibberish判定」「EbookLib未導入」
    「EPUB読込失敗」のどれで諦めたのか記録が残らなかった。各returnに
    `failure_reason`を追加。`local_ocr_pipeline.py:175`は既に十分な失敗記録
    （`local_ocr`内のattempts/gate詳細）を持っており対象外と確認。

- [x] ~~**P2-13: 抽出ステータスが部分欠落を表現できない**~~ (2026-07-29)
  - `extraction=success`が添付単位の二値で、583添付がsuccessのまま539ページの
    欠落を抱えていた実測（原本比較でのみ発見）。純粋関数`_pages_without_chunks()`
    を追加し、`mark_artifact_status`の`counts`に`pages_without_chunks`・
    `chars_out`を記録するよう修正。

- [x] ~~**P2-15: 原本比較の装飾グリフ誤検出**~~ (2026-07-29)
  - `source_page_chars()`が`len(text)`をそのまま使っており、「•」約1,000個の
    装飾的な羅列が`MIN_SOURCE_PAGE_CHARS`を超えて本文と誤認されていた
    （VU5FWYMC p1）。`_meaningful_char_count()`（alnum文字のみ数える）を追加し、
    閾値ではなく文字種で判定するよう変更。

- [x] ~~**P6-3: item非所属チャンクが監査の目に届かない**~~ (2026-07-29)
  - `audit_v3_cutover.py`のitem単位比較はlegacy item keyを反復するため、
    itemKeyを持たないチャンクは一度も評価されない（1,774件実測）。
    `chunk_store.list_chunk_ids_without_item()`（LEFT JOIN、itemKey行が
    そもそも無いケースも拾う）を追加し、グローバルゲートの
    `chunks_without_item`失敗として配線。
  - P6-1（node_id実在確認）・P6-4（zone/retrieval_policy不到達検査）は
    確認の結果、既に本セッション前半の code-review 対応で
    `dangling_node_ids`・`unretrievable_documents`として実装・配線済みだった。
  - P6-6（添付単位の構造欠落がitem単位で隠れる）は`document_structures`が
    item_keyのみでキーされている設計そのものに起因し、P4-1/P4-8の
    fingerprint・再構築設計と絡むため、単純な不変条件追加では閉じない。
    今回は見送り、P4-1/P4-8と合わせて設計判断が必要と再確認。

### Phase 5: 階層検索を既定へ切り替える

- [ ] **V3 active切替後の検索統合試験を実行する**
  - leaf限定、policy filter、3経路RRF、direct fallback、provenanceを実データで確認する。
  - LLM query expansionを除くローカル検索p95を記録する。
  - 注意（R9）: この前提は解消した。`__sum_node`は12,280件で埋まっており(2026-07-28)、
    **summary routing経路を含む本試験が実施可能**になった。手動クエリ2本
    （英語・日本語）で要約レイヤーが応答することは確認済みだが、統合試験は未実施。
- [x] **階層検索V2を唯一の本番検索経路にする** (2026-07-29)
  - `rag_mcp_server.py`から旧検索へのflag rollbackを撤去し、V3階層検索へ固定した。
  - 障害時も旧経路へは戻さず、V3バックアップまたは原本から復旧する。

### Phase 6: legacyデータ面の物理撤去

- [~] **legacy runtime routeを物理削除する**
  - [x] Citation Graphのブラウザ内要約生成・再生成・手動編集と
    `POST/PUT /api/node/summary`を撤去。保存済みV3階層要約の閲覧・品質報告だけに限定した
    （2026-07-29、`fcf11b6`）。
  - [x] `src/build_summaries.py`のlegacy DB writer/CLI/旧要約索引生成、
    `scripts/build_deepseek_summaries.py`、`scripts/run_grounding_gate.py`、
    `db_relations`のlegacy summary writer公開関数を撤去した
    （2026-07-29、`fcf11b6`）。
  - [x] V3 node要約の空文字保存を拒否し、Citation Graph outlineのsummary parts取得を
    node単位N+1から一括SQLへ変更。`setup_wizard.py`の`.env`更新を権限0600のランダム一時
    ファイル＋atomic replaceへ変更した。全906テスト、Ruff、構文・差分検査に合格
    （2026-07-29、`fcf11b6`）。
  - [ ] 旧chunk/FTS、`__sum_item`、`__sum_section`、legacy summary table、
    `insight_generation_status`の物理データ・残存read-only互換コードを撤去する。
  - 復旧は旧面への切替ではなく、V3バックアップまたは原本からの再構築とする。
- [x] ~~**`SPEC.md`を実装結果へ更新する**~~ (2026-07-27)
  - V3構造、DeepSeek要約、事例機能廃止、Gold QAの位置付け、採用したPDFルーティングを反映した。

### 2026-08-09 コードを「クリーンな状態」に戻す（次セッションの起点）

`main_async` の分解と重複解消を進めた結果、検査層とバックログ自体が重くなった。
開発を再開する前に、以下3件を **1 → 3 → 2 の順** で片付ける。1と3はそれぞれ半日以内。

- [x] **重いテストをオプトインにする**（2026-08-09） — 着手前に再測定した。記載の
  188秒中131秒は今は **204.5秒中140.1秒（68.5%）**（`--durations` の5件の合計、
  31.97/31.59/27.82/25.32/23.40秒）。比率は書かれていた通りで、絶対値だけ増えていた。
  - `pyproject.toml` に `slow` マーカーを宣言し、`addopts = "-m 'not slow'"` で既定から
    外した。実測: 既定 **55.5秒**（5件をdeselect）、`uv run pytest -m slow` で139.9秒。
  - `CLAUDE.md` のコマンド節と `developer/development.md` に運用を書いた。CIで強制される層は
    変わらない（`uv run pytest -q` のまま、元々スキップされていた5件が除外されるだけ）。
  - 真偽テスト `tests/test_default_test_selection.py` を追加。この仕組みは
    `pyproject.toml` の文字列とデコレータで持っており、**どちらも黙って壊れる**
    （`@pytest.mark.slw` は除外されず既定の実行に戻るだけで、症状は「また遅い」だけ）。
    宣言されていないマーカー・除外していない宣言・誰も付けていない宣言・文書が
    オプトインのコマンドを書いていない状態の4つを落とし、加えて実際にpytestを
    一時ディレクトリで走らせて `-m` がaddoptsに勝つことを確かめる。
    5種類の故障を注入して全て捕捉することを確認済み。
- [x] **関数サイズのラチェット検査を置く**（2026-08-09） — 150行超が20個、400行超が7個
  （`main_async` 1,113 / `_extract_pdf_chunks` 705 / `_init_db` 698 /
  `extract_chunks_from_pdf` 614 / `build_graph_data` 470 / `rag_search` 442 /
  `extract_chunks_from_epub_snapshot` 347）。
  - 「現在の最大値を超える関数を新たに作らない」という検査を1つ置く。上限は分解が
    進むたびに下げる。これで分解が終わりの見える作業になり、新しい巨大関数の発生も止まる。
  - 都度の判断で分解し続けるのではなく、機械が押し戻す形にするのが目的。
  - 実装: `scripts/build_function_size_budget.py` が150行超を測って
    `tests/function_size_budget.json` に記録し、`tests/test_function_size_ratchet.py`
    が照合する。**単一の上限ではなく関数ごとの記録にした。** 「最大値1,113行を超えない」
    だけでは新しい900行関数が素通りし、上記の「新しい巨大関数の発生も止まる」が満たせない。
    関数ごとに記録すれば、新規の天井は150行、既存は自分の現在値が天井になる。
  - **縮んだときも落とす**（`--write` で採択させる）。これが無いと一度分解したところで
    上限が古いまま残り、次の変更がその余白を使い直せてしまう。
  - 対象は `src`/`scripts`/`citation_graph` で23件。上の「20個」は `scripts` を
    含めない数だった（`scripts` に3件ある。最大は `audit_v3_cutover.py::main` の216行）。
    400行超は7件だが、内訳は上の列挙と1件違う — `map_item_global_citations` (444) が
    抜けており、代わりに `extract_chunks_from_epub_snapshot` (347) が入っていた。
  - 6種類の故障（記録の増加・新規の巨大関数・縮小の未採択・消えた記録・限界以下の記録・
    実ソースへの200行関数追加）を注入して全て捕捉することを確認済み。
- [x] **`developer/post-refactor-followups.md` を棚卸しする**（2026-08-09） — 実際に数えると
  47件ではなく19件（番号付き7＋長期12）＋再評価トリガ5だった。**全19件を実コードに
  当てて確認した**（集計ではなく1件ずつ現物を読む）。
  - 生存: 1〜6（ロック共有・re-OCR補償・`search_items`の上限・manifest直列化・翻訳
    上限・identifier migration）はいずれも当時のまま。P1/P2/P3を「データを失うか
    上限が無い／ローカル運用内の堅牢性・コスト／利用者に見えるものの正確さ」で定義して
    振り直した。
  - 拡張: item 2（re-OCR補償）は記載より広い。`replace_document_structure` は `try` の
    中にあって補償対象外なので、その後の `status_writer` が落ちるとChroma/lexical/
    manifestだけ巻き戻り構造木は新しいまま残る（まさに巻き戻しが防ぐはずの混在状態）。
  - 撤去: 「PDF経路の`else`を次に括り出す」は 41c1484 で完了済み（`_extract_pdf_chunks`）。
    context無し被引用の本体は2026-08-07に解決済みで、残っているのはツールチップの
    ラベルだけ。冒頭の「1,126テストが通る」は何にも検査されない数字なので削除。
  - 検証: フラットPDF3形状は `tests/baselines/structure_recovery.json`（84件中6件が
    復元、N6RU3QQG・4GPDN33Dは今もフラット）で確認。S2識別の21/274は当時の計測なので
    「着手前に測り直す」と明記した。
  - 完了分は消さずに Closed へ1行ずつ残した。消すと同じレビューが同じ指摘を再生産する。

### 2026-08-10 安全に分離できる保守境界を完了

- [x] **Citation Graphの組立とlayout/cacheを分離する** — citer/referenceで重複していた
  外部node・edge・DOI/ISBN/S2 ID統合を共通化し、edge方向・self-loop・所蔵資料への吸収を
  対称テストで固定した。layoutは実node ID集合のcache key、exact hit、stale warm start、
  corrupt cacheからの再計算を独立契約にした。`build_graph_data`は463行から150行以下。
- [x] **S2 citations/referencesの双方向処理を共通化する** — ページング、context照合、保存、
  limit/partial failure時のstatus確定をhelperへ分離し、空context・複数page・page hint・後続page
  失敗を両方向で確認した。`map_item_global_citations`は444行から150行。
- [x] **relations schemaをversion付き原子migrationにする** — 既存のad-hoc migration順を
  責務別helperへ分割し、`PRAGMA user_version=1`をtransaction内でのみ確定するようにした。
  旧DBの行保持、途中DDL失敗のrollback、将来versionの書込み前拒否、呼出元transaction上の
  savepoint成功/失敗をfixtureで固定した。`_init_db`は698行から150行以下。
- [x] **note索引と階層検索の残る大型境界を分割する** — noteの削除・metadata/chunk化・batch
  upsert、およびsummary候補・descendant route・leaf/item/direct検索を分離した。stable note ID、
  stale/empty/strict lexical契約と、route失敗時warning/direct fallbackを追加テストで固定。
  `index_notes`は185行、`hierarchical_search`は166行から、ともに150行以下。
- [x] **品質ラチェットを更新してCI相当で検証する** — 150行超の記録は22件から17件へ減少。
  意図して改善したCitation Graph、note、retrievalの未到達文上限を引き下げ、macOS/Linux差の
  ある4モジュールはCI値を維持した。coverage付き既定suiteは1,513 passed / 4 skipped /
  5 deselected、fatal Ruff・compileall・公開import・差分検査も通過。
- [x] **次セッションの開始点と現DBの扱いを固定する** —
  `memory/projects/current-development.md`に、開始順、次の挙動不変リファクタ、rebuildの時期、
  判断境界を記録した。現V3はmanifest内部整合と16件のベクトル一致を確認した一方、現在環境との
  model-state/pipeline fingerprint不一致とFTS孤立1行があるため、コード整理には使えても品質評価の
  正本にはしない。抽出境界を固定後、`Setup.command`のclean rebuildと3監査を行う。

- [ ] **セマンティックマップのクラスタ数が固定8である**
  `citation_graph/server.py`の`n_clusters: int = 8`。KMeansは指定された数に必ず分割する
  ので、蔵書の実際のまとまりが3つでも20でも8つに割られる。ノイズ（どのクラスタにも属さ
  ない資料）という概念も持てない。これはユーザーの潜在的関心への偶然の出会いを作るという
  目的に直接効く部分で、密度ベース（HDBSCAN: クラスタ数自動決定＋ノイズ対応）や引用エッジ
  を使うグラフベース（Leiden）が候補になる。
  - 出所は`.claude/STATE.md`（2026-06-13、非追跡）にのみ残っていた検討メモ。当時の前提は
    `AgglomerativeClustering` + `distance_threshold=0.5`だったが実装はKMeansに変わって
    おり、docstringだけが古いまま残っていた（2026-08-09に修正）。
  - 着手前に、現在の8クラスタが実際の蔵書でどう割れているかを見ること。件数ではなく
    中身を読む。

### 継続監査

- [ ] **V3 cutover後の文字量比outlierを資料単位でレビューする**
  - 2026-07-28の全件監査で**27件**（21件は2026-07-23時点の数）。うち5件はZoteroから削除済みの
    item（`ratio=0.0`）なので実質22件。監査JSONはローカルで再生成し、Gitには保存しない。
  - `CAXCWCQB`の旧PyMuPDF由来scanned警告はRapidOCR品質結果と分離し、警告来歴の整理を行う。
  - 目的は**説明不能な減少が0件であることの確認**。ざっと見た限り大半はV3側の改善で、例えば
    `2N3HG369`はlegacy 8チャンクに対しV3 2,481チャンク（取れていなかったものが取れた）。

- [ ] **決定的fixtureと全テストを各cutover候補で実行する**
  - coverage、zone、境界跨ぎ0、bottom-up scope、OCR gate、状態遷移、検索fallbackを維持する。

## Review Findings（2026-07-22 修正完了）

詳細監査: `dev-notes/current/67_v3_embedding_batch_review.md`

> PID 56797 のV3 PDFバッチと子workerの停止を確認後に修正した。
> 既存埋め込みの全件再計算は不要。初回再開時に保存済みV3 chunkから構造をbackfillする。

- [x] ~~F1（バグ）~~: `list_artifact_status.py` の `message` SQL → `COALESCE` に修正済み
- [x] ~~F2（設計不整合）~~: `unresolved`=failed+blocked, `informational`=empty/degraded に分離済み
- [x] ~~**F3（効率）**~~: 実行中PDFバッチのプロセス環境で`PDF_OCR_FALLBACK=0`を確認済み（二重OCR回避、2026-07-22）。
- [x] ~~F4（軽微）~~: `counts` が `unresolved`/`informational` 出力に含まれることを確認済み
- [x] ~~**F5（軽微）**~~: read専用ツールをSQLite URI `mode=ro`へ変更。
- [x] ~~**F6（高・再開整合性）**~~: `post_index_pending` checkpointと再開時の構造backfillを実装（再埋め込み不要）。
- [x] ~~**F7（高・埋め込み来歴）**~~: V3専用pipeline config、model-state fingerprint、互換性拒否、manifest fingerprintを実装。
- [x] ~~**F8（高・cutover gate）**~~: manifest/Chroma/FTS集合、構造version/fingerprint、pending状態をgate化。noteは検索対象のannotationだがcanonical構造から除外。
- [x] ~~**F9（中・部分PDF）**~~: timeout部分成功をdegraded/retryable化し、ページcoverageと未承認truncated gateを追加。
- [x] ~~**F10（中・commit整合性）**~~: V3 delete/FTS失敗をfatal化し、attachment別ID集合と実vector queryを検証。
- [x] ~~**F11（中・run固定）**~~: run code hashを保存し、実行中の変更を次write前に拒否。
- [x] ~~**F12（低）**~~: numpy等の配列型からembedding dimensionを取得できるよう修正。
- [x] ~~**F13（局所修復）**~~: stale HNSW sentinel自動清掃、元のHNSW設定復元、
  Chromaを正本としたFTS・構造・HNSWの差分修復CLIを追加。manifest coverage不一致は
  自動採用せずattachment単位の再取込へ送る。

## Waiting On Human Decision

- [x] ~~**LLM要約全件backfillの承認**~~ (2026-07-28)
  - 承認を得て実行済み。ただし提示した規模の見積もりは実測と乖離した（当初7,006要約と伝え、
    着地は23,020呼び出し）。小さい資料5件からの外挿だったのが原因で、ノード数の分布は
    中央値39・平均84と大きく偏っている。**この種の外挿は中央値と分布を見てから出すこと。**
- [x] ~~**Mistral OCRフォールバックの本番有効化判断**~~ (2026-07-27)
  - 判断不要になった。`MISTRAL_OCR_FALLBACK_ENABLE`はフラグごと撤去済み。Mistral OCRへ至る
    経路はすべて明示的な操作（`--reocr-candidates`への投入、`--submit`）の後ろにあるか、
    後で別途送るための候補を記録するだけで、通常のingestionが同期的に呼ぶことはない。
    既に明示的な操作の前に2枚目のスイッチを置いても、防ぐはずの障害（鍵があるのに黙って
    何もしない）を生むだけだった。

## Done

- [x] ~~OAuth管理画面からDB・目次・階層要約の状態確認と限定更新を行う~~ (2026-09-02)
  - 公開Citation Graphの`/admin/`へmanifest、監査gate、indexing lock、artifact、job履歴、進捗logを
    表示。固定catalogの差分取込＋構造更新、DB監査、構造更新、10件有料要約、Citation更新だけを
    独立processで実行する。単一job、同一origin、操作別確認語、actor記録、PID/job/token照合停止、
    proxy再起動後の継続、OS再起動後のinterrupted回収を実装。破壊的rebuildと任意commandは非公開。
    画面のパレット、文字組み、カード、ボタン、状態色はCitation Graph本体のトンマナに統一。
    索引・構造・目次の差分更新、監査、Citation Network差分更新をfail-fastで連結するクイック実行も追加。
    読み取り専用の更新状況確認で、各系統の未更新件数、対象キー、確認日時を永続表示する。
    確認は専用LaunchAgentでログイン時・30分ごとに起動し、単一job制御で更新処理との競合を避ける。
    review後、note差分と全Citation item・DOI/ISBN差分を判定範囲へ追加し、原本欠落・構造失敗・
    Citation error、45分超の期限切れ、書込み後の再確認待ちを区別。書込み正常終了後は確認jobを自動起動。
    Citation GraphとRemote MCPのLaunchAgent再登録は旧plist・loaded状態をsnapshotし、失敗時に復元する。

- [x] ~~Citation GraphのGoogle OAuth公開入口をローカル利用と分離~~ (2026-09-02)
  - localhost限定の現行Citation Graphを変更せず、別loopback portの認証proxyを追加。既存Remote MCPの
    Google OAuth資格情報と許可メールを共用し、state、PKCE、ID token、署名sessionを検証してから
    全画面・APIを転送する。Remote MCPと競合しないFunnel HTTPS 8443を使用する。
  - Citation Graph本体とOAuth proxyを別LaunchAgentとして管理し、ログイン時起動、異常終了時再起動、
    10秒throttle、install/status/restart/uninstall、local/public health確認、秘密値非複製を追加。

- [x] ~~旧backupと再生成可能cacheの容量整理~~ (2026-09-01)
  - 検索不能だったpre-M5未完成世代と、後発の検証済みrollbackに包含された2026-08-14の対象backup
    4件を削除。続けて現行active V3を`current-v3-full-20260901`へ検証付きで一式backupし、
    置換された旧`pre-h2s` rollbackも削除した。OCR cache、モデル、Granite環境は保持した。
    稼働中MCPがuv cacheを使用中だったため、`uv cache prune`は安全ロックを尊重して見送った。

- [x] ~~認証付きRemote MCPの独立HTTP起動口を追加~~ (2026-08-31)
  - stdio版`rag_mcp_server.py`と同じtool registryを再利用する薄い
    `rag_mcp_http_server.py`を追加。FastMCP Streamable HTTP、Google OAuth、確認済みメールアドレス
    allowlistを必須とし、待受はloopback限定。Tailscale Funnelの固定HTTPS URLからClaudeの
    Remote Connectorへ接続でき、従来のstdio起動は不変。
  - 2026-09-01にmacOS LaunchAgent管理を追加。ログイン時起動、異常終了時の10秒throttle付き再起動、
    秘密値をplistへ複製しない構成、install/status/restart/uninstall、ローカル・Funnel両OAuth
    endpointのhealth確認を提供する。

- [x] ~~V3 zone/policy/provenance/input scopeの基礎スキーマを追加~~ (2026-07-21)
- [x] ~~EPUB/HTMLのDOMブロック抽出、構造境界付きチャンク結合、表・zone保持を実装~~ (2026-07-21)
- [x] ~~事例MCP公開とMaintenance事例生成・レビューを停止~~ (2026-07-21)
- [x] ~~事例DBの通常経路を撤去し、復元可能なdry-run既定退避CLIを追加~~ (2026-07-21)
- [x] ~~構造V3要約をMaintenanceの単一生成経路へ変更~~ (2026-07-21)
- [x] ~~policy-aware bottom-up要約、30k縮約、scope、prompt分離、索引更新を実装~~ (2026-07-21)
- [x] ~~PDF抽出エンジン共通契約とPyMuPDF・Docling・NDLOCR-Lite基本アダプタを追加~~ (2026-07-21)
- [x] ~~Phase 2の固定採点・レポート・実資料候補選定ツールを実装~~ (2026-07-21)
- [x] ~~OCRベイクオフ8資料を選定し、manifestをfreezeして全8 annotationを作成~~ (2026-07-21)
- [x] ~~PyMuPDF・Docling・NDLOCR-Liteを固定8資料で完走し、比較結果と資料別ルーティング案を保存~~ (2026-07-21)
- [x] ~~V3 Chroma/FTS/manifest隔離、item/limit/dry-run/retry-failed付き再取込を実装~~ (2026-07-21)
- [x] ~~Zotero Local API待ちを解消し、所蔵EPUBでV3実データpilotを実行~~ (2026-07-21)
- [x] ~~EPUB pilot `U8RR2K2S`を1,263 chunks・90 leaves・coverage 100%・重複0・structure recoveredで取込~~ (2026-07-21)
- [x] ~~pilotの親item key `U8RR2K2S`とattachment key `ZFJT72IV`の対応を確認し、collection / manifest / ledgerが同じ資料を指すことを確認~~ (2026-07-21)
- [x] ~~EPUB pilotのcutover auditを実行し、body/back_matter/colophon/tocのzone分布を保存~~ (2026-07-21)
- [x] ~~EPUB pilotでextractive node要約160件を生成し、検索非対象であることを確認~~ (2026-07-21)
- [x] ~~再OCR候補、決定的gate、`--force-adopt --item`、補償付きV3正本採用を実装~~ (2026-07-21)
- [x] ~~leaf限定検索、policy filter、3経路RRF、direct fallback、provenanceを実装~~ (2026-07-21)
- [x] ~~V3 cutover全件監査CLI（coverage・zone・文字量差分・構造状態）を実装~~ (2026-07-21)
- [x] ~~YomiTokuアダプタ・エンジンを追加し8資料ベイクオフで実測（構造化能力でDoclingを上回る、CC BY-NC-SA非商用）~~ (2026-07-21)
- [x] ~~DeepSeek-OCRを実機検証の結果Apple Silicon処理負荷が実用外として候補・実装・モデル重みごと除去~~ (2026-07-21)
- [x] ~~Mistral OCRアダプタ・エンジンを追加し実APIで検証（8資料平均で最高スコア、bbox+type応答schemaを実機確認）~~ (2026-07-21)
- [x] ~~ベイクオフ採点バグ（markdown装飾・短anchor希釈）を修正し全エンジンを再採点、回帰テスト追加~~ (2026-07-21)
- [x] ~~Mistral OCR資料単位フォールバックをingestionへ実装（三重opt-inゲート、既定無効）~~ (2026-07-21)
- [x] ~~`EngineRegistry.select()`をDocling既定＋PyMuPDF fast-path gate（outline+埋込テキストのみ）へ実装~~ (2026-07-21)
- [x] ~~PDF解析エンジンと資料別ルーティングをユーザー承認（Docling既定、YomiToku/Mistralはopt-in、フォールバック粒度=資料単位）~~ (2026-07-21)
- [x] ~~.env/.env.exampleをカテゴリ別に整理し、実使用変数の過不足を解消~~ (2026-07-21)
- [x] ~~Doclingの固定30分タイムアウトが大型資料の処理済み分を全破棄する問題を修正~~ (2026-07-22)
  - Docling自身の`PdfPipelineOptions.document_timeout`（1700秒）を有効化。超過時はDocling内部でページ取得を打ち切りつつ、既に変換済みのページはそのまま保持して`PARTIAL_SUCCESS`を返す（例外にならない）。外側の`DoclingWorker`の強制killより先にこちらが働くため、正当に時間のかかる大型資料でも作業を失わない。
  - `extract_chunks_from_pdf_with_docling`は`quality_info["truncated_by_timeout"]`で部分成功を明示する。
  - 外側`DoclingWorker.timeout_sec`は1800→3600秒に緩和し、「本当にハングした場合」専用のbackstopへ役割変更（単一ページがネイティブOCRコード内でPythonに制御を返さず固まるケースなど、Docling自身のループ内チェックでは検知できないケース向け）。
  - 当初検討していたCPU使用率ベースのliveness detection（Sonnet subagent, task #10）はこの修正で不要となり中止（`docling_worker.py`に変更は未反映のまま、実装差し替え済み）。
  - 既存テスト18件（test_docling_extract.py / test_extraction_engine.py / test_docling_worker.py）は全通過。モックの一つに`ConversionStatus.SUCCESS`を追加。

# 2026-09-29 CI coverage予算のLinux差分修正

- [x] **新規防御分岐を直接テストする。** PDF詳細レイアウト取得失敗時のblock fallbackと、
  re-OCR構造fingerprintが安定しない場合の拒否を回帰テストで固定した。
- [x] **プラットフォーム差の上限を補正する。** Linux CIでのみ未到達になる既存の
  `pdf_extract.py` 4文と `text_utils.py` 1文をcoverage予算へ反映した。

# 2026-09-29 明示承認付きZotero収録

- [x] **検索と書込みを二段階に分離する。** 24時間有効・単回実行のimmutable proposalと、
  完全一致する承認句を要求する実行ツールを追加した。
- [x] **Zotero自身の許可を必須にする。** Local API runtime authorizationのネイティブ
  Allow / Always Allow / Denyを通し、永続API keyをMCPへ渡さずに書き込む。
- [x] **収録境界を固定する。** 重複再検査、PDF download host allowlist、250MB上限、PDF magic、
  3段階file upload、収録PDFの対象限定再索引を実装した。
- [x] **回帰テストと利用ガイドを追加する。** proposalの無書込み・失効・再利用拒否、承認、
  upload、redirect拒否、MCP tool公開を自動テストで固定した。
- [x] **Linux coverageを安定化する。** CI実行順で未到達になった既存citation更新のskip、
  DOI解決成功、mapper例外分岐を直接テストし、環境依存の偶然の到達に頼らないようにした。
- [x] **EPUB添付にも対応する。** PDFと同じ承認・allowlist・容量制限・Zotero upload・
  対象限定再索引を使い、ZIP内`mimetype`が`application/epub+zip`であることを検証する。
# 2026-09-29 Maintenance進捗バー

- [x] **実行中ジョブに進捗バーを表示する。** ログに`PROGRESS current/total`があれば実数、
  なければステップ位置と経過時間からの目安を表示し、完了前は99%以下に制限する。
- [x] **概算を明示する。** 実測・目安の別、現在/全ステップを併記し、概算時はストライプ表示、
  reduced-motion環境ではアニメーションを停止する。

# 2026-09-29 承認済み取得元とAI追加タグ

- [x] **取得元ドメイン制限を外す。** PDF・EPUBはユーザー承認済みの任意の直接HTTPS URLと
  HTTPS redirectを許可し、容量・ファイル形式検証は維持する。
- [x] **AI追加資料を識別可能にする。** 追加する親Zotero itemへ固定タグ`AI-added`を付与する。

# 2026-09-29 Zotero 9書込み互換性

- [x] **Local API書込みの対応版を正しく判定する。** `Zotero-Server-ID`がないZotero 9を
  停止・設定不良と誤診せず、Local API書込みにはZotero 10以降が必要だと版番号付きで通知する。
- [x] **Web APIへ安全にフォールバックする。** `ZOTERO_USER_ID`と書込み権限付き
  `ZOTERO_API_KEY`が揃う場合は、承認済みproposalをWeb API経由で追加する。ファイルuploadの
  `prefix`/`suffix`も反映し、Zotero 10以降では従来どおりnative authorizationを優先する。
- [x] **承認経路をClaude UIへ一本化する。** 公開MCP toolから承認句付き二段階操作を外し、
  destructive annotation付き`import_zotero_candidate`をUI確認後に直接実行する。
- [x] **Local API認可を再利用する。** `Always Allow`で得たキーをserver IDとともに権限600で
  保存し、呼出しごとの認可ダイアログとremote timeoutを防ぐ。401時は破棄して再認可する。
  認可画面を操作できない場合は30秒で打ち切り、Macのunlockと補助コマンドを案内する。
- [x] **事前採番した新規itemを新規作成として送る。** 同一request内で添付から親を参照するため
  親・添付のkeyは維持し、両方へ`version: 0`を付けてZoteroの428を解消する。
- [x] **Local APIではZotero採番へ切り替える。** `version: 0`付き事前keyもLocal APIで
  `primaryData not loaded`になったため、親をkeyなしで作成し、返却keyを使って添付をkeyなしで
  作成する二段階フローへ変更する。Web API fallbackも同じ経路を使う。

# 2026-09-29 韓国語PDF品質判定

- [x] **韓国語本文を英語破損と誤判定しない。** Hangul比率20%以上の本文には英語common-word
  欠落規則を適用せず、正常な韓国語PDFを`content_corruption`へ分類しない真偽テストを追加する。
- [x] **対象修復後の索引公開を復旧する。** 韓国語PDFと新規Leow添付を対象索引化し、Chromaにのみ
  あった85 IDを既存repair経路でFTSへ補完、HNSW実queryを検証した。DB監査は616/616・失敗0・
  global failure 0で合格した。

# 2026-09-29 Zotero取込の巻号ページ保存

- [x] **候補メタデータを欠落させない。** `volume`・`issue`・`pages`を候補契約とimmutable
  proposalに保持し、J-STAGE・CiNii・NDLの取得結果から正規化する。
- [x] **Zotero論文項目へ書き込む。** journalArticle作成時に`volume`・`issue`・`pages`を送信し、
  巻号と開始・終了ページの回帰テストを追加する。
- [x] **出版社も保持する。** J-STAGEの入れ子publisherを候補へ正規化し、論文と図書の
  `publisher`、図書の`volume`をZoteroへ送る。

# 2026-09-29 クイック実行中のZotero追加競合

- [x] **DB監査直前にZotero差分を再確認する。** クイック実行の最初の索引対象確定後に資料が
  追加されても、監査前の追い込み差分取込でmanifest・本文索引へ反映してから監査する。
- [x] **追い込み処理を有界に保つ。** 再確認は1回だけとし、変更のない通常時は既存の差分skipを
  利用する。ジョブ定義の順序と、最初と再確認が同じ安全な取込commandであることをテストする。

# 2026-09-29 日本語再OCR候補のエンジン選択

- [x] **候補JSONの実schemaから言語を読む。** 候補生成側が出力する`language: ja`を取込側でも受け、
  日本語の縦組み画像PDFをDoclingへ戻さずNDLOCR-Liteへ送る。旧`lang`入力との互換性も維持する。

# 2026-09-29 Zotero収録の重複書込み防止

- [x] **検査と書込みをプロセス横断で直列化する。** 別MCPプロセスやタイムアウト後の再試行が同時に
  走っても、最終重複検査からZotero書込みまでを単一file lock内で実行する。
- [x] **完全一致を上書き不能にする。** DOI・ISBN等のidentifier一致、または取得元URL一致は
  `allow_duplicate=true`でも拒否する。許可可能なのは類似タイトルの別資料だけとする。

# 2026-10-03 添付ファイル名変更への追従

- [x] 内容一致で差分取込をskipする場合も現在の原本パスを保存する。
- [x] 原本監査は添付ID内の唯一の署名一致候補へ追従し、通常のページ監査を維持する。
- [x] 曖昧な移動・内容変更・照合情報欠落を明示的に失敗させ、関連33テストを確認する。
- [ ] 実行中サービスへの反映と全DB監査の再実行（この環境では未実施）。

- 2026-10-03 再実行：service restartはlaunchctl権限で拒否、全DB監査はZotero接続で停止。
  添付限定原本監査はwriter lock内で実行して合格（欠落・読取不能・孤立・参照切れ0）。
  service反映と全DB監査合格は引き続き未完了。


### 2026-10-08: 未処理PDFの後回しと検索再開

- ユーザーの指示で差分インデクサーをSIGINT停止。処理中の8M827WG3は添付単位の補償処理で巻戻し、Chroma/全文索引の残行0を確認。書込みロック下でバックアップ後、残存inflight印のみ除去した。
- 完了済みRPW9Y5TNのみの限定実行で追加埋込み0、HNSW最終検証成功。manifest添付678、notes39、inflight0、post_index_pending0、hnsw_validated=true。
- scripts/run_db_audit.pyを再実行したが、要求686添付に対し未登録PDF8件でexit2。監査基準は変更せず、不合格を管理状態へ記録した。監査は照合段階で停止しており、後続の全監査合格は未確認。
- MCP/Graph/Proxyを再起動。各管理スクリプトのstatusでlocal/public OAuth、Graph/Proxy応答ok。管理バックエンドの状態をdata/quality/pdf-deferral-admin-status.jsonへ記録。実ブラウザ画面は未確認。
- 最新の巻戻し後バックアップ: data/backups/completed-before-pdf-deferral-20261008。別途data/backups/recovery-point-pre-index-20261008にraw＋保存済み全ベクトルと復旧証明を保持。
- 復旧コピー検証の自己cosine距離が-6 float32 epsとなり、旧下限-5 epsで誤判定した。検索プローブの丸め許容幅を対称±10 epsへ修正。ベクトル一致の許容幅は既存±5 epsを維持し、全件照合・検索70プローブ・再オープンは成功。
- 有料OCR/LLMは実行していない。未処理PDF8件の取込み再開と全DB監査合格は未完了。更新中も旧検証済みDBで検索を続ける世代分離は次回更新前の課題で、今回未実装。
- Herdr: w1:tX/w1:pZの限定最終処理exit0、w1:tZ/w1:p11の全監査exit2、w1:t0/w1:p12のバックアップ準備exit0。

### 2026-10-08: 埋め込み中の検索継続

- 検索用Chroma・全文索引・relations・manifestを同一の保存世代へ分離し、更新用DBのwriter lockから独立させた。管理画面の差分更新は検索継続wrapperを使用する。子の保守処理へ検索用パスを継承せず、明示的な有料機能offも保持する。
- 初期コピーは678添付・本文588,741・要約8,127件。実検索とclose/reopen成功。全監査未合格の事実を保持し、今後の検索世代更新には従来どおり全監査合格を要求する。
- 対象8添付のdry-run成功後に埋め込みを再開。実writer lock保持中も検索側gateが非ブロックで、保存vectorによる実検索が成功した。終了後の全DB監査を同じHerdrペーンへ連続実行として予約した。未処理8件の完了・全監査合格はまだ未確認。有料OCR/LLMは強制off。
- 関連170テスト合格・2skip。search_snapshotは81文すべて到達。fatal lint・compileall・関数サイズ・文書参照検査も合格。MCP/OAuth/Graphの各statusはok。管理画面は検索件数・保存時刻を表示する実装を反映したが、ブラウザ目視は未実施。
- Python SQLiteのChroma FTS5 NUL文書に対するquick_check不一致は新規native controlでも再現。コピー検証のみ全FTS本文一致と再現を必須条件に区別し、原本・監査基準は変更しない。
- 復旧用バックアップと旧検索コピーは保持。設計・検証手順はdeveloper/search-snapshots.md。検索コピー公開はHerdr w1:tX/w1:pZ exit0、並行検索検証はw1:t0/w1:p12成功。現在の埋め込みと後続監査はw1:tX/w1:pZで継続中。

### 2026-10-10: 管理画面の工程選択と課金同意

- 処理カードを工程チェックボックスと一括実行へ置換。既定は従来クイック実行の4工程、監査直前の差分再確認を維持する。文書構造はライブラリ、階層要約は構造と監査を前提として、未選択時は依存工程を未選択・グレーアウトする。
- サーバーが選択IDを検証して所定順へ組立て、選択工程と同意をジョブ記録へ保存。既存runnerの単一実行・失敗時停止を使用する。任意commandの受付や有料処理の実実行は行っていない。
- ブラウザ確認語入力を廃止。課金可能性のある工程では毎回初期offの同意チェックを要求し、APIでも厳密booleanで検証する。停止は通常の確認ボタン。CLIの確認方法は維持。
- 関連71passed/3skip、admin_planの24文すべて到達。DOMハーネスを別途実行し、既定選択・依存解除・polling時保持・同意なし拒否・取消を確認。fatal Ruff、compileall、function/lint ratchet、文書参照、diff検査合格。実ブラウザは利用可能backendなし。
- Herdr socketとlaunchctl kickstartは現在のsandbox権限で拒否。通常runnerで検証済みだがサービス反映は未完了。権限制限のない端末で `.venv/bin/python scripts/manage_citation_graph_service.py restart` が必要。既存未コミット変更とstaged修復ファイルを保持。DBや埋め込み処理は今回変更しない。

### 2026-10-10: 工程一覧が空になる旧サービス混在への案内

- 新JSと旧稼働サービスが混在するとstatusにstagesがなく、工程選択が空になる。工程一覧欠落時に何もない実行欄を表示せず、サービス再起動・再読込の具体的な案内を表示する。選択実行は一覧取得まで出さない。
- 旧statusでの案内と新status復帰をDOMハーネスへ追加。launchctl再起動は再試行も権限制限で失敗、稼働サービス反映は未完了。実API応答の直接確認はこの環境から未実施。

### 2026-10-10: 管理画面サービス反映

- 利用者が権限制限を解除後、manage_citation_graph_service.py restartはexit0。起動完了後のstatusでlocal Graph、local/public OAuth proxyすべてokを確認。工程定義は7項目、既定4工程を確認。管理画面HTTP302は未認証の正常redirect。認証済み実画面の目視確認は未実施。前項のサービス反映未完了は解消した。

### 2026-10-10: 簡易更新確認の高速化と工程リスト

- Zotero一括書誌を添付・ノートのparent cacheで共有し、個別再取得を削減。通常確認はSQLによる保存状態・欠落・失敗・要約構造指紋の簡易確認とし、全チャンク再構築と要約索引全件照合は--detailedへ分離。全DB監査の条件は維持した。
- 同一入力時だけローカル照合を再利用。manifest、relations/ChromaのDBとWAL、実装、保存設定、対象資料集合の変更で無効化。照合中の変更時は再利用署名を残さず、署名は管理status APIへ送信しない。
- 実測は旧確認154.4秒、簡易確認41.3秒（各ログ生成開始からgenerated_atまで）。別の簡易実行40.2秒。関連58passed/2skip、fatal Ruff・compileall・function/lint ratchet・文書参照検査合格。
- 工程のチェック欄はグリッドから実行順の縦1列へ変更。checkboxは説明の左へ配置し、カードの最低高さを除去。簡易確認・索引整合性未検査を画面へ明示した。サービス再起動成功、Graph/local/public OAuth proxy正常。
- Herdr w1:t11/w1:p13の実測確認exit0。関連テストはw1:t0/w1:p12 exit0。実ブラウザの目視は未実施。

### 2026-10-10: 承認済み対象資料のMistral OCR品質検証

- 対象1PDFのみ有料OCRを実行。writer lock下でChroma APFS clone、manifest、全文索引/relations SQLite backupを保存。大容量原本を一時PDFへ分割した。
- 80/195頁取得後の原本画像との比較で、品種名欠落と架空の反復を検出。画像のみ、見開き片側crop、回転、OCR3の代表6サンプルでも改善不十分のため追加送信を停止し、採用を拒否した。成功応答は計86頁（原本unique80頁）/8request、HTTP400は2request。195頁完走・DB反映は未達。
- manifest、対象Chroma1040行、全文索引1027行のbackup同一、検索snapshot不変を検証。700添付/HNSW検証済み/既存全監査completedを保持。MCP/Graph/publicproxy正常。DB変更なしのため全DB監査再実行は行っていない。
- 一次証明とraw結果はdata/quality/rice-ocr-20261010/completion-report.json、backupはdata/backups/pre-rice-mistral-20261010。Herdr w1:t12/w1:p14の最終検証exit0は原DB保持の検証成功を意味し、OCR品質合格ではない。品質改善には別の手段が必要。

### 2026-10-10: 原画像校訂の検索補助を反映・全監査合格

- 表の自然な反復は保持し、架空のOCR出力と区別する方針へ変更。本文179頁の4,358列候補を無料認識したが、未確認候補は採用しない。原画像で付録88見出しを確認し、品種85位置・分類2・未確定1を区別、14箇所を原字へ校訂した。
- 確認済み付録85見出しと代表表9品種名・地域の計94件を、原頁・bbox・画像SHA・校訂証跡付きの補助として採用。既存1,027本文のIDと文字列を保持し、対象1,121本文と全文索引の完全一致、原本SHA不変を検証した。原本・raw OCR・変更前DBのバックアップは保持。
- 対象専用のローカルadapterから既存の補償付き単一添付writer・構造再構築・HNSW検証を使用。汎用抽出コードと全監査条件は変更せず、品質フラグも保持。今回の反映では有料OCR/LLMを呼んでいない。
- 全DB監査は700添付のZotero照合・原本照合・DB gateすべて合格。検証済み検索世代へ公開・サービス再起動後、校訂名の全文検索、保存vectorでの実検索、MCP/Graph/local/public OAuth正常を確認した。
- 管理状態は監査completed/gate合格/HNSW正常/inflight0。実statusを現行admin.jsのDOMハーネスで描画して合格表示を検証した。ブラウザbackendなしのため実画面の目視は未実施。
- 全巻校訂・全属性転記は未完了であり、94件の補助反映を全文OCR置換の成功とは扱わない。一次証明・再生成/検証スクリプトはdata/quality/rice-ocr-20261010/adoption-completion-report.jsonから参照。Herdr w1:t12/w1:p14で取り込み・照合・全監査・公開検証を完了。

### 2026-10-11: 文書構造の未復元を失敗・処理待ちから分離

- 簡易更新確認は文書構造を未処理・更新待ち・処理失敗・その他要確認・章立て未復元へ分離。flat_fallbackは本文検索可能な保存済み状態としてpending/failedへ含めない。失敗/blocked/unavailableや更新中・staleは優先して別判定し、平坦構造を理由に隠さない。
- 管理画面に各内訳と「章立て未復元（本文検索可）」を表示。旧応答との互換表示を維持し、JSの版を更新。DB監査条件・原本・チャンク・構造DBは変更しない。
- 実再集計は未処理0・更新待ち0・処理失敗0・その他要確認0・章立て未復元213。現行JSで実reportの表示文言を検証。証明はdata/quality/structure-freshness-display-20261011.json。サービス再起動成功、Graph/local/public OAuth正常。ブラウザ目視は未実施。
- 関連48passed/2skip、fatal Ruff合格。Herdr w1:t11/w1:p13のテスト、w1:t12/w1:p14の実更新確認はexit0。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-11: 階層要約の差分更新を全対象へ拡張

- 管理画面の階層要約から最大10件の制限を外し、既定limit=0の全差分対象へ変更。表示を「階層要約の差分更新（全件）」へ統一。10並列、DB監査gate、更新済み要約のskip、有料API同意は維持する。今回の操作は実行範囲の設定変更であり、有料要約生成は開始していない。
- 固定argvと工程選択の双方を検証し、関連37passed/1skip、fatal Ruff合格。サービス再起動後のGraph/local/public OAuthと実管理状態の全件表示を確認した。Herdr w1:t11/w1:p13のテストexit0。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-11: 検索コピーの容量不足復旧と世代整理

- 管理HTTP500の原因は検索用SQLiteコピー中のdisk fullと、異常終了したジョブ状態の保存失敗。全DB監査自体は合格後で、有料階層要約は未開始。未公開の失敗コピー3個・参照もopen handleもない旧4世代を整理し、空き容量を約0.1GiBから36.8GiBへ回復。原本・正本DB・復旧バックアップは保持した。
- 公開前にコピー必要容量を検査し、失敗した自分の途中コピーをfinallyで除去。公開の前後に完成済み旧世代を整理する。現世代・直前世代・lsofで使用中の世代は保持、検査不能時は削除しない。バックアップや未知のディレクトリは対象外。運用条件はdeveloper/search-snapshots.mdを参照。
- 管理statusのENOSPCは原因と空き容量確保を案内するHTTP507へ変更し、他のOSErrorは隠さない。関連42テスト・function/lint ratchet・fatal Ruff・compile検査合格。単独実行時の既存検索テストのimport環境汚染も除去した。
- 最新701添付の監査済みDBの検索コピー公開・サービス再起動を完了。実データと現行status handlerを認証差替えTestClientでHTTP200確認、実ブラウザ目視は未実施。最終空き容量約39.8GiB。証明はdata/quality/disk-full-recovery-20261011.json、整理記録はdata/quality/search-copy-cleanup-20261011.json。有料処理は再開していない。
- Herdr w1:t11/w1:p13のテストexit0、w1:t12/w1:p14の再公開exit0。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-11: 旧バックアップ・復旧作業コピーの整理

- 前回の整理対象外だった旧完全バックアップ・障害保存・復旧試作コピーが容量の大半を占めていた。正常な変更前完全バックアップ1世代と現行/直前検索世代を保持し、置換済みの10artifactをwriter lockとopen handle検査下で削除。古い保存vectorの重複SHA256一致と復旧証明を確認し、小さい診断証明をdata/qualityへ退避した。
- 残す完全バックアップは本文・要約のnative実検索とclose/reopen、全文索引/relationsのSQLite quick_checkに合格。原本・有料OCR応答・校訂証拠・モデル・稼働DBは保持。検索世代や全DB監査の結果は変更しない。有料処理なし。
- du集計でdata約151GiBから45GiB（約48GB）へ減少。APFS共有ブロックのため削除した論理容量約106GiBと物理回収量は異なり、df空き容量は約39.8GiBから102.9GiBへ回復。残存主要用途は検索2世代約20GiB、完全バックアップ約9.9GiB、稼働Chroma約7.7GiB、モデル約4.3GiBと全文/関連DB・OCR等。
- 一次証明はdata/quality/recovery-retention-20261011.json。復旧完了後の保管・整理条件をdeveloper/search-snapshots.mdへ記録。Herdr w1:t12/w1:p14の検証・整理exit0。Graph/local/public OAuthの正常応答確認。既存未コミット変更とstaged修復ファイルは保持。

### 2026-10-11: Zotero書誌入力の検証と姓名・言語対応

- 著者オブジェクトを文字列化し、未知のitem_type等を無視する経路を修正。確認ツールはZotero照会前に検証し、準備時・書込み直前にも共通検証を適用。既存保存proposalにも実行時に適用する。不正な型・欄名・雑誌項目が消える資料種別を拒否し、修正すべき欄をエラーで案内する。
- 明示的なfirstName/lastNameと単一nameを保存、文字列名は推測分割しない。文字列化済みobject名は拒否し、空白と完全重複著者・同一名だけのカンマ反復を正規化する。language・extraを保存、巻号頁・既存metadataリンク添付は維持。確認/準備に実payloadのzotero_previewを追加し、公開ツール説明へ入力形式を記載。
- 関連77テスト合格（入力拒否時のwriter未到達・確認前のAPI未到達・正しい姓名/団体/巻号頁/言語・実payload一致・既存目録adapterを含む）。function/lint ratchet・文書参照・fatal Ruff・compileall・src.cli import・diff検査合格。計測付き関連74テストで追加実行行の未到達0を確認し、品質予算は緩めていない。
- 実Zotero書誌・添付の更新や有料API処理は未実行。MCP再起動後local/public OAuth正常。Herdr w1:t11/w1:p13の検証exit0。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-11: MCPから原本PDFの紙面画像を取得

- get_source_pageを追加。chunkの添付/頁参照、または添付ID＋物理PDF頁指定から、Zotero Local APIの原本を画像として返す。範囲拡大と回転を提供し、MCP TextContentに頁情報・画像署名、ImageContentにJPEGを返す。MCP指示でOCR確認と既存のreport_chunk_qualityへ接続した。
- 同期未完了・PDF以外・暗号化・頁/範囲不正は理由付きで拒否。ユーザー入力の任意パスを受けない。worker threadで原本を読み、長辺1800px/6MiB上限でメモリ内生成。画像キャッシュを蓄積せず、OCR/LLM・原本/DB変更なし。
- 実Zotero原本1頁の取得と表・文字の画像目視を確認。一次証明はdata/quality/source-page-verification-20261011.json。関連44テスト（実PDF、crop/回転、同期不備、MCP画像serialization、品質ratchet・文書参照）合格。新規render module41文すべて到達、wrapper追加実行行も未到達0。fatal Ruff・compileall・src.cli import・diff検査合格。
- MCP再起動後local/public OAuth正常。実Claudeクライアントの描画確認は未実施。PDF skillの画像確認手順を使用。Herdr w1:t11/w1:p13の検証exit0。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-11: 外部OCR済み資料のMistral送信除外

- 外部でOCRしたPDFは内部の有料処理履歴がないため、明示的なno-mistral-ocrタグで送信を禁止する方式を実装。親資料のタグは全添付へ、添付のタグはその添付へ適用。品質判定・通常索引・階層要約を除外せず、不足の記録は保持する。
- Batch候補解決で除外し、アップロード前と課金ジョブ作成前にZoteroから最新タグを確認。uploaded状態やアップロード中のタグ追加でも課金job作成を拒否。直接refetchの送信直前も検査。照会不能時はfail closed、保存raw応答の再利用とstaged採用は可能。
- 関連92テスト合格・新規policy37文すべて到達。function/lint ratchet・文書参照・fatal Ruff・compileall・src.cli import・diff検査合格。slow取込baselineは明示実行し手元baseline未生成のため5skip/1deselected。有料機能offで実行。Herdr w1:t11/w1:p13の検証、w1:t12/w1:p14のslow検証はexit0。
- 実Zoteroのタグ付け、DB変更、有料API処理は行っていない。対象6件は利用者による親資料/添付へのタグ指定待ち。未来のCLI起動から修正版を使用する。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-11: 外部OCR済みPDFの再OCR禁止タグ

- ocr-completeを実装。親資料/添付のタグで既存PDF文字層から取込み、NDLOCR/Docling・頁補修・Tesseract fallback・Mistral Batchへの再投入を止める。明示再OCR経路でもタグが優先。no-mistral-ocr単独の意味は変更しない。
- 空/品質不足/欠落の記録とsource coverage検証は維持し、タグを品質合格とは扱わない。Batch候補除外と送信直前の最新タグ検査も適用。送信済みjobは取消不可、対象はPDF。
- 関連134テスト合格、policy42文すべて到達。function/lint ratchet・文書参照・fatal Ruff・compileall・src.cli import・diff検査合格。slowは手元baseline未生成のため5skip/1deselected。Herdr w1:t11/w1:p13の検証、w1:t12/w1:p14のslow検証はexit0。
- 実Zoteroタグ付け・実DB更新・有料API処理は行っていない。次のCLI起動から適用。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-12: Citation Networkのコレクション取得をLocal APIへ変更

- 起動中ZoteroのSQLiteへのnolock読取りがunable to open database file、通常ro読取りもdatabase is lockedとなることを実測。コレクションと所属資料をLocal APIのページング取得へ変更し、階層path・空collection・循環parentの終了を維持した。接続失敗時はZotero起動とローカル通信設定を案内する。
- 関連28テスト合格、新規module34文すべて到達。function/lint ratchet・文書参照・fatal Ruff・compileall・src.cli import・diff検査合格。広い例外を減らしlint予算を縮小。DB原本変更・有料処理なし。
- Graph再起動後、実/api/collectionsはHTTP200、7コレクション・所属84件。Graph/local/public OAuth正常。Browser skillで確認を試みたが利用可能browserなしのため実画面目視は未実施。証明はdata/quality/zotero-collections-verification.json。Herdr w1:t11/w1:p13の検証、w1:t12/w1:p14の再起動はexit0。既存未コミット変更とstaged修復ファイルを保持。

### 2026-10-12: 本文のない退役資料を要約更新待ちから除外

- 簡易要約freshnessが空のdocument_structuresと旧stale状態を数え、処理対象外2件を永続的な更新待ちとして表示していた。現inventoryかつdocument_nodesを持つ資料へ待機集合と旧summary指紋照合を限定。親のない添付もcanonical item keyでinventoryへ含める。古い状態/本文の削除や要約の再生成は行わない。
- 空構造・退役資料・旧summary指紋・現本文のstaleを区別する真偽テストを追加。関連24テストとfunction/lint ratchet・文書参照合格。Herdr w1:t11/w1:p13の検証、w1:t12/w1:p14の実更新確認を実施。実再集計でsummary pending/attentionは0。有料OCR/LLMなし。

### 2026-10-12: プロジェクト全体検証と潜在障害の修正

- 管理・OCR・保存/監査を3サブエージェントで分担レビューし、親が修正を統合・再検証した。空/非通常原本の同期待ち表示、HTML保存フォルダの共通ファイル解決、工程起動OSErrorの理由付きfailed保存、古いロック削除失敗時の無限再試行停止、破損した置換ロックの安全なreleaseを修正。
- 検索公開はwriter lock内で監査fingerprintを再検証し、監査終了から公開までの別writer更新を拒否。テスト収集時の実検索snapshot環境混入を隔離し、取込用fixtureのAPI引数を現実装へ追従。既存の実データ書込みguardを維持。契約詳細はdeveloper/search-snapshots.mdとdeveloper/development.md。
- CIと同じ非slow/corpusの計測付き全テストは2,100passed/2skip/9deselected（97.63秒）。coverage予算check・function/lint ratchet・文書参照・fatal Ruff・compileall・src.cli import合格。Nodeで管理UIの依存選択・polling保持・課金同意・取消・旧service案内を検証した。slow/corpusも明示実行したが、比較baseline未生成で9skip。実画面の目視と実コーパスbaseline比較は未検証。
- 全DB監査は728添付・703資料で合格、自動修復なし。検索コピーは本文661,436・要約8,680のnative検索/close/reopen検証後に公開。Graph/MCP/local/public OAuthとcollections HTTP200正常。有料OCR/LLM・原本変更なし。既存正常backup・旧検索世代を保持した。
- 一次証明はdata/quality/full-verification-20261012.jsonと同日のfull-tests/full-coverage/full-db-audit/corpus-testsログ。Herdr全テストw1:t11/w1:p13・監査/サービスw1:t12/w1:p14はexit0、分担確認はw1:t13/w1:p15・w1:t14/w1:p16。開始時の作業差分は/tmp/zotero-full-check-before-20261012へ保存。今回差分だけをコミットし、既存作業とstaged修復ファイルを保持。

### 2026-10-12: 実資料の比較ベースラインを整備

- PDF/EPUB/HTMLの5資料を隔離データ面で初回・変更なし・品質再確認の3回処理。本文296チャンクのハッシュが既存DBと一致し、原本文字列と代表PDF紙面を確認した。縦書きPDFの既存認識ノイズは品質合格とは扱わず、挙動比較の制約として記録。
- 構造復元は保守的に見送る71添付に、境界を確認した成功3添付を加え74添付。成功例の全境界を文字列確認し先頭/末尾紙面を目視。不自然な注の階層を持つ別候補は採用せず、成功/見送りの両方が必須のテストを追加。
- 取込記録器の存在しないscope列参照とSQLエラーの隠蔽を修正。PDF cacheも一時領域へ隔離。失敗工程・空本文・空manifestの基準採用を拒否する検査を追加。安全性・function/lint ratchet・文書検査19件とfatal Ruff合格。
- ローカルbaselineはtests/baselines/、確認証跡はdata/quality/baselines-20261012/へ保存しGit対象外。有料API・本番への取込なし。既存未コミット作業とstaged修復ファイルを保持。手順はdeveloper/development.md。
- slow/corpus比較は10passed/0skip/2,104deselected（381.66秒）。Herdr w1:t11/w1:p13はexit0、安全検査w1:t12/w1:p14もexit0。前回未検証の9件を補完し、成功/見送り必須の1件を追加した。依存ライブラリの非推奨警告のみ。

### 2026-10-12: 未コミット変更の最終確認と公開準備

- 監査の限定修復・工程選択UI・同期待ち保留・原本名追従・OCR Batch候補更新の残存差分を確認し、関連実装/テスト/契約/運用文書をまとめてコミット。別プロジェクト用WORKSPACE_MCP_IMPLEMENTATION_HANDOFF.mdは対象外で保持。
- READMEと導入・設定・日常操作の「監査は読み取り専用」という旧説明を、バックアップ後の限定修復と全再監査へ更新。管理画面の工程選択・同意欄の案内と手順の欠番を修正。監査scriptの旧docstringも訂正。
- CI相当の計測付き全テスト2,099passed/5skip/10deselected（87.47秒）、coverage budget合格。Node依存検査は同梱runtimeで別途実行し、工程依存・polling・初期選択・同意・取消・旧service案内のDOM検証合格。fatal Ruff・compileall・公開entrypoint import・文書7テスト・diff検査も合格。直前のslow/corpus10件合格結果も保持。
- 証跡はdata/quality/pre-push-tests-20261012.log。Herdr w1:t11/w1:p13の全検証exit0。有料処理・実データ更新なし。SSHでorigin/mainへ公開後、GitHub Actionsの結果を確認する。

### 2026-10-14: 添付不一致のOCR待機原因を特定・表示を修正

- 実監査で管理記録のみの添付が1件、本文のみの添付は0件と特定。新規106頁の画像PDFをMistralへ保留する経路は原本管理記録を残すため、本文0件との不一致とcoverage不足で全gateが停止していた。既存本文の破損ではない。実処理台帳のblocked/awaiting_mistral_ocr_batchと対象ログを照合した。
- cutover報告に双方向の添付差分・資料名・処理台帳に基づくOCR待機理由を追加し、CLI・監査status・管理UIへ表示。台帳根拠なしの欠落と記録なし本文は別の理由で案内する。課金同意と外部OCR済みPDF/ocr-completeの対応を明示し、監査条件と自動修復範囲は変更しない。JS cache版と利用者向け障害案内も更新。
- 全回帰2,100passed/5skip/10deselected（100.84秒）、coverage予算・fatal Ruff・compileall・関連121テスト・UI/文書21テスト合格。Node DOMで添付ID/資料名/OCR待ち表示とundefined未表示も検証。
- 全監査を再実行し、Zotero照合734添付・原本照合は合格、全gateは同じ未索引1件でexit2。管理状態データで対象名とOCR待機理由を確認。サービス再起動exit0・Graph HTTP200。Herdr全テスト/再起動w1:t11/w1:p13、監査w1:t12/w1:p14。証跡はdata/quality/attachment-mismatch-20261014/。
- 利用者からOCR済みPDFへ差替え済みとの連絡があったが、Local APIの参照添付は依然旧ファイル（106頁/9,531,967byte/全文文字層0文字）。所在/同期反映を質問して再取込を保留。実データ修復・有料APIなし。旧監査報告を退避済み。差替え反映後に変更前DBをbackupして対象取込・全再監査へ進む。

### 2026-10-14: 未OCR残件と監査通過資料の単独処理

- OCR待機台帳を索引freshnessへ加え、stat一致でも残り索引へ重複なく計上。更新状況下へ件数と資料名/添付IDを表示。階層要約の選択依存を外し、要約とCitationを索引更新なしで単独実行可能にした。要約の全差分・10並列・課金同意は保持。
- 全gate条件を維持し、indexed_gateを別途生成。本文0件の管理記録のみOCR待機添付とそのcoverage不足だけを分離し、個別passedかつ待機添付を持たない資料の許可集合を記録する。原因不明の欠落・余分本文・FTS不整合・HNSW未検証・inflight等は拒否する。要約CLIは許可集合、外部監査証跡、現世代fingerprintを厳密に適用する。旧報告/世代変更は独立したDB監査を要求。
- 管理監査は部分通過時に後続へ進むが、全件合格とせず検索snapshotも公開しない。異常終了した監査の部分証明は破棄。CLIの全gate要求は既定で保持し、部分利用は--allow-pending-ocrを明示。要約の検証から書込み/埋め込みまで共通writer lockを保持する。実装契約はSPEC.md、開発手順はdeveloper/database-audit-repair.md。
- 最終の計測付き全回帰2,107passed/5skip/10deselected（86.70秒）、coverage budget合格。新規indexed_gate24文すべて到達。database_gateの未到達予算を24から12へ縮小。追加のUI/文書/ratchet30passed/2skip、Node DOMで単独選択・未OCR一覧・部分通過の未完了表示・同意等を検証。fatal Ruff/compileall/diff検査合格。
- 利用者の索引作成中という指定に従い、実DBの読取り監査/修復/取込・有料API・サービス再起動は行わない。indexerの変更検知対象21ファイルのHEAD一致を確認。実データでの動作と画面反映は索引終了後の監査/サービス再起動が必要。稼働中の工程は変更しない。Herdr w1:t15/w1:p17の全テストexit0、証跡はdata/quality/partial-processing-20261014/。

### 2026-10-14: 管理サービス再起動と差替えPDF確認

- 索引/監査/要約プロセスとindexing lockがないことを確認し、依頼どおり管理サービスを再起動。Graph HTTP200、Graph/local/public OAuthと定期確認Agent正常。未OCR残件・単独要約の実装を新serviceへ反映した。Herdr w1:t15/w1:p17の再起動exit0。
- Zotero Local APIの対象資料の子添付が新IDへ変更されたことを確認。差替えPDFは106頁/11,703,190byte、文字層149,621文字・104頁で非空。文字層の存在確認でありOCRの全文精度保証ではない。新添付はmanifest未登録・対象本文0件、旧添付記録は残存。新添付のocr-completeタグ未設定。
- 今回は確認と再起動だけ行い、タグ変更・DB取込・監査・有料OCR/LLMは実行していない。再OCR防止には取込前に親または新添付へocr-completeが必要。証跡はdata/quality/restart-pdf-check-20261014/。

### 2026-10-14: 外部OCR差替えの取込・全監査・バックアップ世代整理を完了

- 親資料のocr-completeタグをLocal APIで確認。変更前完全backupをwriter lock下で作成しSQLite quick_check/Chroma読取りを検証。有料機能offで差替え1添付をforce-reparseし、既存文字層から753チャンクを取込。全文索引とのID一致を確認。白紙の物理2/106頁は画像で確認し、既存coverage不足/quality-uncertainの記録は変更しない。再OCRなし。
- 対象限定更新が退役掃除を行わないため旧添付のmanifestのみ残存。Zotero deleted=true、旧本文/FTS0件、完全backupと元manifest/台帳の保存を確認後、writer lock下で退役記録・旧OCR待機台帳だけを整理。取込済み本文は削除せず、全監査を最初から再実行した。
- 734添付・709資料の全gate合格、原本欠落頁/孤立本文/構造参照不整合/検索不能0。本文673,626・要約8,683の検索コピーをnative検索/close/reopen検証後に公開（20261014T055307Z-92c79162）。更新状況再確認は残り索引0・OCR待ち0。Graph/local/public OAuth正常。今回の有料OCR/LLM呼出しなし。
- 追加backupの本文/要約native実検索・close/reopenも合格。監査・検索公開後、writer lock下で現gate世代を再検証し、旧完全backupにopen handleがないことを確認。旧pre-rice-mistral-20261010（論理10,579,505,563byte）を整理し、小さい旧manifest/証明だけ保存。完全backupはpre-ocr-complete-import-20261014の1世代（約10GiB）に戻した。空き約92GiB。原本・raw OCR・校訂証跡は保持。
- 証跡/運用スクリプトはdata/quality/ocr-complete-import-20261014/。Herdr w1:t15/w1:p17で取込/全再監査/整理、w1:t16/w1:p18でbackup検索/更新状況を検証し最終exit0。初回監査は退役整理前に中断、整理後の全監査/公開は完了。

### 2026-10-15: 資料デバッグ別ページと追記型編集履歴

- 管理画面に「資料デバッグ」を追加。問題記録を持つPDF一覧、物理紙面/チャンク並列表示、ページ移動、本文・目次下書き、差分確認、固定jobによる明示反映を実装。原本を変更せず、有料OCR/LLMは呼ばない。利用手順はdocs/document-review.md、安全性はdeveloper/document-review.md。
- 下書き保存ごとに日時・保存者・修正前後本文/目次を独立SQLiteへ追記。履歴の更新/削除APIは作らず、復元も新revisionを作る。版競合・原本差替え・索引更新を検出して拒否。保存中の追記・資料切替で編集が失われるUI競合も検証。
- 反映前に対象itemだけの復旧journal（未圧縮128MiB上限、1世代）を検証保存。共有writer lock内で本文変更分のみローカル再埋め込み、構造/FTS更新、要約stale化を行い、失敗時は追加metadataも含め補償復旧する。後続で全DB監査を実行し、検索公開の全gate条件は維持。強制再取込後の手動修正の自動再適用は行わず、履歴から再確認する契約とした。
- 計測付き全体2,135passed/6skip/5deselected（103.52秒）。新規7module535文すべて到達。native隔離Chromaで本文/ベクトル/追加metadata/FTSのrollbackを確認。Node DOMで履歴・差分・反映・非同期保存競合を別途検証。文書/function/lint ratchet12件、fatal Ruff/compileall/src.cli import/diff検査合格。coverage予算は改善を採択し、Linuxとの差が既知の4moduleは従来上限を維持。
- 本番読取りでPDF一覧472件、対象106頁/753チャンクと指定頁6チャンクの対応を確認。本番修正・有料処理なし。処理実行中でないことを確認後サービス再起動、Graph/local/public OAuth正常、新debug API/ページは未認証401。Browser backend unavailableのため実ブラウザ目視は未実施。Herdr w1:t17/w1:p19で全検証/再起動を実施し最終正常、証跡はdata/quality/document-review-20261015/。

### 2026-10-15: 資料デバッグの固定作業画面と注・参考文献の修正

- 画面全体のスクロールを廃止し、本文/目次/注・参考文献/差分/履歴をタブへ分離。資料選択は開閉パネル、PDF/保存操作は常時表示。PDFの初期表示は縦横fit、倍率/幅指定時のみviewer内スクロール。左右端hover矢印、タッチ時常時矢印、直接ページ入力、入力欄を除く左右キーを実装。
- 目次を見出し名/階層/開始物理ページ/任意のページ内位置で直接編集可能にした。目次ページ不要。未抽出の開始位置は下書きとして保持し、反映前に理由付きで拒否する。ページとanchorの食い違い、重複・階層飛越・範囲外は拒否。
- 注/参考文献の文字起こしと既存zone分類をチャンク単位またはページ範囲で編集し、分類の前後も編集履歴・復元に含めた。構造保護規則が明示分類を書き換える場合は書込み前に拒否。注/参考文献に関係する本文・実効zone変更はreferences stale/Citation pending化し、同台帳もitem限定journal復旧対象とした。外部再処理は起動しない。
- 最終の計測付き全体2,141passed/6skip/5deselected（95.40秒）。デバッグ8module601文すべて到達、coverage予算悪化なし・新module0を登録。Node DOMで3サイズfit、倍率変更時の領域確保、タブ/ページ移動、編集保持、直接目次/分類編集、保存競合を検証。追加で台帳のitem限定復旧を確認。文書/function/lint、fatal Ruff/compileall/src.cli import/diff検査合格。抽出・構造復元の既存規則は未変更。
- 本番への校訂・有料OCR/LLMなし。writer未実行を確認して管理サービス再起動、Graph/local/public OAuth正常、新API未認証401。Browserの利用可能backendがなく実画面目視は未実施。Herdr w1:t18/w1:p1Aで全検証/再起動、証跡data/quality/review-ui-20261015/。利用者向け手順/契約/実装注意を同時更新。

### 2026-10-15: 目次をアウトライン化し数値のホイール変更を廃止

- 目次の階層入力を廃止し、字下げとTab/Shift+Tab・左右ボタンへ変更。子見出しを含む移動、先頭/階層飛越/8段上限の拒否、カーソル位置保持、Escで開始位置欄へ抜ける操作を追加。ページ指定の詳細は行内の開閉欄へまとめた。
- デバッグ画面のページ/倍率/範囲指定をtext+numeric inputmodeへ変更し、ホイールが数値を変更せず通常のスクロールを維持するようにした。ページの整数/範囲、倍率の非数値の扱いも検証前に補正/拒否。保存形式・原本・DB・既存履歴は変更しない。
- 関連Python/文書/function/lint41passed/1skip（3.65秒）。Node DOMで階層と子見出し移動/制限/字下げ/数値spinbox不在/既存作業を検証。静的ファイルは既存no-store配信で再読込から反映、サービス再起動・有料処理なし。実ブラウザ目視は未実施。全体Pythonは変更していないため再実行せず、前回全体2,141passedの記録を維持。

### 2026-10-15: アウトラインの間へhoverで見出しを挿入

- 末尾追加のメニューボタンを廃止し、先頭/各見出し間/末尾へ挿入欄を配置。hover/focusで＋、タッチは常時表示する。クリックした位置に新規行を挿入し、見出し名へフォーカスする。近隣の開始ページと階層を初期値にし、開始位置の確認を案内する。
- 挿入欄と見出し行のindexを分離し、本文/位置/階層操作が別の行を変更しないようにした。保存時の自動ソートを廃止して挿入順を維持し、本文順の整合は既存backend検査で要求する。原本・本番DB・履歴形式・backendは変更しない。
- 関連41passed/1skip（3.00秒）、Node DOMで空一覧/先頭/途中/末尾/既存目次のコピー/入力フォーカス/正しい行の編集/挿入順の送信/階層と保存競合の回帰を検証。文書/function/lint/diff検査合格。静的no-store配信の再読込から反映、再起動・有料処理なし。実画面目視は未実施。Python実装未変更で全体再実行なし。

### 2026-10-15: デバッグ紙面をPDF直接表示と近隣ページ先読みに変更

- PDF.jsの文書handleを再利用し、canvasとTextLayerで文字選択できる1頁表示を実装。JPEG生成をページ送りから外し、前後3ページの紙面/チャンクだけを先読み・保持する。canvasは各400万pixel以下、古い描画の上書きを拒否し、原本PDFを別タブで開くリンクも追加。
- 原本PDFは認証済みGET/HEAD/single Rangeで同一FDから配信。現在のZoteroパス・原本stat・canonical SQLite/WAL・manifest世代を軽量照合し、配信中変更も拒否する。索引時mtime/size/content_signature不一致や対象inflightは再索引待ちとして停止し、保存/反映時のfresh検証も維持する。旧画像APIは互換用に保持。
- 公式pdfjs-dist 6.4.299の必要資産204件/約7.2MBをlicense・SHA512配布検証・各SHA256付きで同梱。固定版更新scriptを追加し、外部ビューア/CDNへ原本を送らない。関連CSP/worker/font/WASM配信を更新。原本文字層・本番DB・取込規則は変更せず、有料OCR/LLMなし。
- 計測付き全体2,150passed/7skip/5deselected（88.81秒）、デバッグ9module739文すべて到達、coverage悪化なし。追加の関連/文書/function/lint39passed/2skip、fatal Ruff/compileall/src.cli import/diff合格。Node DOMで文字layer/handle再利用/3ページ上限/倍率/旧描画拒否/チャンク先読み/更新時停止/既存編集を検証。Node環境で同梱SDK本体による合成2頁の文字取得・描画を確認し紙面PNGを確認した（独立Node CLIは署名制約で不可、提供Node環境では成功）。Browser backendがなく実ブラウザ文字選択/位置の目視は未実施。
- 実資料106頁・指定頁6チャンクで原本/索引一致を確認。初回inspect245.8ms、軽量世代検証3回平均29.3ms（ブラウザ描画時間ではない）。writer未実行を確認しサービス反映、Graph/local/public OAuth正常、PDF/SDK API未認証401。Herdr全検証/反映w1:t19/w1:p1B、PDF検証w1:t1A/w1:p1C。証跡data/quality/pdf-review-20261015/。手順/契約/引継ぎを同時更新。


### 2026-10-20: 目次の開始位置に本文プレビューを表示

- 位置番号だけだった候補へ、空白/改行を整えた本文先頭160文字を表示。選択中の書き出しも欄の下へ表示し、選択変更/ページ先頭への戻しに追従する。空本文・未抽出位置は理由を表示。文字列はtextContentで表示しHTMLとして解釈しない。原本や索引、下書き/履歴形式を変更せず、有料処理なし。
- 紙面座標との確実な対応が索引にないため、紙面クリック/ハイライトは今回追加せず、書き出しによる識別へ対応。利用手順docs/document-review.mdと契約SPEC.mdを更新。
- 全体2,151passed/7skip/5deselected（101.47秒）、coverage予算・fatal Ruff・compileall・src.cli import合格。関連22passed/1skip、文書/function/lint12passed。Node DOMで候補の書き出し/選択変更/先頭への戻し/文字列の安全表示と既存編集・保存を検証、PDF表示DOMも合格。実ブラウザの目視は未実施。
- writer未実行を確認して管理サービスを再起動。起動待ち後にGraph/local/public OAuthすべて正常、debug APIの未認証401確認。Herdr w1:t1B/w1:p1Dで全体検証exit0、再起動直後のstatusは未起動だったが後続statusはexit0。既存の無関係な未追跡ファイルは保持。全テストログ/tmp/zotero-anchor-tests-20261020.log。


### 2026-10-20: Contentsページと本文の節開始操作を区別

- 資料デバッグのタブを「目次・見出し構造」、本文側ボタンを「ここを節の開始位置にする」へ変更。見出し構造の取込・差分・通知も表記を合わせ、Contentsページがない論文でも利用できることを画面/利用手順へ明記。開始点は引き続きチャンク先頭で、途中の見出しより前の文章も含む制約を案内する。文字位置でのチャンク分割は今回実装していない。
- Node DOMの既存編集/保存/開始位置プレビュー検証と関連API/文書9テスト、diff検査合格。静的表示/文言のみの変更でPython実装・DB・原本・履歴を変更せず、全体テスト/サービス再起動/有料処理は実施していない。画面再読込で適用。


### 2026-10-20: チャンク内の節開始位置で分割・履歴から復元

- 本文textareaのカーソル/選択先頭で節を開始し、選択文字を見出し名へ取り込む。同一チャンク内の複数境界、既存行の「本文で位置を指定」、本文/差分の分割プレビューを実装。Unicode文字単位で保存し、指定時本文との不一致/空部分/逆順/重複を拒否する。分割を削除してから保存すれば未適用の分割案を取り消せる。
- 元IDを前半へ保持し後半に自然順の新IDを付与。本文の連結一致とID順序を検査する。DB反映時だけローカル再埋め込み・FTS・構造を更新。journalへ作成/削除IDと旧vectorを保存し、失敗時は行の追加/削除も含めて補償復旧する。完全backupの追加・原本変更・有料処理なし。
- 履歴の分割前/後と結合復元の取消しを新revisionへ変換する。欠損/後続再分割/古い本文履歴による分割状態の不一致を拒否し、文章の重複/欠落を防ぐ。MCPの前後参照も手動suffix付きIDと実在する段落partへ対応し、指定チャンク自身を含めて本文順に返す。契約SPEC.md、利用手順docs/document-review.md、安全性developer/document-review.mdを更新。
- 対象論文の見出し直前を読み取りだけで試算し、前文と見出し以降の2部分へ文字列を完全保持して分割できることを確認。本番への校訂は実行せず、原本/DB/履歴はテストとして変更していない。実ブラウザは利用可能backendなしで目視未確認。
- 最終全体2,175passed/7skip/5deselected（98.95秒）、実取込比較slow5passed（418.17秒）。debug10module884文は未到達0、新規segmentsの上限0を追加。document_structureの未到達予算28→26、rag_mcp_server589→554を採択し、既知のOS依存上限は維持。coverage予算・fatal Ruff・compileall・src.cli import・文書/function/lint12テスト・Nodeの編集/分割/位置再指定/保存とPDF表示DOM検証合格。
- 索引/監査/要約writer不在（定期update_checkは読取りのみ）を確認し管理/remote MCPサービスへ反映。起動待ち後Graph/local/public OAuthとMCP local/public OAuth正常、debug API未認証401。Herdr w1:t1C/w1:p1Eの最終全検証/再起動とw1:p1Fのslow比較はexit0。ログは/tmp/zotero-split-{full,slow,budget,service}-20261020.log。既存の無関係な未追跡ファイルを保持。


### 2026-10-20: 校訂後チャンク再編の設計を検討

- 利用者の依頼により追加実装前に既存チャンク生成/短片結合/構造/検索を調査。対象下書きは未反映のまま保持。既存overlapにより新節の次partへ前節の文脈が残り、単純連結では二重化することを実資料の読取りで確認した。図の説明へ参考文献分類が継承される点も確認。前回の構造合格は検索品質の合格ではない。
- developer/section-aware-review-plan.mdへ提案を記録。source spanに基づく生成overlapの照合、節/分類/ページ境界内の局所再編、見出し情報の継承と引用位置の分離、分類終端、対象限定の検索比較を提案する。既存短片結合の原文除外規則は校訂へそのまま流用しない。反復表現の自動削除は行わない。
- 設計文書のみ変更し、実装・サービス再起動・DB反映・有料処理は行っていない。現在の下書きを「反映推奨」とは扱わず、再編案のプレビューと検索品質比較が次の作業。


### 2026-10-20: 手動の見出し構造を使った局所再チャンク化

- 見出し境界を先に適用し、既存の言語別分割・短片結合で再生成する機能を実装。ページ/元段落/既存構造/分類を越えて結合しない。元段落は保存partの生成を完全再現できる場合だけ復元し、生成overlap以外の反復や短い本文は削除しない。重なりの校訂不一致・不明な生成規則・位置不整合は理由を示して保留し、下書きを残す。
- 読取り専用プレビュー、保存時/反映時のplan hash照合、履歴snapshotからのレイアウト復元、失敗時の行/vector/FTS補償復旧を追加。復元時は不要な再編metadataも除去する。分類指定は旧IDが再編で消える場合も元段落へ追跡して検証する。既存2MiB履歴/128MiB journal上限を維持し、完全backupは追加しない。
- 実資料の保存済み下書きで原本87・単純分割96・構造再編90チャンクを比較し、生成overlap6,522文字を照合。見出しだけの短片と節境界を越えるoverlapを解消。ローカル埋め込みによる4問の限定比較では両方式とも対応する節本文が上位5件に入ることを確認したが、検索順位全般の改善を保証するものではない。参考文献後の図キャプション等の分類範囲は自動補正せず、プレビューで別途確認を案内する。
- 最終全体2,193passed/7skip/5deselected（96.01秒）、実取込比較slow5passed（408.37秒）、関連39passed。coverage予算・fatal Ruff・compileall・src.cli import・diff検査合格。Nodeの編集/プレビュー/履歴/保存DOMとPDF表示DOMも合格。実ブラウザbackendがなく画面目視は未実施。
- 実DBへの校訂反映・ユーザー下書きの再保存・原本変更・有料OCR/LLMは行っていない。旧下書きは再読込後に再編プレビューを確認して再保存する。契約SPEC.md、利用手順docs/document-review.md、実装developer/document-review.mdを更新。検証用Herdrはw1:t1D、全体w1:p1G/slow w1:p1H。証跡/tmp/review-structured-{full,slow,budget,service}.log、非追跡の検索比較data/quality/structured-review-20261020/。
- 管理画面サービスのみ再起動し、起動待ち後Graph/local/public OAuth正常、debug API未認証401を確認。全体・slow検証と再起動完了、既存の無関係な未追跡ファイルを保持。


### 2026-11-13: DB監査NG時の通過資料だけの検索公開

- 全体監査の合否は従来どおり厳格に維持し、資料単位監査に合格したitemだけを別世代の検索コピーへ公開する経路を追加。不合格資料・OCR待ち資料はChroma、全文検索、relations、添付manifestから除外し、元DBは変更しない。全体整合性の不明な不一致は部分公開も拒否し、従来の検索世代を維持する。
- DB監査CLIと管理画面ジョブから部分公開を実行可能にし、監査状態は `completed_partial` と明示。管理画面の検索状態に対象・除外・OCR待ち件数を表示。全監査合格時の公開動作は維持。
- 対象テスト51件合格。coverage付き全体は2,194 passed / 7 skipped / 5 deselected、実蔵書の構造復元ベースライン1件のみ、NANJA886が再取込後168から163チャンクに変わったため不一致。coverage予算は既存 `src/update_citations.py` が記録263に対し271未到達で差分確認が必要。fatal Ruff、compileall、`src.cli` import、diff検査は合格。新規partial snapshotとsnapshot proofの文はテストで到達。
- 実DBの監査・公開、有料処理、サービス再起動は未実施。確認時に `data/indexing.lock` が現行PIDで保持されていたため、索引処理を妨げないよう再起動もしなかった。検証はHerdr `w1:t1F` / `w1:p1K`。


### 2026-11-13: 未所蔵候補をZotero未確認と明示

- `suggest_unowned_works` はCitation NetworkのローカルDBから作る候補であり、Zoteroへの直接照合ではないことをツール説明・応答データに明記。`absence_confirmed=false`、候補ごとの `ownership_verified=false` を返す。索引manifestに同じ正規化題名があれば `possible_owned_title_match` として直接検索を促す。タイトル一致だけで候補から除外する基準は維持。
- `search_zotero_items` の直接ヒットは所蔵確認に使えるが、空結果だけでは不在の証拠にならないことを案内し、完全題名または `qmode="everything"` での再確認を促す。docs/claude-guide.mdも同内容へ更新。
- 関連17テスト、fatal Ruff、compileall、`src.cli` import、diff検査合格。remote MCPサービス再起動後、LaunchAgentおよびlocal/public OAuth正常。具体的な誤判定資料のタイトル提供がないため、蔵書データ上の個別ケースは未照合。有料処理・Zotero書込みなし。

### 2026-11-13: タイ語の言語認識と文境界チャンク化

- Unicodeタイ文字とZotero言語ヒント（`th`/`tha`/`Thai`/`ไทย`）を認識し、`lang=th`を付与できるようにした。PyThaiNLPのCRF文分割を使い、長い文は単語境界で分割、overlapも単語境界に揃える。言語backfill集計と検索結果の言語バランスにタイ語を追加。
- 依存にPyThaiNLPとpython-crfsuiteを追加。SPEC/開発者アーキテクチャを更新。既存チャンクの再生成・DB更新は行わず、今後の抽出/再索引から適用する。
- 関連26テスト合格。対象3モジュールのcoverage実行では新規タイ語処理行を含め既存未到達数を増やしていない。全体は2,203合格/8失敗/7 skip/5 deselected。失敗はV3世代前提不成立4件、lock判定3件、既存構造ベースライン不一致1件。slow検証は開始したが、資料再解析子プロセスを検知したため中断（子プロセスの出力先はテスト専用一時データ領域）。fatal Ruff、compileall、`src.cli` import、diff検査は合格。
- ユーザーの実DB監査・再索引・サービス再起動は行っていない。有料OCR/LLMも未実行。slowテストは一時データ領域へ出力する一方、共有 `data/indexing.lock` を作り管理画面を索引中にするため中断。中断後に子プロセスとlockが消えたことを確認。Herdr `w1:t1G` / `w1:p1M`。

## 2026-11-14: 直近数日のレビューと修正

- 11月13日の3コミット（タイ語・未所蔵候補・部分監査公開）をレビュー。タイ語単語分割時の空白欠落と、部分公開で不合格資料の要約collectionが残る問題を修正した。単語間/文間/overlap境界の空白を保持し、本文以外のChroma collectionにも同一allowlistを適用する。
- 英語混在タイ語の原文substring保持と、実Chromaの要約除外を回帰検証。関連87件合格。実DB変更・再公開・有料処理・service再起動なし。slow検証は前回確認した共有lockへの影響のため再実行していない。全体テストの既知8失敗も今回の修正範囲には含めていない。

## 2026-11-14: 残存回帰失敗と実取込テストの隔離を修正

- 全体テスト8失敗のうち7件は単体テストが稼働manifestの検証状態まで参照していたため。collectionキャッシュ/排他テストを一時manifestへ分離し、writer-lockの単体検証は複合世代gateではなくwriter-lock関数を検査する。実装の世代拒否条件は維持。
- 残る構造baselineは対象1資料の再取込168→163chunkによる入力差分。旧/現行とも構造復元結果Noneを確認し、旧baselineを/tmp/structure-recovery-before-20261114.jsonへ退避して当該countだけ更新（非追跡のローカル記録）。
- indexing_lock.default_pathへZOTERO_INDEXING_LOCK_PATHを追加し、取込baseline子の全データstoreとlockを一時planeへ向ける。継承されたlive lock指定も上書き。異なるplane同士の同時lock取得を検証。通常の既定pathは維持。同じDBのreader/writerは同じ設定を共有する。
- 全体coverage実行2,215passed/7skip/5deselected（99.66秒）。追加テストを含む関連53passed、slow5passed（434.78秒）。引用更新のSQLite item/segment件数照合・日本語titleの外部照会回避を追加してcoverage超過8文を解消。budget check合格、rag_mcp_server上限554→541へ縮小し、既知OS依存4moduleの上限は維持。文書/function/lint ratchet・fatal Ruff・compileall・src.cli import・diff検査合格。
- Herdr w1:t1H / w1:p1N。ログ/tmp/regression-{full,slow,budget}-20261114.log。実DB再取込・監査/公開・service再起動・有料OCR/LLMは実行せず。slow完了後に実DBのindexing.lock不在と検証子プロセス終了を確認。

## 2026-11-14: サービス再起動で変更を反映

- writerプロセスと実DBのindexing.lock不在を確認し、remote MCP・Citation Graph・OAuth proxy・定期確認Agentを再起動。起動待ち後Graph HTTP200、MCP local/public OAuth、Graph local/public OAuth、各LaunchAgent正常を確認。Herdr w1:t1H / w1:p1N。
- コード反映の再起動であり実DBの再索引・監査/公開は実行していない。既存の無関係な未追跡ファイルを保持。利用者依頼により未送信コミットをSSH remoteへpushし、CI結果を確認する。

## 2026-11-14: push後CIの環境依存coverageを修正

- 88d6b12のCIは2,214テスト合格後、docling_extract/feature_gates/source_structure_refreshの未到達予算で失敗。Docling adapterの3テストはconverterをmock済みなのに任意依存の有無でskipしていたため、ConversionStatusをテスト内stubへ置換してCIでも実行する。
- LLM provider別resource不足/有効化、GROBID health probeのcache/reset、不正page metadataの安全な0扱いを明示検証。関連107テスト・fatal Ruff・diff検査合格。予算は緩和していない。runtimeコード変更はなく追加service再起動は不要。CI再試行でadapterの依存検出も先行することを確認し、その検出もテストfixture内でstub化。doclingをimport不能にした環境で22テスト合格を確認。CIで残ったGranite検出分岐は一時Pythonファイルの存在/欠落と相対pathで検証し、feature_gates単独33テストで未到達3文（上限5）を確認。

## 2026-11-16: 直近3週間の運用ログ点検

- 期間内管理ジョブ1,013件（更新確認1,004完了、工程実行8失敗/1実行中）。6失敗は本文欠落による監査停止、2失敗は実行中コード変更の保護停止。現在の利用者ジョブは構造更新中なので介入しない。
- 検索公開が10月24日の736添付に留まり、更新側763添付との差と未反映リスクを確認。直近保存監査は2資料で未合格、保存状態の要約28/引用29pending。実行中ジョブ完了後の再確認が必要。
- 現サービスhealth正常、data約47GiB/空き約94GiB。Graph proxyの上流例外未捕捉、ログ日時不足、履歴保持に改善余地。詳細・根拠・限界はdeveloper/log-review-20261116.md。実DB操作・再起動・削除・有料API追加実行なし。

## 2026-11-16: 原本不合格から部分検索公開への接続を修正

- 原本照合のexit2で後続gateへ到達しない問題を修正。資料単位のlost-pageだけを集計整合性付きで認め、全体不合格を残して後続へ渡す。global失敗/未知原因は停止。添付所有者をmetadata/抽出台帳で一意に照合し、その資料全体を部分検索集合から除外する。既存coverage基準と全体合格基準は維持。
- 不合格原本報告のSHA256と除外添付を証明へ固定し、部分利用だけに許可。通常全体gateの利用・報告改変・除外改変・所属不明は拒否。仕様とdeveloper/database-audit-repair.mdを更新。
- 全体2,223passed/7skip/10deselected（90.74秒）。関連100passed、追加chunk-store5passed、品質制約/部分snapshot55passed（関数分解後ratchet採択）。partial_source_audit35文とindexed_gate27文は未到達0。coverage上限はchunk_store28→21/database_gate12→10、新module0を追加。audit_v3_cutover.main183→166行へ縮小。静的検査合格。Herdr w1:t1J / w1:p1P。
- 旧コードの利用者ジョブは監査exit2で終了。実DB監査・部分公開はこれから修正版で実行する。追加OCR/LLMは行わない。

## 2026-11-16: 修正版監査と部分検索公開を完了

- 修正版run_db_audit.py --allow-partial-indexがexit0。Zotero required/manifest763/763一致、原本照合は2資料734頁欠落で不合格を維持。孤立本文・dangling・検索不能・原本読取不能0。後続gateでsource不合格を保持し、736資料を許可・2資料を除外して部分公開した。自動修復は不要で、原本/更新DB本文の書換え・OCR/LLM追加実行なし。
- 新世代20261116T022221Z-e27cbc0bを公開。761添付、本文706,662chunk・要約8,835件のコピーでnative検索・再open検証完了。全gate=false、indexed_gate=true、status=completed_partial。source報告と除外集合のSHA256証明を保存。source失敗の管理UI文言も追加し関連22テスト合格。
- MCP/Graphを公開処理から再起動し、local/public OAuth・Graph HTTP正常。system_statusで736公開/2除外/partial、lockなしを確認（実ブラウザ目視は未実施）。旧検索世代を直前1世代だけ保持し、未使用のさらに古い1世代を既存公開処理が整理。空き約89GiB。
- Herdr w1:t1J / w1:p1P、一次ログ/tmp/partial-source-live-20261116.log、data/qualityの各監査報告とdata/search_snapshot.json。10月24日からの検索公開停滞は解消。残る2資料のOCR完了・採用は別工程であり、今回全DB合格とはしない。
