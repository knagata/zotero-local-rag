# Current development handoff

Updated: 2026-12-07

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


## 2026-11-21 解決済みBatchの常時表示を撤去

- 処理状況/メンテナンス共通JSから解決済み案内を削除し、対応不要の回収済みBatchカードも非表示。未解決・実行中・採用待ちは維持。履歴/API/データは変更しない。
- 静的assetのno-store配信により画面再読込で反映。サービス再起動やデータ処理は不要。Node DOMと文書参照検証は合格。詳細はTASKS.mdの同日記録を参照。Herdr w1:t1N / w1:p1V。

## 2026-11-21 解決済みBatchの表示追従

- 未解決issuesと解決済みresolved_issuesを分離。公開監査済みocr-complete添付の原本同一性・現statが一致した場合だけ過去の警告を履歴へ移し、再送不要と表示。Batch原記録/課金guard/DB本文は変更しない。
- 全監査合格時に未合格detailが併記される条件も修正。全体テストとDOM検証、管理画面restart後healthは合格。実行中の利用者階層要約は同一PIDで継続。検証詳細はTASKS.mdの同日「解決済みBatch失敗の警告表示を修正」を参照。
- API上は未解決0・解決済み履歴1。後続修正で解決済みの案内は通常画面に表示しない。前項までの全DB監査・検索公開の結果は維持。Herdr w1:t1N / w1:p1V。

## 2026-11-21 PDF差替え後の全DB監査・検索公開を完了

- 読取不能だった資料は新しい書誌/添付として再登録されていた。208頁の正常PDFと本文/表紙を確認し、新添付だけ855chunkをローカル取込、構造/本文metadataを同期した。新たな除外タグや原本の書換え、有料OCR/LLM実行はない。
- 対象限定更新では削除済み旧添付のmanifest記録が残るため、通常の全体差分更新でstale1件を整理。他資料はPDF502/HTML44/EPUB219・note48をskip、再抽出/再埋め込みなし。Zotero required/manifest765/765一致、未索引0。
- 修復後の全DB監査がexit0。全740資料のgate合格、failed/global failures0。全原本照合は本文欠落・孤立本文・dangling・検索不能・原本読取不能すべて0。既存監査基準は維持。
- 全体公開世代20261120T185831Z-c51c96cdを公開。765添付、本文724,225・要約9,320行、audit_passed=true/partial=false。前回修復資料14,902行と今回855行が検索コピーに存在することも確認。対象以外732,690行のID/本文SHA256一致（全vectorのbitwise比較は未実施）。
- 管理画面向け状態はgate passed、監査completed、索引残り0/新規0/OCR待ち0/要確認0、writer lockなし。公開処理がサービスを再起動しMCP/Graph local/public health正常。実ブラウザ目視は未実施。
- 監査済み現世代をbackup・SQLite/native検索/reopen検証し、復旧用1世代だけ保持。今回と前回の取込前backupを検証後に整理、空き約86GiB。検索世代は既存管理処理がcurrent/previousだけ保持。一次証拠はdata/quality/mekong-replacement-20261121/。
- runtimeコード変更なし。前回0016409のFTS修正を使用。今回の検証は実DBの全監査、公開コピー/backupのnative検証、既存ID/本文照合、管理状態/health、文書参照検査。Herdr w1:t1M / w1:p1S・w1:p1T。

現在地：全DB監査・検索公開は完了。除外/有料再送の確認は不要。新しい有料処理は開始していない。

## 2026-11-20 外部OCR済みPDFの取込復旧とFTS更新の高速化

- 外部OCR置換済み1資料で、白紙画像17/480頁がscan残率上限に掛かり、本文0件のまま再OCR待ちになっていた。短文/白紙ページと本文サンプルを紙面照合し、PDF SHA256を固定、Zotero Local APIの既存認可とversion条件でocr-completeを付与。原本は変更せず対象1添付だけforce-reparseし、14,902chunkを登録した。有料OCR/LLMの新規実行なし。
- 実行中だった利用者の要約/Citation更新の正常終了を待って、全世代backupを作成・SQLite/native検索・reopenを検証。取込中の遅さをsampleで診断し、FTS5のUNINDEXED IDに対する1IDごとの全件走査を特定。今回のwriterだけを通常割込みで終了し、無改変backupから排他下でcold restore・再検証してから修正版で再開した。完了済み利用者ジョブの結果は保持。
- FTS upsertの削除を最大900 IDずつのIN句へ変更。置換/重複除去/無関係行保持/単一transactionを維持し、挿入失敗時のrollbackを検証。2,048既存行・32 IDのfixtureでVM実行量約1,113,000→44,000。旧実装で回帰テストが失敗することも確認。修正版の実取込は443.7秒で完了した（fixture以外の厳密な同条件速度比較ではない）。
- 初回原本再照合で対象の見出し参照10,685件の同期漏れを検出。既存のbounded derived repairで事前検査・backup後、当該1資料の構造/本文metadataだけを同期。再抽出・再埋め込みなし。修復後の全索引原本照合は本文欠落/孤立本文/dangling/検索不能/原本読取不能すべて0で合格。native検索・reopenも合格。
- 本文723,370・要約9,320行。対象以外717,788行のID/本文SHA256は修復前後で一致。全vectorのbitwise比較は未実施。更新確認は残り索引1・新規1・OCR待ち0・要確認0。
- 全DB監査は、途中で同期された別の未索引1添付でZotero照合が停止。実ファイルはPDFヘッダ/obj無しでMuPDF読取不能、記録MD5と現物は一致。原本やタグは変更せず、当該添付だけの一時除外か正しい原本への差替えか利用者確認待ち。検索用公開世代は更新していない。全DB合格・検索反映済みとは扱わない。
- 全体2,259passed/7skip/10deselected（83.19秒）、slow5passed（393.78秒）、関連38passed。coverage予算・compileall・fatal Ruff・src.cli import・diff検査合格。監査基準/予算は緩和していない。
- 検証済み取込前backup1世代を保持し、旧世代・途中コピー・今回のderived repair用一時backupを検証後に整理。空き約87GiB。一次証拠はdata/quality/handbook-repair-20261120/。Herdr w1:t1M / w1:p1S・w1:p1T。MCP/Graph再起動後のlocal/public health正常。実ブラウザの目視確認は未実施。

11月20日時点では別資料の扱いを保留していたが、11月21日に正常PDFの再登録を確認して全監査・公開を完了した。旧OCR再送や一時除外の確認は不要。

## 2026-11-19 OCR結果回収と部分監査の復旧

- 未完了の主因は既存Mistral Batchの結果未回収。通常更新・両シェル入口で既送信結果だけを回収し、品質合格分をローカル設定で採用する。照会障害時は通常更新を継続し、書込み障害は停止。別データplaneの誤採用とjob入替えを拒否する。
- 品質不合格・非一時エラーの添付を次の新規Batchへ再混入させない永続review guardを追加。同一親の添付も個別に除外し、明示した再審査だけ解除する。管理画面でAPI失敗・品質不合格・採用待ちと全体/部分監査を区別する。監査基準・coverage予算は緩和していない。
- 既存結果2資料中1資料を採用して本文1,654chunk追加。残る1資料は提供側HTTP504で出力なし、新しい有料再送は未承認のため保留。全原本監査はその1資料463頁欠落で不合格を維持し、737資料/762添付を部分公開。更新残り1件、要確認0件。新規有料OCR・LLM実行なし。
- 全体2,253passed/7skip/10deselected、slow5passed、coverage予算・静的検査合格。DOMハーネスをNode環境で別途実行して合格。既存715,498行のID/本文署名一致、新規対象だけ増加を確認（全vectorのbitwise比較は未実施）。native検索・close/reopen検証済み。
- push後CIはテスト合格後に既存update_citationsの未到達予算で失敗（CIはcorpusも除外）。資格情報なしの書込み禁止、DOI書戻しのversion条件とHTTP412時の無条件再試行禁止をmockで追加検証し、関連17件合格。予算は維持。runtime変更なし。
- 約11GiBの検証済み新backupを1世代保持し、旧backupを排他下で整理。MCP/管理画面は再起動後local/public正常。一次証拠はdata/quality/ocr-resume-20261119/。Herdr w1:t1K / w1:p1Q・w1:p1R。実ブラウザ目視は未実施。

11月19日時点では有料再送を保留していた。11月20日に外部OCRを採用したため、この再送確認は不要になった。








## 2026-11-16: 修正版監査と部分検索公開を完了

- 修正版run_db_audit.py --allow-partial-indexがexit0。Zotero required/manifest763/763一致、原本照合は2資料734頁欠落で不合格を維持。孤立本文・dangling・検索不能・原本読取不能0。後続gateでsource不合格を保持し、736資料を許可・2資料を除外して部分公開した。自動修復は不要で、原本/更新DB本文の書換え・OCR/LLM追加実行なし。
- 新世代20261116T022221Z-e27cbc0bを公開。761添付、本文706,662chunk・要約8,835件のコピーでnative検索・再open検証完了。全gate=false、indexed_gate=true、status=completed_partial。source報告と除外集合のSHA256証明を保存。source失敗の管理UI文言も追加し関連22テスト合格。
- MCP/Graphを公開処理から再起動し、local/public OAuth・Graph HTTP正常。system_statusで736公開/2除外/partial、lockなしを確認（実ブラウザ目視は未実施）。旧検索世代を直前1世代だけ保持し、未使用のさらに古い1世代を既存公開処理が整理。空き約89GiB。
- Herdr w1:t1J / w1:p1P、一次ログ/tmp/partial-source-live-20261116.log、data/qualityの各監査報告とdata/search_snapshot.json。10月24日からの検索公開停滞は解消。残る2資料のOCR完了・採用は別工程であり、今回全DB合格とはしない。

## 2026-11-16: 原本不合格から部分検索公開への接続を修正

- 原本照合のexit2で後続gateへ到達しない問題を修正。資料単位のlost-pageだけを集計整合性付きで認め、全体不合格を残して後続へ渡す。global失敗/未知原因は停止。添付所有者をmetadata/抽出台帳で一意に照合し、その資料全体を部分検索集合から除外する。既存coverage基準と全体合格基準は維持。
- 不合格原本報告のSHA256と除外添付を証明へ固定し、部分利用だけに許可。通常全体gateの利用・報告改変・除外改変・所属不明は拒否。仕様とdeveloper/database-audit-repair.mdを更新。
- 全体2,223passed/7skip/10deselected（90.74秒）。関連100passed、追加chunk-store5passed、品質制約/部分snapshot55passed（関数分解後ratchet採択）。partial_source_audit35文とindexed_gate27文は未到達0。coverage上限はchunk_store28→21/database_gate12→10、新module0を追加。audit_v3_cutover.main183→166行へ縮小。静的検査合格。Herdr w1:t1J / w1:p1P。
- 旧コードの利用者ジョブは監査exit2で終了。実DB監査・部分公開はこれから修正版で実行する。追加OCR/LLMは行わない。

## 2026-11-16: 直近3週間の運用ログ点検

- 期間内管理ジョブ1,013件（更新確認1,004完了、工程実行8失敗/1実行中）。6失敗は本文欠落による監査停止、2失敗は実行中コード変更の保護停止。現在の利用者ジョブは構造更新中なので介入しない。
- 検索公開が10月24日の736添付に留まり、更新側763添付との差と未反映リスクを確認。直近保存監査は2資料で未合格、保存状態の要約28/引用29pending。実行中ジョブ完了後の再確認が必要。
- 現サービスhealth正常、data約47GiB/空き約94GiB。Graph proxyの上流例外未捕捉、ログ日時不足、履歴保持に改善余地。詳細・根拠・限界はdeveloper/log-review-20261116.md。実DB操作・再起動・削除・有料API追加実行なし。

## 2026-11-14: push後CIの環境依存coverageを修正

- 88d6b12のCIは2,214テスト合格後、docling_extract/feature_gates/source_structure_refreshの未到達予算で失敗。Docling adapterの3テストはconverterをmock済みなのに任意依存の有無でskipしていたため、ConversionStatusをテスト内stubへ置換してCIでも実行する。
- LLM provider別resource不足/有効化、GROBID health probeのcache/reset、不正page metadataの安全な0扱いを明示検証。関連107テスト・fatal Ruff・diff検査合格。予算は緩和していない。runtimeコード変更はなく追加service再起動は不要。CI再試行でadapterの依存検出も先行することを確認し、その検出もテストfixture内でstub化。doclingをimport不能にした環境で22テスト合格を確認。CIで残ったGranite検出分岐は一時Pythonファイルの存在/欠落と相対pathで検証し、feature_gates単独33テストで未到達3文（上限5）を確認。

## 2026-11-14: サービス再起動で変更を反映

- writerプロセスと実DBのindexing.lock不在を確認し、remote MCP・Citation Graph・OAuth proxy・定期確認Agentを再起動。起動待ち後Graph HTTP200、MCP local/public OAuth、Graph local/public OAuth、各LaunchAgent正常を確認。Herdr w1:t1H / w1:p1N。
- コード反映の再起動であり実DBの再索引・監査/公開は実行していない。既存の無関係な未追跡ファイルを保持。利用者依頼により未送信コミットをSSH remoteへpushし、CI結果を確認する。

## 2026-11-14: 残存回帰失敗と実取込テストの隔離を修正

- 全体テスト8失敗のうち7件は単体テストが稼働manifestの検証状態まで参照していたため。collectionキャッシュ/排他テストを一時manifestへ分離し、writer-lockの単体検証は複合世代gateではなくwriter-lock関数を検査する。実装の世代拒否条件は維持。
- 残る構造baselineは対象1資料の再取込168→163chunkによる入力差分。旧/現行とも構造復元結果Noneを確認し、旧baselineを/tmp/structure-recovery-before-20261114.jsonへ退避して当該countだけ更新（非追跡のローカル記録）。
- indexing_lock.default_pathへZOTERO_INDEXING_LOCK_PATHを追加し、取込baseline子の全データstoreとlockを一時planeへ向ける。継承されたlive lock指定も上書き。異なるplane同士の同時lock取得を検証。通常の既定pathは維持。同じDBのreader/writerは同じ設定を共有する。
- 全体coverage実行2,215passed/7skip/5deselected（99.66秒）。追加テストを含む関連53passed、slow5passed（434.78秒）。引用更新のSQLite item/segment件数照合・日本語titleの外部照会回避を追加してcoverage超過8文を解消。budget check合格、rag_mcp_server上限554→541へ縮小し、既知OS依存4moduleの上限は維持。文書/function/lint ratchet・fatal Ruff・compileall・src.cli import・diff検査合格。
- Herdr w1:t1H / w1:p1N。ログ/tmp/regression-{full,slow,budget}-20261114.log。実DB再取込・監査/公開・service再起動・有料OCR/LLMは実行せず。slow完了後に実DBのindexing.lock不在と検証子プロセス終了を確認。

## 2026-11-14: 直近数日のレビューと修正

- 11月13日の3コミット（タイ語・未所蔵候補・部分監査公開）をレビュー。タイ語単語分割時の空白欠落と、部分公開で不合格資料の要約collectionが残る問題を修正した。単語間/文間/overlap境界の空白を保持し、本文以外のChroma collectionにも同一allowlistを適用する。
- 英語混在タイ語の原文substring保持と、実Chromaの要約除外を回帰検証。関連87件合格。実DB変更・再公開・有料処理・service再起動なし。slow検証は前回確認した共有lockへの影響のため再実行していない。全体テストの既知8失敗も今回の修正範囲には含めていない。

## 2026-11-13: タイ語認識・文境界分割

- Unicodeタイ文字とZotero言語メタデータを `th` と認識。PyThaiNLP CRFで文境界を切り、長文は単語境界で分割し、overlapも単語単位にする。言語backfillと検索言語バランスも対応。
- 仕様・開発者アーキテクチャ・TASKSを更新済み。関連26テスト、fatal Ruff、compileall、`src.cli` import、diff検査合格。対象coverageは新規処理の未到達行増加なし。
- 全体テスト2,203合格/8失敗/7 skip/5 deselected。失敗はV3世代前提4件、lock判定3件、既存構造ベースライン不一致1件。slow検証は資料再解析自体はテスト専用一時領域だが、共有 `data/indexing.lock` が作られ管理画面を索引中にするため中断。子プロセスとlock消滅を確認。実DB監査・再索引・サービス再起動は未実施。有料OCR/LLMなし。Herdr `w1:t1G` / `w1:p1M`。

## 2026-11-13: 未所蔵候補の確度表示

- `suggest_unowned_works` の結果はCitation Network DB上の候補であり、Zotero不在の確認済み事実ではない。応答に `absence_confirmed=false`、候補に `ownership_verified=false` を返す。同じ正規化題名が索引manifestにある候補は `possible_owned_title_match` とするが、同名異版もあるため候補自体は隠さない。
- MCP descriptionとdocsに「未所蔵と伝える前にsearch_zotero_itemsで直接確認。検索0件も不在の確証ではない」と明示。関連17件と静的検査合格。remote MCPを再起動しlocal/public OAuth正常。具体的な資料名の個別追跡は未実施。記録はTASKS.mdの2026-11-13「未所蔵候補をZotero未確認と明示」を参照。

## 2026-11-13: DB監査NG時の部分検索公開

- 実装済み。全体DB監査はNGのまま、個別の索引済み監査に合格した資料だけを複製・物理フィルタ済みの検索世代へ公開する。失敗資料とOCR待ちは検索世代から除外する。未知のglobal不整合では公開不可とし、直前の検索世代を保持する。元の検索DBは変更しない。
- 管理ジョブは `run_db_audit.py --allow-partial-index` を使用し、状態は `completed_partial`。管理UIには部分公開件数を明示する。実DB監査・検索公開・サービス再起動はまだ行っていない。
- 変更・検証記録は `TASKS.md` の2026-11-13項を参照。全体カバレッジ実行は実蔵書ベースラインのNANJA886チャンク数ずれ1件が失敗。coverage予算にも既存 `src/update_citations.py` の271対263の不整合が残っているため、今後原因を確認する。確認時に現行PIDの `data/indexing.lock` が存在したため、実DB監査・公開・サービス再起動は索引終了後に行う。

現在の検証済み状態: 734添付・709資料・全DB監査合格・検索世代公開済み。外部OCR差替えを取込済み、残り索引/OCR待ち0。完全backup1世代・空き約92GiB。原画像確認済み94件の校訂補助は保持。全文校訂は未完了。最新結果と証明は末尾参照。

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

## 2026-10-08 クイック実行の原本欠落停止

- 当日のクイック実行4回は最初のライブラリ差分更新で約10秒後にexit 1。
  Zotero Local APIのfile redirect先にPDF本体がなく、添付列挙がfail-closedで停止した。
  DB監査や後続工程には進んでいない。前回レビューの監査排他問題とは別原因。
- 読取確認で対象2添付のstorage folderには全文検索用の補助ファイルだけがあり、
  manifestにも未登録。Downloads/Documents/Desktopで対応原本は見つからなかった。
  保存済み更新状況もmissing_source 2件。Zotero側で原本のダウンロード・再配置が必要。
- 直近保存済みDB監査は2026-10-06にcompleted。現在の新規資料の更新完了を意味しない。
  今回は原本・DB・コードを書き換えず、有料処理とクイック再実行も行っていない。
  この実行環境のZotero Local API接続は失敗し、ライブ状態の再照会は未確認。

## 2026-10-03 全DB監査の反映・完了

- 未コミットの既存変更を保持して継承。Zotero Local APIはHTTP 200、管理画面の3 LaunchAgentを
  再起動し、local Graph・local/public OAuth proxyのhealthすべて正常を確認した。
- `scripts/run_db_audit.py`を全件実行、exit 0。Zotero required/manifest 658/658添付、
  原本監査539,031 chunk、本文欠落頁・原本読取不能・orphan・dangling・unretrievableすべて0。
  V3 cutoverは633/633資料、failed/global failures 0、既存基準のまま合格。
- 自動修復は不要でrepairは空。本文・manifest・構造・FTSの修復や有料OCR/LLMは実行していない。
  新しい世代合格証明とcompleted状態を保存し、writer lock解除を確認した。
- 管理画面用system_statusでgate合格・失敗0・「DB監査に合格しました。」・lockなしを確認。
  内蔵ブラウザは利用不能で、実ブラウザ描画の目視確認は未実施。表示データ確認と区別する。
- 一次結果はdata/qualityのfull-db-audit-20261003.log、server_database_gate.json、
  server_source_verification.json、server_zotero_reconciliation.json、admin-audit-display-20261003.json。
  Herdr tab `w1:tX` / pane `w1:pZ`、所要約8分17秒、exit 0。
  以下の旧記録にある権限制限・全監査未合格は前回セッションの経緯であり、今回解消した。

- 監査・限定修復・診断・原本パス・管理画面の関連回帰テスト127件合格、Node依存1件skip。
  差分の空白検査も合格。既存変更と今回の記録は未コミットのまま保持。

## 2026-10-02 bounded database audit repair

- DB監査の共有writer lock、既知構造/FTSのdry-run＋backup＋1回の限定修復＋全再監査を実装。
  原本・抽出不足・未索引・途中取込・有料待ち・未知原因は対象と対応を管理画面上部へ表示。
  構造・ライブラリ更新後も監査する。監査の基準やcoverage承認条件は緩めていない。
- 点検で原本PDF欠落skip、不正/確認不能lockの削除、子異常終了後の合格gate残留を遮断。
  FTS本文・書誌・重複も検査し、FTS全内容を世代fingerprintへ追加した。旧合格証明は再監査が必要。
  詳細・限界は`developer/database-audit-repair.md`を参照。
- 前回不合格だった1590chunkの資料は利用者による構造更新後、現在の68nodeとfingerprintを
  読取検査して一致を確認済み。ただし全DBの再監査合格は未確認で、旧不合格gateが残っている。
- 最終関連237合格/Node依存1skip。新規診断・修復module coverage100%、予算0を登録。
  全件はMPS segfault、cache無効化で1883合格/2失敗。workerは通常環境の単独検証で合格、
  既存maintenanceログ保存の空transcriptは再現継続。coverageはGPU無効化のindexer未到達8行が超過。
  変更対象のcoverage悪化はなく、全件合格・全体予算合格とは扱わない。
- 実DBへの修復、全再監査、service再起動は未実行。localhost/Herdr socketは現在の環境で拒否される。
  関連変更のgit addはindex.lock作成を拒否され、未コミット。新規audit_repairだけは先の単独git addで
  stage済み。他の既存作業は保持した。反映後に管理画面のDB監査を実行する。

## 2026-10-01 reclaimed structure fingerprint and admin diagnostics

- 直近gateは632資料中1件のstale_structure_fingerprint、全体検査は正常。本文欠落ではない。
  全文toc判定をbodyへ回復した後も補正前fingerprintを保存していたことを、対象1590chunkで再現。
  builderの算出を保存内容へ合わせ、読取検証で一致を確認。実DBには未適用。
- 管理画面上部へ対象ID・理由・対応を追加。サービス再起動後、「文書構造・目次の差分更新」と
  DB監査（またはクイック実行）が必要。有料OCR不要。関連196テスト合格、slow5件skip。
  Herdr socketはsandboxでPermissionDeniedのため長時間検証を通常runnerで実行。
- 全件coverageはMPS empty_cacheでsegfault。TORCH_EMPTY_CACHE=0再実行は1843合格・2失敗。
  worker失敗は設定を戻した単独検証で合格。maintenance transcriptが空の1件は再現し、未修正。
  coverageはGPU無効化によるindexer未到達8行が予算超過。変更対象のcoverage悪化はなく、
  全件合格・予算合格とは報告しない。

## 2026-10-01 empty prepared Mistral batch

- 古い候補0件prepared状態を再利用し新規待機資料を送信できない不具合を修正。
  追確認で、候補数が正でもpreparedの候補一覧は古くなり得ると判明したため、prepared全件を送信直前に
  現待機列から再準備する。候補0なら送信せず、uploaded/submittingの再送防止は維持。有料Batchの
  再実行はユーザーの管理画面操作で行う。

## 2026-10-01 DB audit failure display

- DB監査の失敗レポートを日本語で説明し、管理画面の失敗履歴に理由・対応・ログを表示する。
  旧ログは失敗集計を表示、新規監査は資料名・添付・欠落ページ数を表示する。古いレポートは使わない。
  この変更で実DBへの監査や有料OCRは実行していない。
- 関連82テスト合格・Node依存1件skip、Python/JavaScript構文、致命的Ruff、CLI importに合格。

## 2026-09-30 DB audit output protection

- `run_db_audit.py`の既知P1を修正。3出力すべての保護対象・出力間衝突を検証してから旧gateを
  無効化する。相対パス、symlink、hardlink、SQLite補助ファイルを含む回帰テストを追加した。
  対象と関連チェック63テスト・compileall・致命的Ruff・CLI importに合格。
  実DBへの監査・書込みは行っていない。

## 2026-09-29 Zotero import duplicate-write prevention

- 『朝鮮酒類製法』が13秒差で2件登録され、両requestが`allow_duplicate=true`だった。proposalの単回性は
  別proposal間を排他せず、索引待ち中の再試行が最終検査を同時通過できた。全MCPプロセス共通のwrite
  lock内で再検査とZotero書込みを行い、identifierまたはsource URL完全一致はoverride不能にした。

## 2026-09-29 Japanese re-OCR route schema

- 再OCR候補JSONは言語を`language`で出力する一方、indexerは`lang`だけを読み、日本語候補もDoclingへ
  戻していた。両フィールドを受けて`ja`をNDLOCR-Liteへ送る。『朝鮮酒に就て』p.32–33でDoclingが
  縦列を左から右へ逆順連結したことから判明した。

## 2026-09-29 quick-update pre-audit catch-up

- クイック実行中にZoteroへ資料が追加され、最初の添付列挙にはなく監査時のrequiredだけ増える競合を
  確認した。DB監査直前に同じ差分索引をもう1回だけ実行し、途中追加をmanifest・本文索引へ追い込んで
  から監査する。再確認は有界で、変更なしなら通常の差分skipとなる。

## 2026-09-29 re-OCR adoption audit completeness

- 再OCR採用はprepared chunkから共通`source_coverage`を再構成・検証してmanifestへ保存する。不完全な
  coverageは正本更新前に拒否する。構造メタデータ付与後の段落からfingerprintを確定し、リスト値を
  通常取込・SQLite監査と同じJSON scalarでChromaへ保存する。
- 既存の対象資料を保存済み48/48頁・540 chunk結果から再採用した。coverageはexpected/attempted/textが
  すべて48、索引・構造・manifestのfingerprintは一致。DB監査はZotero required 639/639、原本欠落・
  orphan・dangling・unretrievable 0、cutover 614/614、failed 0で合格した。

## 2026-09-28 vertical Japanese PDF reading order

- 縦組みPDFは座標の横組みsortを使わず、line directionで判定したページのcontent stream順を保持する。
  縦列本文を見出し境界まで結合し、block numberで詳細geometryと対応づける。実資料は203/203頁・
  503 chunkとなり、報告箇所を263字の連続段落で確認した。
- 差し替え後の新添付を対象限定で再取込し、通常同期で削除済み旧添付を退役した。新添付はChroma・FTS
  とも503件、旧添付はともに0件。報告3 queryは段落・資料検索の双方で対象を返す。構造は更新済み、
  階層要約はsource変更により`stale`であり、有料再生成は別途行う。

## 2026-09-28 compact CJK retrieval and targeted re-OCR

- `MIN_RETURN_CHARS=200`が、縦組みPDFの正常な30〜40字日本語source regionをsemantic検索と
  `search_items`から除外していた。`ja`/`zh`は既定30字（`MIN_RETURN_CHARS_CJK`）とし、FTS直接一致は
  長さfloorだけで捨てない。報告された3 queryはいずれも対象限定段落検索5件、資料検索1件を返す。
- 対象限定NDLOCR-Lite再抽出は48/48頁、540 chunk、coverage 1.0、文字量比0.959でgate通過。
  queue runnerの採用関数キーワード不一致を直して正本へ採用し、構造`exact`、要約`stale`となった。
- 文字化け資料の除外同期は本文・FTS・構造・要約を削除済み。Remote MCPは検索修正版で再起動済み。

## 2026-09-28 summary freshness excludes empty structures

- 管理画面の階層要約件数が、本文・node 0件の`rag:exclude` itemも空の構造ヘッダとstale summary状態だけで
  1件と数えていた。要約監査を1件以上の構造nodeを持つitemに限定し、本文起点の実バッチ候補と一致させた。

## 2026-09-28 Laokoon RAG exclusion

- ZoteroのLaokoon PDF添付へ`rag:exclude`を付与し、除外同期済み。manifest、本文・要約Chroma、FTS、
  構造node、要約、添付artifactはいずれも0件。構造ヘッダは`unavailable`・空source fingerprintで
  検索対象を持たない。未解決artifact全体は0件。送信済みMistral Batchの結果はRAGへ採用しない。

## 2026-09-28 Remote MCP embedding device correction

- local `.env`はBGE-M3の絶対パスを明示していたため、`EMB_PROFILE=bge`でも明示モデル分岐の
  CPU既定値を選んでいた。macOSのBGEはモデルパス明示時もMPSを既定にし、local設定にも
  `EMB_DEVICE=mps`を明記した。MPS availabilityはtrue、関連59テスト合格、Remote MCP再起動後の
  local/public OAuth healthはいずれも正常。埋め込みモデル・次元・fingerprintは変更していない。

## 2026-09-28 readable sparse OCR pages

- 80字未満という長さだけで章扉・短い章末を未解決スキャン頁に数えていた。十分な文字率、制御文字なし、
  文字化けなしを満たす短文は正常なOCR文字層として保持し、空画像・短いラベル・記号ノイズは従来どおり
  疑わしい頁とする。文書全体の2%許容値は変更しない。対象PDFは再判定で未解決scan頁7→0、対象限定
  再取込後にextraction success、203頁・2,362 chunk・90,585字、未解決artifact全体は2→1となった。

## 2026-09-27 coverage budget platform correction

- macOSにだけある任意依存で到達した既存分岐までcoverage予算を縮め、Linux CIで5モジュールが
  悪化判定された。該当5件だけをCI実測上限へ戻し、今回の新規・変更コードの改善値は維持した。

## 2026-09-27 evidence handoff boundary

- `rag_search`の各段落結果へpath-freeなversion付き`evidence_reference`を追加。別リポジトリの
  Research Workspace MCPがZotero本文を複製せず、根拠位置と引用文を案件へ保存できる境界とする。

## 2026-09-26 read-only external text discovery

- stdio/Remote共通MCPへ`search_open_texts`と`inspect_open_text_candidate`を追加。NDL、J-STAGE、
  Open Library、`CINII_APP_ID`設定時のCiNiiを対象に文字資料だけを候補提示し、後者はローカルZoteroの
  title重複と書誌不足を確認する。外部ファイル取得、Zotero登録、候補永続化、索引更新はしない。
- 学位、掲載先、所属、引用数から品質スコアを作らず、観察可能な注意点だけを返す。引用データ欠落は
  `unknown_not_penalized`として減点しない。
- 実利用でCiNii/J-STAGEの年フィールド欠落、複数語の0件、NDL 429を確認。CiNii
  `prism:publicationDate`、J-STAGE `pubyear`を正規化し、`auto/all/any/phrase`検索、source別の
  戦略表示、NDL直列化・5分cache・429限定再試行を追加した。DOI/NAID/NDL IDを保持し、重複確認にも使う。

## 2026-09-26 admin confirmation keyboard submit

- 階層要約・Mistral OCRの確認ダイアログはformの`submit`を単一経路とし、入力欄のEnterと実行ボタンを
  同じ`dialog.close("confirm")`へ接続した。キャンセルは`type=button`で分離し、asset versionを更新した。
- Mistral Batchのstatus照会は終端状態だけでなく`queued`/`running`/`in_progress`もstateのphaseへ保存する。
  管理画面の現在状態にremote phase、完了数/総数、最終照会時刻を表示する。admin jobの完了は照会処理の
  完了であり、OCR batch完了ではないため、両者を画面上で区別する。
- 抽出失敗でmanifest未到達の添付は、Zoteroから削除されても旧Artifact行が残った。全件同期のstale候補を
  manifestだけでなくattachment-scoped台帳との和から作り、inventoryにないキーを既存の大量削除guard下で
  清掃する。PDF置換済み資料の旧EPUB failed行は対象限定で削除済み。
- Mistral Batch全体が`SUCCESS`でも、資料単位の504は通常の`output_file`ではなく`error_file`へ置かれる。
  collectorは両方を結合して解析し、408/409/425/429/5xxだけをretryableとして記録する。maintenanceは
  retryable reportのitemだけで新しいBatchを作る。Laokoon 1件の504結果を回収し、対象限定で再送済み。

## 2026-09-25 generic-title S2 identity repair

- 一般的な章タイトル`Introduction`が、著者なしのS2候補`An Introduction to the Bootstrap`へ
  タイトル類似度だけで誤採択され、被引用9,000件の照合を開始した。S2候補に著者がないtitle-search経路は、
  完全タイトルまたは副題を除いた主タイトルとの正規化一致を必須とする。著者欠落の正しい完全一致は維持する。
- 実行中のCitation jobを停止し、当該資料へ部分保存された誤引用7,144件を対象限定で削除して台帳を戻した。
  修正版のitem限定再実行は`not_found`で正常完了し、誤引用は0件となった。

## 2026-09-25 Mistral maintenance queue rollover

- ブラウザのMistral OCR jobは、2026-08の旧stateが`collected`かつ採用済みだと、新たな
  `awaiting_mistral_ocr_batch`を確認せず即時成功していた。採用済みstateではArtifact台帳をread-onlyで
  再確認し、待機候補があればbatch CLIの`--submit`へ渡して新しいstateを準備・送信する。待機0件なら
  外部APIを呼ばない。実データではPDF 2件（314頁・194頁）が候補・sourceとも解決可能。

## 2026-09-03 admin maintenance progress

- 階層要約の前段にある全資料の構造差分確認は、実測済みの直前回で約4分35秒かかったが、完了まで
  進捗を出さなかった。10件ごとの確認済み件数・変更数・失敗数をstderrへ逐次表示する。
- 30分ごとの読み取り専用`update_check`は実行記録を保持しつつ、ブラウザの実行履歴から除外する。
  更新状況欄の結果・確認日時・期限切れ判定は従来どおり表示する。
- Zotero追加直後のEPUB 1件が、実在しない`file://`先をLocal APIから返して確認全体を失敗させた。
  実在するfile redirectは復号して利用し、欠落はfail-openで原本欠落件数へ残す。通常の索引処理は
  引き続きfail-closed。更新状況には最新確認失敗の警告と、階層要約・要約索引監査を追加した。
  4種類の更新状況はデスクトップで4列1行、640px以下では1列表示とする。クイック実行が即失敗した
  場合も同じ原本欠落が第1stepをfail-closedで止めたもので、原本の再配置・再添付が必要。
- ブラウザの固定job catalogへ有料`mistral_ocr`を追加。`MISTRAL`確認後、保存済みphaseに応じて
  submit/status/collectを1段階進め、回収済みなら品質gate合格分だけをV3へ採用して構造を更新する。
  開始確認語は有料の`summary_batch`と`mistral_ocr`だけに限定し、その他は直接開始する。

## 2026-09-02 documentation audience split

- `README.md`と`docs/`を人間の利用者向けに限定し、実装構造、変更理由、回帰防止、コード変更後の
  再処理注意を`developer/`へ移した。開発者・コーディングエージェントの入口は
  `developer/README.md`、正本規則は引き続き`CLAUDE.md`とする。
- 旧`citation_graph/README.md`と開発文書5件を`developer/`へ移動し、利用者向け文書に残っていた
  退役機能の経緯、内部データプレーン契約、将来の移行計画を除いた。

## 2026-09-02 authenticated remote Citation Graph

- 従来の`citation_graph/server.py`と`http://localhost:7234`を変更せず、Google OAuth付きの独立proxy
  `citation_graph/remote_proxy.py`を追加。既存Remote MCPのGoogle資格情報・許可メールを共用し、OAuth
  state、PKCE、Google ID token検証、HTTPS限定署名sessionを通過したブラウザだけをloopbackのGraphへ
  転送する。FunnelはRemote MCPと分離したHTTPS 8443を想定する。
- Citation Graph本体とOAuth proxyを独立LaunchAgentとして管理する
  `scripts/manage_citation_graph_service.py`を追加。ログイン時起動、異常終了時10秒throttle付き再起動、
  install/status/restart/uninstall、local/public health確認を行い、秘密値はplistへ複製しない。
- OAuth公開URLの`/admin/`にメンテナンス画面を追加。manifest/gate/indexing lock/artifact、固定job、
  step/log/履歴を表示し、差分取込＋構造、DB監査、構造、10件要約、Citation更新だけを独立runnerで
  実行する。単一job、same-origin POST、確認語、actor記録、PID/job/token検証停止、再起動耐性を持ち、
  任意command、破壊的rebuild、force、全件有料要約は対象外。管理画面はCitation Graph本体と同じ
  パレット、タイポグラフィ、カード密度、状態色を使い、CSS assetは即時反映のため保存しない。
  日常運用向けのクイック実行は、索引差分、構造・目次差分、監査、Citation差分を順に実行し、
  失敗時は後続工程へ進まない。階層要約は含めない。読み取り専用の更新状況確認jobは、Zoteroと
  manifest、構造dry-run、Citation台帳を照合し、未更新件数・対象キー・確認日時を画面へ保存表示する。
  専用LaunchAgentがログイン時と30分ごとにこの確認jobを開始し、他job実行中は次回へ延期するため、
  画面アクセスは重い照合を待たず保存済み結果を即時表示する。確認語のないread-only jobは
  確認ダイアログを経ず直接開始し、確認語の必要な書込みjobだけ入力フォームを出す。launchdが
  bootout直後のbootstrapへ一時EIOを返す場合は短時間リトライする。再登録失敗時は旧plistとloaded状態を
  Citation Graph 3 Agent・Remote MCPとも復元する。
- 更新状況の索引判定は添付に加えてZotero note versionもmanifestと照合し、Citation判定は`--all`と
  同じ全書誌itemを対象にDOI・ISBN差分も数える。原本欠落・構造失敗・Citation errorは緑の0件に
  埋めず赤い要確認とする。45分超は期限切れ、書込みjob中は再確認待ちとし、正常終了後に確認jobを自動起動。
- browser adminのDB監査はlaunchdの限定PATHで`uv`を再探索せず、runnerを起動済みの
  `sys.executable`で3監査を実行する。実DB再監査はZotero 622/622、原本欠落・orphan・dangling・
  unretrievable 0、cutover 597/597で合格し、`server_database_gate.json`を再作成した。
- 直近reviewで、DB監査が開始時に旧gateを無効化するのに確認なしだった点、Zoteroで削除した
  DOI/ISBNを差分・台帳同期が扱わなかった点、自動再確認が全`RuntimeError`を競合扱いした点を修正。
  DB監査は`AUDIT`必須、識別子は空値も正確に同期し、再確認は専用競合例外だけを延期する。
- GitHub Actionsのcoverage予算に新規adminモジュール3件を登録し、`Check nothing lost its tests`
  の新規未到達文エラーを解消。`checkout@v5` / `setup-uv@v8.3.2`へ更新し、強制Node.js 24実行時の
  Node.js 20警告も解消する。v9はGitHub側のタグ解決に失敗したため採用しない。

## 2026-08-31 authenticated remote MCP

- 既存のstdio MCPを変更せず、同じtool registryをFastMCP Streamable HTTPで公開する独立入口
  `src/rag_mcp_http_server.py`を追加。Google OAuth資格情報・公開HTTPS origin・確認済みGoogle
  email allowlistを必須とし、HTTP待受はloopback限定。Tailscale Funnelから`/mcp`を公開する。
- 2026-09-01にmacOS LaunchAgent管理を追加。ログイン時起動、異常終了時の再起動、10秒throttle、
  `data/`ログ、install/status/restart/uninstallとlocal/public OAuth health確認を提供する。

## 2026-09-01 storage cleanup

- 検索不能な`pre-m5-incomplete`診断世代と、後発rollbackに包含済みの2026-08-14対象backup
  4件を削除。次に現行active V3を`data/backups/current-v3-full-20260901`へ一式backupし、作成時と
  独立verifyの両方でChroma/lexical 522,761件、manifest 622添付、SQLite quick check `ok`を確認。
  置換された旧`pre-h2s-ai-toc-20260815-83ef402`も削除した。OCR cache、BGE-M3、Granite環境は
  再生成・再取得コストがあるため保持した。`uv cache prune`は稼働中MCPがcacheを使用中だったため、
  安全ロックを尊重して見送った。

## 2026-08-15 generated PDF bookmark rejection

- 全頁に`00000___<32 hex>`形式の内部ID bookmarkを持つPDF 1件が、167偽chapter・
  156偽章要約を生んでいた。PDF outlineの過半数がこの形またはファイル名なら、
  chapter/path/treeの全経路で使用不能とする共通ゲートを追加。outlineあり原本131 PDFの
  read-only走査で影響は該当1件だけ。対象dry-runは584 chunk完全割当の`flat_fallback`
  23 node / 21 leaf、偽見出し0。
- 明示承認後、15,035,319,759 byteの検証済みbackupを作り、対象1添付だけAI TOCを再実行。
  9 anchor（coverage 1.0）、584 chunk、`recovered` 22 node / 11 leafへactive DBを更新した。
  正本9章を確認し、要約対象8章は全て`llm/accepted/searchable`。511字の`About this Title`は
  最小長規則でskip。DB監査593 item失敗0、原本欠落0、要約索引7,932 ID完全一致で合格。

## 2026-08-15 visible Herdr command panes

- `CLAUDE.md`に、CodexがHerdr管理下にいるときは長時間のtest/coverage/build/server/monitorを
  同一workspaceの専用タブで実行する規則を追加した。ユーザのフォーカスを移さず、同一cwd、
  タスク内のタブ再利用、終了時のタブID/ペーンID/結果報告を必須とし、Herdr外では通常実行へfallbackする。

## 2026-08-15 GitHub SSH preference

- GitHubのfetch/pushはSSH remoteを優先する。HTTPSで認証・権限エラーの場合はSSH認証を確認し、
  `git@github.com:<owner>/<repo>.git`へ切り替える。Claudeのrepo指示とCodex global指示へ反映済み。

## 2026-08-27 documentation refresh

- README・日常運用・Citation NetworkのSetup/Maintenance説明を現行実装へ同期。項目6は退役済みで、
  relation reportは`review_relation_reports.py`の明示実行が必要。M5 readinessは完了前の判断記録で
  再実行手順ではないと明記し、CLAUDEの監査済み現況値も更新した。

## 2026-08-27 limited summary embedding scope

- Maintenanceの10件差分要約が全件`skipped_current`でも、`--all`扱いで約7,932要約を再埋め込みする
  不具合を修正。limited runは変更itemだけ、全件currentなら埋め込み0件。limitなしの明示的な
  `--all`だけ全索引reconciliationを行う。limitはcurrent除外後に適用し、後方のstale itemへ到達する。
  要約候補の走査・選択件数と、要約索引の埋め込み件数進捗も追加した。

## 2026-08-15 Citation Graph title repair

- Citation GraphのChroma metadata取得は、同一itemの章名も混在する`title`を文字列`MAX`で
  選ばず、反復数最大の書誌値を使う。Citation対象576 itemのread-only監査で旧規則の
  誤選択399 itemを確認し、報告2 itemはどちらも正しい書名になることを実DBで照合した。
  active DB、構造、要約の更新は不要。文書構造のattachment rootは複数添付識別用の
  ファイル名なので、書名と混同して構造fingerprintを書き換えない。

## Objective

監査済みactive V3を検索品質・クラスタ・引用同定・構造復元の正本として維持し、個別に
報告された表示・抽出・構造品質の問題を対象限定で診断・修復する。

## 2026-08-13 M5 completion

- clean rebuildと既存Mistral cache 48件の採用は完了。active V3はmanifest 618添付、
  `hnsw_validated=true`、inflight/failed/deferred 0。Zotero required 618、原本欠落頁0、
  orphan/dangling/unretrievable 0、cutover監査593/593合格。
- Zotero reconciliationはmanifest済みEPUB siblingの現在のattachment-local tagも個別照会し、
  `rag:exclude`ならPDFをrequiredから外さない。取込側のusable sibling規則と一致し、実照合618/618合格。
- rebuild後に検出したunchanged structureのChroma node metadata未同期を修正し、2,857件から0へ
  戻した。Zotero監査はattachment-local excludeと、committed EPUB siblingを持つ
  `rag:prefer-epub` PDFを取込と同じ規則で扱う。
- 警告検証でGranite失敗の内因を不正crop座標と再現。例外chainをrunner境界で保持する。
  崩壊doctagはDB書込み前に検査し、本文を保つ反復suffix除去、少数bbox反転の限定正規化、暗色scanner
  matte頁だけの一時crop再試行を追加した。再試行PDFは非crop頁を元PDF objectのまま保持する。
  最小失敗資料は保持版でGranite 5/5頁・41 chunkまで回復。対象8件だけの選択再取込は完了し、Granite
  1件、Docling安全fallback 7件。failed/deferred/inflight 0、manifest 618、HNSW validated、3監査合格。
  Docling workerはtimeout/crash交換時にkillまでescalateして必ずreapする。
- EPUB部分coverage 69冊・276 spineのうち270は100字以下の非画像補助wrapperだった。狭いblank
  判定の非書込み再抽出で67冊がcomplete、残る2冊6 spineはfail-closed。active DBは監査済み旧抽出
  のままで、本文chunkは同一。次にこのmetadata-only差分を採用する場合もattachment scopeを明示する。
- PDF部分coverage 32件・163頁は主に画像頁。本文と画像artifactを分ける設計なしに自動採用しない。
  RapidOCR空結果274回はsubprocessからcountを返す仕組みを作るまでログ抑制しない。

## 2026-08-14 structure repair

- PDF内蔵outlineがないMistral資料をstructure-only Maintenanceが再読すると、OCR由来の
  `structure_path`を消してflat fallbackへ落とす経路を修正した。content-addressed raw OCR cacheを
  ローカル再解析し、保存済みchunk ID集合との完全一致かつ全chunk mapping時だけmetadataを再投影する。
  mismatchは採用せず、API call・rechunk・re-embeddingは行わない。
- 影響資料1件は書込み前dry-runと対象backup後、2,904 source chunkだけをitem scopeで修復した。
  `exact` 1,217 nodes / 1,104 leavesとなり、Citation Graphへ112 visible nodesが返る。更新前後の
  Chroma ID・本文は同一。ローカルbackupは`data/backups/pre-structure-repair-*-20260814/`。
- 続けてflat fallback 199件をread-only inventoryし、Mistral 23件中、cache・ID完全一致・全chunk
  mapping・exact/recoveredの安全ゲートを通る14件だけをitem scopeで修復した。9件はflatのまま、
  非Mistral 176件は未変更。対象25,897保存行のID・本文は同一で、visible outline空は0。
  現分布はexact 174 / recovered 233 / flat fallback 185。対象backupは
  `data/backups/pre-flat-mistral-structure-repair-20260814/`。
- AI TOCが全見出しをlevel 2から返すと先頭見出しが文書全体の偽親になるため、最小levelを1へ
  正規化した。Abstract後の本文だけがdeeperな誤応答も、連続runを同じ幅だけ上げて機能領域を閉じる。
  採用済み47件を全件dry-runし、改善が明確な21件だけをbackup後に更新、重複が表面化する1件は保留。
  対象21,520保存行のID・本文は同一、構造はdry-runと一致、再埋め込みなし。backupは
  `data/backups/pre-ai-toc-level-repair-20260814/`。
- EPUB fragment TOCが正規pathを切り替えた後もspine内の古いDOM見出しstackを持ち越し、文書タイトルや
  章見出しを各sectionへ重複挿入する経路を修正した。209 itemのread-only再解析でpath差分のある8 item
  だけをbackup後に更新し、3 itemはsource/chunk完全一致またはusable TOC gate不合格で未変更。
  対象4,154保存行のID・本文は同一、再埋め込みなし。全canonical treeでAbstract・概要・摘要rootの
  別見出し子孫は0。backupは`data/backups/pre-epub-toc-boundary-repair-20260814/`。

## 2026-08-14 summary trust metadata

- 階層要約監査は索引8,074/8,074件一致だが、6 itemが`degraded/no_llm_summary`で停止した。
  余剰status 1件は既知のnote-only除外で正常。全件再生成は行わない。
- summary-onlyの文単位根拠検証統計をinput scopeへ保存し、完全合格を`accepted`、根拠確認済み文が
  残る部分合格を`candidate`として採用する。Citation Graphはverified/limited/legacy/unavailableを
  明示する。既存合格要約は検証記録なしのまま保持し、有料API callとactive DB書換えは未実行。
- coverage付き既定suiteは1,636 passed / 7 skipped / 5 deselected。要約生成本体は243行へ縮小し、
  function-size上限も同時に下げた。
- 2026-08-15にuser承認後、失敗6 itemだけを`--force --embed`で再生成した。5件は初回、
  約119万字が1章へ集約された1件は2回目で成功。全6件が`accepted`で根拠確認文の棄却0。
  要約索引は8,080/8,080件、全体の階層要約監査は合格。全件再要約は行っていない。

## 2026-08-15 summary maintenance progress

- Maintenance Widgetの全件要約`SUMMARIZE`確認を、処理開始時ではなく項目4の選択直後へ移した。
  後段処理後の入力待ちは発生しない。
- 要約CLIはitem完了数/総数・status内訳と、API送信/応答/失敗/処理中件数を逐次表示する。
  正常応答では根拠確認済み文数/生成文数も出し、並列worker間の出力はlockで整列する。
- coverage付き既定suiteは1,640 passed / 7 skipped / 5 deselected。`summary_core.py`の未到達文
  上限は28から18へ下げた。

## Read first

1. `CLAUDE.md`を最初から最後まで読む。
2. `SPEC.md`のactive V3 data planeと、`TASKS.md`の2026-08-10節を読む。
3. `developer/post-refactor-followups.md`で、実データ判断が必要な残件を確認する。
4. `git status --short`と`git log -3 --oneline`で、ユーザー変更と現在のコミットを確認する。

## Current repository state

- PDF取込の最初のseamとして明示NDLOCR/Docling overrideを
  `_extract_pdf_override`へ分離し、実extractorを呼ばない決定的テストで固定した。
  部分成功とartifact statusの純粋契約も追加した。
- 通常PDF抽出後のgateを純粋な`_pdf_gate_plan`と環境adapterへ分離し、
  5 actionとfast-path/queue照会の短絡を決定的fixtureで固定した。
- Mistral deferのartifact status・manifest・既存chunk保持・inflight清掃を
  `_defer_pdf_to_mistral`に隔離し、実DBを使わない統合fixtureで固定した。
- OCR layer auditの無効/cache/一時障害/原本障害/標本不足を
  `_audit_pdf_ocr_layer`に隔離し、LLMを呼ばないfixtureで固定した。
- born-digital PDFの画像頁patchを`_patch_born_digital_scanned_pages`に隔離し、
  読順splice・失敗時保持・文字0件のfigure解決をfixtureで固定した。
- scan-derived OCRの欠落頁を`scanrepair` namespaceで置換する責務を
  `_repair_scan_derived_pages`に隔離し、blank再計算と失敗時保持を固定した。
- corrupted text pageのgarbled chunk全置換・読順splice・quality再計算を
  `_patch_corrupted_text_pages`に隔離し、worker失敗時の元データ保持を固定した。
- OCR layerの無いscanのMistral deferとDocling/Granite置換を
  `_run_initial_scan_replacement`に隔離し、provenance・audit非適用・失敗時の状態を固定した。
- PyMuPDFが0 chunkだが頁がある非scan-replacement PDFのDocling fallbackを
  `_extract_empty_pdf_with_docling`に隔離し、provenance・試行状態・失敗・0頁短絡を固定した。
- 劣化・未検証OCR layerのMistral deferとDocling/Granite置換を
  `_run_post_audit_scan_replacement`に隔離し、audit継承と失敗時の状態を固定した。
- generic gateのDocling正常採用と不採用/例外時のPyMuPDF fallback保持を
  `_escalate_pdf_to_docling`に隔離し、quality-uncertain理由の追記を固定した。
- AI TOCの同一source no-structure継承、accepted/rejectedのchunkとdiagnostics更新を
  `_recover_pdf_outline_with_ai_toc`に隔離し、実LLM無しで固定した。
- 同一sourceの確定済みAI TOC no-structure判定を、対象限定の`--refresh-ai-toc`＋
  `--force-reparse`で安全に再評価できるようにした。item/attachment scopeとfeature enableを
  必須にし、PDF以外・parser/OCR override・quality/retry modeとの曖昧な併用は拒否する。
  discovery後にもscopeが非空かつPDF-onlyか検証し、EPUB/HTMLやmixed itemを正本write前に拒否する。
  通常の負キャッシュ節約とattachment commitは不変で、manifest/fingerprint手修正は不要。
- 5種類のPDF gate action実行を`_dispatch_pdf_gate_action`に集約し、
  disabledタグとlocal-exhausted時のDocling非再実行を追加固定した。
- 通常PDFのpre-gate sequenceを`_prepare_pdf_for_structure_gate`と`_PdfPreGateState`へ
  呼出し順不変で集約し、`_extract_pdf_chunks`を113行まで縮小した。
- M1は完了。最初のseamとして、強制Mistral採用以外の通常HTML/EPUB/PDF dispatchを
  `_extract_attachment_by_source_type`へ分離した。合成fixtureで各extractorの排他選択と
  PDF deferred結果の保持を固定した。次に抽出済みchunk・status・manifest情報から
  attachment 1件分の`PendingAttachmentCandidate`を副作用なしで組み立て、全fieldを
  `PendingIndexBatch.add_attachment`で一括stageするようにした。
- M3の隔離scale pilotは完了。`scripts/embedding_scale_pilot.py`がfake/real BGEを明示的に分け、
  active V3とのpath重複を拒否する。BGE-M3/MPSの300合成chunkはbatch 128・sync 10000で
  `4.59 chunks/s`、peak RSS `900.53 MB`、close/reopen後300 IDs一致、HNSW query成功。
  batch 8の部分中断再開と、途中upsert失敗後のvector/FTS補償も成功した。
  `--output`はactive relations DB本体とSQLite sidecarもpilot開始前に拒否する。
  計測開始時は新規または空のdata planeを必須とし、既存pilot planeのID skipをthroughputとして
  誤報しない。同一呼出し内の意図的な中断・resumeだけが既存IDを利用する。
- M2は完了。`pdf_extract.py`の既定suite到達は73%だが、フェーズ別ではfallback/OCR 6%、
  finalize/error 28%に留まり、実資料baselineもcorrupted/OCR routeを対象外としている。そこで
  chunk生成・OCR本体は動かさず、最終chunk ID検査とtext-defect付与だけを純粋な
  `_finalize_pdf_output`へ分離した。`extract_chunks_from_pdf`は614行から607行になった。
  今回のrebuild世代では現行heuristic、OCR route、chunk本文・IDを凍結し、P3 flat-PDF候補は
  実資料評価を要する次世代変更へ送る。clean rebuildは旧chunkを流用せず全件再抽出する。
- M4の元preflightはruntime `4b58d6b`で完了し、dry-run inventoryは
  590 items / 616 attachments（PDF 364、EPUB 208、HTML 44）、canonical writeなし。
  `data/backups/pre-clean-rebuild-20260810-4b58d6b`へ8.67GBのrollback snapshotを作り、別copyから
  Chroma 513,683、FTS 513,684、manifest 614、lexical/relations quick check `ok`を確認した。
  既知の孤立FTS 1行は修復していない。backup後も空き70.6GB、indexing lockは残っていない。
  backup destinationはsource Chroma自身・配下を実パス比較でcopy前に拒否する。
- userの明示変更によりlocal `.env`はPDF構造復元、AI TOC、Mistral queueが1。AI TOC採用後の
  参照節を再解析するlocal Docling flagも1。OCR layer audit、query expansion、LLM summaries、
  LLM reference extractionは0のまま。queue生成は外部送信しないが、Mistral Batchの実送信・採用と
  適格PDFのAI目次は別途有料call承認を要する。
  `developer/embedding-rebuild-readiness.md`がgo/no-go、実行入口、rollbackの記録である。
- 150行超の関数は22件から16件へ減少。最大は
  `index_from_zotero._index_library`（1,092行）、次が`pdf_extract.extract_chunks_from_pdf`（607行）。
- 既定suiteは1,599 passed / 4 skipped / 5 deselected。実資料取込baselineは5 passed。
  baseline子プロセスはlocal `.env`に関係なくhosted ingestion feature 6種を強制offにする。
  初回slow差分のPDFは全3頁でAI目次の最小30頁未満、AI TOC statusも無かったため有料callは
  発生していない。active V3への書込みもなく、防壁追加後の再検証は全件hosted-offでpass。
  抽出・取り込み・構造を変更したら
  `uv run pytest -m slow`も必要。
- coverage予算の`pdf_extract.py`は、M2以前の207からCI Linux実測205へ下げている。macOSでは
  同じ`not slow and not corpus` selectorが202だが、その値を全環境へ要求するとLinux CIだけが
  失敗するため、クロスプラットフォーム上限は205とする。製品コードや抽出挙動の差ではない。
- M4.4で、clean rebuildの完全性検査をHNSW ready公開より前へ移し、失敗時の
  `hnsw_validated=false`をMCP read pathが永続的に拒否するようにした。後段の
  `rebuild_document_structure.py`も非dry-run全体で共有indexing lockを持つ。indexer code
  fingerprintは`sha256:f3f1ebbac3e383b0c94d22c696caaad45c62d7eabc8b169d0b96a9ae01f5eec5`。
- M4.5は完了。`environment_with_saved_dotenv`が保存済み`.env`/`.env.policy`を親環境へ上書きし、
  indexer・structure rebuild・audit childへ明示的に渡す。親long=Granite/queue=0より保存済み
  long=Mistral/queue=1が両rebuild childで勝つ回帰テストを追加し、対象54件、compileall、fatal Ruff、
  差分検査に合格した。
- **M5前の履歴:** 修正前のclean rebuildを33/618で停止し、差分継続も353/619で停止した。当時の
  active V3はmanifest 352件、inflight 1件、`hnsw_validated=false`でMCP拒否だった。この世代は
  再利用せず、その後のM5 clean rebuildで置換済み。
- M5直前に旧complete-generation snapshotの欠落を検出した。当時のactiveは検索不可だったため、
  未完成世代を診断用に一式退避した。Chroma/FTS 272,007行、manifest 352件、SQLite quick checkは
  いずれも`ok`だったが正常世代のrollbackではなく、2026-09-01の容量整理で削除した。
- user承認後のM5初回実行は8/619で停止した。監視ログのOCR layer audit `measured`を契機に、
  保存済み`.env`でOCR layer auditがreadinessと逆に1だったことを検出し、auditだけ0へ戻した。
  この部分世代は再利用せずclean rebuildを再度最初から行い、完了した。query expansion、LLM summaries/
  reference extraction、Mistral OCRはuser確認により1でよく、保存設定は1。再実行childは開始時環境を
  固定しているため前3機能は0のまま完走させる。Mistral queue deferred 1件、Batch送信・採用なし。
- reviewのP1だった`run_db_audit.py`のreport出力先保護は2026-09-30に修正済み。
  残るP3はS2 author-less識別とflat PDF 3形状で、どちらも実データを読んでから方針を決める。

## Existing V3 database assessment

active V3はM5 clean rebuildと後続の対象修復を完了した監査済み世代であり、検索・品質評価の
正本として使用できる。

- active planeは`zotero_paragraphs_v3` / `manifest_v3.json` / `lexical_v3.sqlite3`。
- 2026-09-01 backup時点でChroma/lexical 522,761件、manifest 622添付。
- 直近の全DB監査は593 item中失敗0、原本欠落頁・orphan・dangling・unretrievableはいずれも0。
- H2SDTWFQ修復後の要約索引監査は期待/実在7,932 ID一致。現在の復旧点は検証済みの
  `data/backups/current-v3-full-20260901`。

## Next work, in order

`TASKS.md`を進捗の正本とする。M0〜M5、監査、対象構造修復は完了している。次の作業は
監査済みactive V3を維持しながら、個別に報告された表示・構造品質の問題を対象限定で診断する。

1. **M1（完了）**: 通常attachment dispatchとpending候補の組立を決定的fixtureで固定した。
2. **M2（完了）**: 最終出力確定だけを純粋関数へ分け、現行抽出・chunk境界を今回の世代として
   凍結した。同じ世代内でchunk本文・IDを変える未解決変更はない。
3. **M3（完了）**: 暫定bulk設定は`UPSERT_BATCH_SIZE=128`、
   `CHROMA_HNSW_SYNC_THRESHOLD=10000`。300合成chunkで`4.59 chunks/s`・peak RSS
   `900.53 MB`を確認し、中断再開・補償・reopen・実queryも通した。
4. **M4（完了）**: 対象commit、dry-run inventory、現V3 backup、容量、lock、埋め込み設定、
   有料機能無効、rollback点をgo/no-go表で確定し、`REBUILD`入力前で停止した。
5. **M4.1（完了）**: 対象限定のAI TOC負キャッシュrefreshを実装・検証し、runtimeを
   `developer/embedding-rebuild-readiness.md`へpinしてReady to Embedへ戻した。
6. **M4.2（完了）**: pilot/backupの稼働データ防壁とrefresh解決後scopeを修正・検証し、
   runtimeをreadinessへpinしてReady to Embedへ戻した。
7. **M4.3（完了）**: pilotの開始data planeを新規/空に限定し、既存planeの測定誤報を拒否。
   実装runtimeをreadinessへpinしてReady to Embedへ戻した。
8. **M4.4（完了）**: 不完全clean generationをHNSW readyにせず、MCPもmanifest gateで拒否。
   後段structure writerを共有lockで排他し、埋め込み開始に直接必要なreview指摘を解消した。
9. **M4.5（完了）**: Setupの全DB lifecycle childで保存済みconfigを親processの古い値より優先し、
   stale Granite/queue設定を使った事故の回帰テストを追加した。
10. **M5（完了）**: clean rebuild、Zotero・原本・DBの3監査、HNSW公開を完了した。

## Decision boundaries

- 合成fixture、純粋関数化、挙動不変の責務分離は自律的に進めてよい。
- 抽出heuristic、OCR route、chunk境界、S2 author-less条件、flat PDF昇格条件、固定8クラスタの
  変更は生成物・実資料を読み、精度trade-offが見えた時点でユーザーへ判断材料を示す。
- 現DBへの書込みは対象を明示し、dry-runとbackupを先行する。fingerprintは手修正しない。
  全件rebuildと有料LLM/OCRは、その都度ユーザーの明示承認後だけ実行する。実資料baselineは
  hosted featureを強制offにして検証する。
- 実データを書き換えない診断では、`.env`を`load_dotenv_native(ROOT)`で読んでからactive planeを
  解決する。識別子、書名、絶対パスを追跡ファイルへ保存しない。

## Required handoff discipline

変更ごとに`TASKS.md`と品質予算を同じコミットへ含める。完了または方針変更時にはこのファイルも
更新し、新しいセッションが古いDB診断や開始点を前提にしないようにする。

# 2026-09-29 CI coverage予算のLinux差分

- GitHub Actions run `36441132574` はテスト成功後のcoverage ratchetで失敗した。
- 新規の未到達防御分岐2件（PyMuPDF詳細辞書の例外fallback、re-OCR構造fingerprint不一致）
  は直接テストを追加した。
- macOSでは追加後に旧上限へ戻る一方、Linuxでは既存の任意依存・環境分岐により
  `pdf_extract.py` がさらに4文、`text_utils.py` が1文未到達になるため、その差だけ上限を補正した。

# 2026-09-29 承認付きZotero収録

- `propose_zotero_import`は候補と重複検査結果を24時間固定し、保存しない承認句を返す。外部書込みなし。
- `approve_zotero_import`は承認句の完全一致、単回claim、直前重複再検査、Zotero Local APIの
  native runtime authorizationを経てmetadataまたはPDFを追加する。
- PDFはsource別HTTPS allowlist、250MB、`%PDF-`を検証し、Zoteroの3段階upload後に
  `index_from_zotero.py --item ... --force-reparse`で対象だけ索引化する。
- proposal状態は既定で`data/zotero_import_proposals.json`（gitignore対象のdata配下）へ保存する。
- 新機能初回CIで`update_citations.py`の既存11文が実行順依存で未到達になったため、skip、
  DOI解決成功、mapper例外の3経路を直接テストへ固定した。coverage上限は緩めていない。
- `import_mode=epub`を追加。allowlist内の`.epub`直接URLだけを受け入れ、ZIP内`mimetype`を
  検証して`application/epub+zip`添付として保存し、PDF同様に対象限定で索引化する。
# 2026-09-29 Maintenance進捗バー

- 管理画面の実行中ジョブに進捗バーを追加。ログの`PROGRESS x/y`または`進捗 x/y`を優先し、
  取得不能時はstep index/totalと開始後経過時間から各step内10〜90%を概算する。
- 概算は「経過時間からの目安」とストライプで区別し、完了状態以外は99%を超えない。

# 2026-09-29 承認済み取得元とAI追加タグ

- 収録proposalでsource catalog/domain allowlistを要求せず、承認済みの任意の直接HTTPS URLと
  HTTPS redirectを許可する。250MB上限とPDF/EPUB実体検証は継続する。
- AI経由で作成する親Zotero itemには`AI-added`タグを付ける。

# 2026-09-29 Zotero 9書込み互換性

- 実機Zotero 9.0.6はLocal API readには応答するが、Zotero 10以降のwrite protocolで必要な
  `Zotero-Server-ID`を返さない。停止・Local API無効ではなく、版の非対応だった。
- Zotero 10以降ではnative runtime authorizationを優先する。旧版では
  `ZOTERO_USER_ID`と書込み権限付き`ZOTERO_API_KEY`が揃う場合だけWeb APIへ切り替え、
  未設定なら必要な対応を版番号付きで通知する。
- 公開MCPは`import_zotero_candidate`へ一本化した。Claude UIのdestructive tool確認をユーザー承認
  とし、独自のproposal承認句は内部の単回実行保護にだけ用いる。
- Remote MCPからの初回収録4回が`POST /api/local/authorize`で120秒待ってReadTimeoutになった。
  Local API readとserver IDは正常で、Zoteroのnative許可画面待ちが原因。`Always Allow`のキーを
  `data/zotero_local_write_auth.json`へmode 600で保存・再利用し、401なら削除して再認可する。
  診断時のconsole sessionはscreen lockedだったため許可画面を操作できなかった。認可要求だけは
  30秒で終了し、unlock後に`authorize_zotero_local.py`を実行するよう案内する。
- 認可後のHarwood収録は親・添付とも428になった。親子参照用の事前keyを持つ新規itemに
  `version`がなかったためで、両方へ`version: 0`を追加した。
- 続くHarwood試行では親・添付とも`primaryData not loaded for item (null/1/<key>)`になり、
  Local APIは`version: 0`でも事前keyを新規作成として正常処理しなかった。事前keyを廃止し、
  親作成→返却key取得→添付作成の二段階に変更した。

# 2026-09-29 韓国語PDF品質判定

- 報告された韓国語PDFを原本とFTSで監査した。28ページ全てに可読な埋込本文があり、索引にも
  108チャンク存在する。水俣・移住労働者・日本窒素・興南工場の韓国語長語は検索可能だった。
- 24ページの`content_corruption=0.6`は、Hangul主体の本文へ英語common-word欠落規則を適用した
  誤検知。Hangul比率20%以上なら同規則を適用しない。2文字の韓国語語句がFTSで0件になるのは
  trigram tokenizerの別制約であり、この品質修正には混ぜない。
- 親item `5GLU7NDK`で対象再取込し、F4RRNSZZは28頁・109 chunk・corrupted 0へ更新した。監査で
  新規Leow添付の未索引を検出して対象索引化し、Chromaのみの85 IDをFTSへ補完、HNSWを検証した。
  最終cutoverは616/616、failed 0、global failures 0で合格した。

# 2026-09-29 Zotero取込の巻号ページ保存

- 取込候補の正規化契約に`volume`・`issue`・`pages`がなく、J-STAGE/CiNiiが返すPRISM書誌を
  proposal保存時に捨て、Zotero journalArticleにも送っていなかった。
- 3項目を候補・proposal・Zotero payloadまで通し、開始・終了ページは`pages`の範囲表記へ統合する。
  J-STAGEは`prism:volume/number/startingPage/endingPage`、CiNiiも同名PRISM項目を使用する。
- 出版社はCiNii/NDLに加えてJ-STAGEの`publisher/name/(ja|en)`も読み、journalArticleとbookの
  `publisher`へ保存する。bookは候補に巻がある場合に`volume`も保存する。

# 2026-10-03 添付ファイル名変更への追従

- T2IGNA5Yは保存済み`MediaArtHistories, Introduction.pdf`がなく、同じ添付folderの
  `Introduction.pdf`にサイズ・既存内容指紋が一致した。変更者・時刻は未確認。
  Zotero公式では書誌情報による自動命名とZotero 8のメタデータ変更への同期が説明されている。
- 差分取込のskip時に保存パスを同期していなかった。署名一致でskip/quality_onlyとなる場合、
  現在のZoteroパスをmanifestに保存する。署名のない移動は再取込へ回す。
- 原本監査は欠落パスを添付IDのstorage folder内で照合し、唯一のサイズ・署名一致候補を
  通常のページ監査に渡す。候補重複・不一致・署名欠落・symlinkは推測せず失敗する。
  既存指紋は先頭末尾各1MiBのサンプルであり、一般に全ファイルハッシュではない。
- 関連テスト・関数サイズratchet33件合格、fatal lintとdiff check合格。T2IGNA5Yの
  実ファイル解決もread-onlyで確認。サービス反映・全DB監査・実manifest更新は未実施。
  Herdr socketはPermissionDeniedで通常runner使用。

## 2026-10-03 反映・再監査の実行結果

- 利用者指示でservice restartと修正版run_db_auditを実行した。launchctl kickstartは
  Operation not permittedで拒否。serviceはlaunchctl printでrunningだが修正版反映は未確認。
- 全DB監査はZotero Local APIへのConnectErrorで最初の照合から停止。旧gateは無効化され、
  server_database_audit_status.jsonにfailedを記録。合格として扱わない。
- writer lockを保持してT2IGNA5Y限定の原本監査を実行、exit 0/passed true。
  lost pages・原本読取不能・orphan・dangling・unretrievableすべて0。
  一次結果はdata/quality/renamed_attachment_verification.json。
- Herdr socket拒否のため通常runner使用。反映・全監査の残作業は権限制限のない端末で
  `.venv/bin/python scripts/manage_citation_graph_service.py restart`、続いて
  `.venv/bin/python scripts/run_db_audit.py`。Zotero Local API接続が必要。

## 2026-10-03 Zotero接続エラーの切り分け

- 現設定はhttp/127.0.0.1:23119/api。lsofではZotero PID 81538が同portをLISTEN。
- 同じ実行環境のcurl verboseは接続直後にOperation not permittedを返す。
  今回のConnectErrorはCodex sandboxのローカル通信制限に起因し、Zotero停止やDB破損を
  示すエラーではない。APIのHTTP応答・機能自体はこの環境から未確認。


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

### 2026-10-15: 資料デバッグ・編集履歴を実装しサービスへ反映

- 別ページ/admin/debug/を管理画面から開く。問題PDF一覧、紙面/チャンク比較、本文・目次修正、下書き/差分/明示DB反映を実装。保存日時・保存者・前後内容を追記型履歴へ保存し、復元も新しい版にする。原本や履歴を上書きしない。利用手順docs/document-review.md、契約SPEC.md、実装安全性developer/document-review.md。
- 反映は固定管理job→共通writer lock→現gate/原本/索引/下書き版検証→対象差分journal1世代（未圧縮上限128MiB）→ローカル再埋め込み/構造/FTS更新→全監査。失敗時補償復旧、階層要約はstale。強制再取込後の自動再適用は行わず履歴から人間が確認。本番資料の校訂をテストとして実行していない。有料OCR/LLMなし。
- 全体2,135passed/6skip/5deselected（103.52秒）、新規7module535文100%到達。native rollback、履歴追記/復元/競合、認証/Origin/原本変更拒否、固定jobとNode DOMの非同期保存競合を検証。文書/function/lint12件、fatal Ruff/compileall/src.cli import/diff検査合格。coverage改善を採択、Linux差の既知4moduleは従来上限維持。
- 実読取りPDF一覧472件、既知差替え資料106頁/753チャンク・指定頁6チャンクを取得。writer未実行を確認して管理サービス再起動、Graph/local/public OAuth正常、新API/ページの未認証401を確認。Browserに利用可能backendがなく実画面目視は未実施。Herdr w1:t17/w1:p19、証跡data/quality/document-review-20261015/。別用途のWORKSPACE_MCP_IMPLEMENTATION_HANDOFF.mdは保持しコミット対象外。

### 2026-10-15: 固定画面・直接目次編集・注/参考文献修正へ更新

- /admin/debug/の画面全体をviewport固定とし、PDFは初期縦横fit。左右hover矢印/入力中を除く左右キー/物理ページ入力/倍率指定に対応。本文・目次・注/参考文献・差分・履歴をタブで切替え、PDFと保存操作を常時表示する。詳細はdocs/document-review.md。
- 目次は紙面の目次ページに依存せず、名称/階層/開始ページ/ページ内位置を直接編集。未抽出位置は下書き保存のみ許可。注/参考文献は文字起こしと既存zoneのページ範囲/チャンク分類を編集でき、分類前後も追記型履歴/復元へ保存する。分類が既存構造保護検査と不一致なら黙って変更せず反映前に拒否する。
- 注/参考文献に関係する本文・実効zone変更はreferences stale/Citation pendingへ戻す。同台帳も対象item限定journalに含めて復旧する。外部再処理は自動起動しない。原本/抽出・復元規則は変更せず、本番校訂・有料処理なし。
- 最終全体2,141passed/6skip/5deselected（95.40秒）、8module601文100%到達、coverage悪化なし。Node DOMで3サイズfit/拡大領域/タブとページ/直接目次と分類/編集保持/保存競合、追加でitem限定台帳復旧を検証。文書/function/lint・fatal Ruff/compileall/src.cli import/diff検査合格。writer未実行確認後service再起動、Graph/local/public OAuth正常、新API未認証401。Browser backendなしで実画面目視は未実施。Herdr w1:t18/w1:p1A、証跡data/quality/review-ui-20261015/。

### 2026-10-15: アウトライン目次とホイール誤変更の防止

- 目次の数値階層欄を廃止。字下げ表示、見出し名入力中のTab/Shift+Tab、左右ボタンで子見出しごと移動する。先頭/階層飛越/8段超過を拒否し、Escで開始位置欄へ移動できる。開始位置は行内の開閉欄へまとめる。
- ページ/倍率/範囲指定はtext+numeric inputmodeとしホイールによる値変更をなくす。通常スクロールは妨げない。保存形式・履歴・本番DB・原本は変更しない。再読込から適用、再起動/有料処理なし。
- 関連41passed/1skip（3.65秒）とNode DOMでアウトライン/子見出し/制限/数値spinbox不在/既存操作を検証。実ブラウザ目視は未実施。Python実装は未変更で全体再実行なし、直前の全体2,141passedを維持。

### 2026-10-15: 目次の途中挿入へ対応

- 追加メニューボタンを外し、一覧先頭/見出し間/末尾の挿入位置でhover/focus時に＋を表示する。タッチでは常時表示。指定位置へ追加し、見出し名にフォーカスする。挿入欄を行indexから分離し、編集/階層移動先を維持。保存は自動ソートせず挿入順で送信し、本文順の検査は従来どおり要求する。
- 関連41passed/1skip（3.00秒）とNode DOMで挿入/フォーカス/既存目次保持/編集先/挿入順送信/階層操作等を確認。文書/function/lint/diff検査合格。backend/DB/履歴/原本未変更、再読込で適用、再起動・有料処理なし。実画面目視とPython全体再実行は未実施。

### 2026-10-15: PDF直接表示・文字選択・先読みを実装

- /admin/debug/は同梱PDF.jsで原本PDFを開いたままcanvas+TextLayer表示する。前後3ページの紙面/チャンクを先読みし、canvas各400万pixel上限・資料切替え破棄・旧描画の上書き拒否。原本PDF別タブリンクも追加。画像APIは互換用だけで通常のページ送りでは呼ばない。
- 認証済みGET/HEAD/single Range、同一FDの配信と送信前後変更拒否を実装。Zotero現パス/原本stat/SQLite WAL/manifest世代を最大4資料分保持して軽量照合する。索引時原本fingerprint不一致/inflightは停止し、保存/反映はfresh inspectを維持。PDF差替えは通常次回差分更新で再索引の対象であり即時完了ではない。原本文字層を編集せず、本番校訂・有料処理なし。
- 公式pdfjs-dist 6.4.299の必要資産204件/約7.2MBとlicense/hash/update scriptを同梱。資産情報の正本citation_graph/static/pdfjs/assets.json、実装注意developer/document-review.md、利用手順docs/document-review.md。CSP/worker/font/WASMもsame-originで配信する。
- 全体2,150passed/7skip/5deselected（88.81秒）、9module739文100%到達・coverage悪化なし。関連/文書/function/lint39passed/2skip、fatal Ruff/compileall/src.cli import/diff合格。Node DOMで再利用/文字layer/先読み上限/倍率/旧描画拒否/編集保持/更新時停止を検証。同梱SDK本体でも合成2頁の文字取得と描画を確認（提供Node環境で成功、独立CLIは署名制約）。実ブラウザ目視はbackendなしで未実施。
- 実資料106頁/指定頁6チャンクを確認。初回inspect245.8ms、軽量検証3回平均29.3ms、画面描画の計測ではない。writer未実行を確認してserviceへ反映しGraph/local/public OAuth正常、PDF/SDK未認証401。Herdr w1:t19/w1:p1B・w1:t1A/w1:p1C、証跡data/quality/pdf-review-20261015/。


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
