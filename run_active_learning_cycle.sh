#!/bin/bash

# ======================================================================
# run_active_learning_cycle.sh (v8 - Visualization of structure selection)
#
# アクティブラーニングのサイクルを完全に自動で実行する統括スクリプト。
# ======================================================================

# --- 安全設定 ---
set -euo pipefail

# --- 実行ロジック (パス設定のため、設定セクションより先に定義) ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)


# --- 設定セクション (ここを編集してください) ---

# --- フェーズ1：アンサンブル学習の設定 ---
N_ENSEMBLES=2
CHECKPOINT_DIR="${SCRIPT_DIR}/chkpt/my_ensemble_run_auto"

# --- フェーズ2：動的サンプリング (HDNNP-MD) の設定 ---
OUTPUT_DIR="${SCRIPT_DIR}/active_learning_samples_auto"
SELECTED_POSCAR_DIR="${OUTPUT_DIR}/selected_poscar"
# ▼▼▼【新規追加】選択プロセス分析用のディレクトリ▼▼▼
SELECTION_ANALYSIS_DIR="${OUTPUT_DIR}/selection_analysis"
MD_STEPS=10
TEMPERATURE=500
UNCERTAINTY_THRESHOLD=0.15
SAVE_INTERVAL=1

# --- フェーズ5：構造選択の設定 ---
SELECTION_PERCENTAGE=5.0 


# --- 実行ロジック (この下は変更不要) ---

mkdir -p "${CHECKPOINT_DIR}"
LOG_FILE="${CHECKPOINT_DIR}/active_learning_cycle.log"

{
    echo "========================================================================"
    echo "完全自動アクティブラーニングサイクルを開始します"
    echo "全体のログは ${LOG_FILE} に保存されます"
    echo "========================================================================"

    # ... (フェーズ1〜4は変更なし) ...
    echo ""
    echo "--- [フェーズ1/5] アンサンブルモデルの学習を開始します ---"
    python "${SCRIPT_DIR}/scripts/run_train.py" \
        --n-ensembles "${N_ENSEMBLES}" \
        --CHECKPOINT_DIR "${CHECKPOINT_DIR}"
    if [ $? -ne 0 ]; then echo "!!! 学習中にエラーが発生しました。"; exit 1; fi
    echo "--- アンサンブルモデルの学習が完了しました。---"

    echo ""
    echo "--- [フェーズ2/5] テストデータで推論を実行し、外挿を検知します ---"
    python "${SCRIPT_DIR}/scripts/run_infer.py" \
        --CHECKPOINT_DIR "${CHECKPOINT_DIR}"
    if [ $? -ne 0 ]; then echo "!!! 推論中にエラーが発生しました。"; exit 1; fi
    echo "--- 推論と外挿検知が完了しました。---"

    echo ""
    echo "--- [フェーズ3/5] MDの初期構造を自動選択します ---"
    EXTRAPOLATION_SUMMARY="${CHECKPOINT_DIR}/extrapolation_summary.json"
    if [ ! -f "${EXTRAPOLATION_SUMMARY}" ]; then
        echo "!!! エラー: extrapolation_summary.json が見つかりません。"
        exit 1
    fi
    MOST_EXTRAPOLATED_FILE=$(jq -r '.most_extrapolated_file' "${EXTRAPOLATION_SUMMARY}")
    if [ -z "${MOST_EXTRAPOLATED_FILE}" ] || [ "${MOST_EXTRAPOLATED_FILE}" == "null" ]; then
        echo "!!! 警告: 外挿が検知された構造がありませんでした。アクティブサンプリングをスキップします。"
        exit 0
    fi
    PROCESSED_DIR=$(jq -r '.PROCESSED_DATA_DIR' "${CHECKPOINT_DIR}/config_used.json")
    INITIAL_NPZ_PATH="${PROCESSED_DIR}/${MOST_EXTRAPOLATED_FILE}"
    INITIAL_POSCAR_PATH="${CHECKPOINT_DIR}/initial_md_structure.poscar"
    echo "最も外挿が多かった構造: ${MOST_EXTRAPOLATED_FILE}"
    echo ".npzファイルをPOSCARに変換します..."
    python "${SCRIPT_DIR}/scripts/npz_to_poscar.py" \
        --npz-path "${INITIAL_NPZ_PATH}" \
        --output-path "${INITIAL_POSCAR_PATH}"
    if [ $? -ne 0 ]; then echo "!!! .npzからPOSCARへの変換に失敗しました。"; exit 1; fi
    echo "POSCARへの変換が完了しました: ${INITIAL_POSCAR_PATH}"

    echo ""
    echo "--- [フェーズ4/5] 動的サンプリング (HDNNP-MD) を開始します ---"
    MODEL_PATHS=()
    for model_file in "${CHECKPOINT_DIR}"/model_*.pt; do
        [ -e "$model_file" ] && MODEL_PATHS+=("$model_file")
    done
    if [ -d "${OUTPUT_DIR}" ]; then
        echo "既存のサンプリングディレクトリをクリーンアップします: ${OUTPUT_DIR}"
        rm -rf "${OUTPUT_DIR:?}"/*
    fi
    python "${SCRIPT_DIR}/scripts/run_active_sampling.py" \
        --models "${MODEL_PATHS[@]}" \
        --initial-structure "${INITIAL_POSCAR_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
        --md-steps "${MD_STEPS}" \
        --temperature "${TEMPERATURE}" \
        --uncertainty-threshold "${UNCERTAINTY_THRESHOLD}" \
        --save-interval "${SAVE_INTERVAL}"
    if [ $? -ne 0 ]; then echo "!!! 動的サンプリング中にエラーが発生しました。"; exit 1; fi
    echo "--- 動的サンプリングが正常に完了しました。---"

    # --- フェーズ5: 新規構造の選択 ---
    echo ""
    echo "--- [フェーズ5/5] 新規構造の選択と可視化 ---"
    
    # ▼▼▼【修正点】--plot-output-path引数を追加▼▼▼
    SELECTED_FILES_LIST=$(python "${SCRIPT_DIR}/scripts/select_new_structures.py" \
        --sampling-dir "${OUTPUT_DIR}" \
        --checkpoint-dir "${CHECKPOINT_DIR}" \
        --selection-percentage "${SELECTION_PERCENTAGE}" \
        --selected-poscar-dir "${SELECTED_POSCAR_DIR}" \
        --plot-output-path "${SELECTION_ANALYSIS_DIR}/selection_pca_plot.png")
        
    if [ $? -ne 0 ]; then echo "!!! 構造選択中にエラーが発生しました。"; exit 1; fi

    if [ -z "${SELECTED_FILES_LIST}" ]; then
        echo "--- 選択された新規構造はありませんでした。サイクルを終了します。 ---"
    else
        echo "--- 以下の構造が選択されました ---"
        echo "${SELECTED_FILES_LIST}"
        echo "------------------------------------------------------------"
        echo "選択されたPOSCARは ${SELECTED_POSCAR_DIR} に保存されました。"
        echo "選択プロセスのプロットは ${SELECTION_ANALYSIS_DIR} に保存されました。"
        echo "splits.jsonの自動更新は行いません。"
    fi

    echo ""
    echo "========================================================================"
    echo "アクティブラーニングサイクルが全て完了しました。"
    echo "========================================================================"

} 2>&1 | tee "${LOG_FILE}"