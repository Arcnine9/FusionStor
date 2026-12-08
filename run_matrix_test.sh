#!/bin/bash
# FusionStor 离线迁移批量测试脚本
# 测试完成后自动将结果同步到 OnlineTrainer 的 Git 远程库
#
# 覆盖 InceptionV3 / ResNet152 的多组 batch/height/width/policy，
# 并尽量覆盖三类场景：
#   1. 自然峰值 < 54GB，不需要迁移
#   2. 原始峰值 > 54GB，通过释放/复用即可压到 54GB 以下（AscendHook events=0）
#   3. 原始峰值 > 54GB，必须触发迁移事件才能接近 54GB

set -e

# --------------------------- 环境设置 ---------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# 昇腾 CANN 环境
if [ -f /home/user8/Ascend/ascend-toolkit/set_env.sh ]; then
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
else
    echo "[ERROR] CANN set_env.sh not found"
    exit 1
fi

# npu-nvme 库路径（如不需要真实 NVMe 后端可注释）
export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:${LD_LIBRARY_PATH}
export PYTHONPATH=${SCRIPT_DIR}/OnlineTrainer:${PYTHONPATH}

# 统一使用系统 Python（torch/torch_npu 实际安装路径）
PYTHON=/usr/bin/python

# 检查 gpg 是否已编译
if [ ! -x "${SCRIPT_DIR}/OfflineReducer/src/gpg" ]; then
    echo "[ERROR] gpg not found. Please run 'make' in OfflineReducer/src first."
    exit 1
fi

# --------------------------- Git 同步配置 ---------------------------
# OnlineTrainer 是关联的 Git 仓库，测试结果会复制到该目录后提交推送
ONLINE_TRAINER_DIR="${SCRIPT_DIR}/OnlineTrainer"
GIT_REMOTE="origin"
# 每次测试使用独立时间戳分支，避免多次运行冲突
GIT_BRANCH="test_result_$(date +%Y%m%d_%H%M%S)"
GIT_USER_NAME="Kimi Code Auto Sync"
GIT_USER_EMAIL="kimi-code@example.com"

# --------------------------- 输出目录 ---------------------------
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${SCRIPT_DIR}/test_results_matrix_${TIMESTAMP}"
mkdir -p "${OUTPUT_DIR}"

# 复制到 OnlineTrainer 里的目标目录名
RESULT_DIR_NAME="$(basename "${OUTPUT_DIR}")"

# --------------------------- Git 同步函数 ---------------------------
sync_to_git() {
    local src_dir="$1"
    local dst_name="$2"

    if [ ! -d "${ONLINE_TRAINER_DIR}/.git" ]; then
        echo "[WARN] ${ONLINE_TRAINER_DIR} is not a git repo, skip git sync"
        return 1
    fi

    echo ""
    echo "============================================================"
    echo "Git sync: ${dst_name} -> branch ${GIT_BRANCH}"
    echo "============================================================"

    # 确保 SSH 配置可用（使用之前创建的 Gitee 部署密钥）
    if [ -f "${HOME}/.ssh/gitee_kimi_deploy" ]; then
        mkdir -p "${HOME}/.ssh"
        if ! grep -q "Host gitee.com" "${HOME}/.ssh/config" 2>/dev/null; then
            cat >> "${HOME}/.ssh/config" <<EOF
Host gitee.com
    HostName gitee.com
    User git
    IdentityFile ~/.ssh/gitee_kimi_deploy
    IdentitiesOnly yes
EOF
            chmod 600 "${HOME}/.ssh/config"
        fi
        if [ ! -f "${HOME}/.ssh/known_hosts" ] || ! grep -q "gitee.com" "${HOME}/.ssh/known_hosts" 2>/dev/null; then
            ssh-keyscan gitee.com >> "${HOME}/.ssh/known_hosts" 2>/dev/null
        fi
    fi

    cp -r "${src_dir}" "${ONLINE_TRAINER_DIR}/${dst_name}"

    cd "${ONLINE_TRAINER_DIR}"
    git config user.name "${GIT_USER_NAME}"
    git config user.email "${GIT_USER_EMAIL}"

    # 切到目标分支（如不存在则新建）
    git checkout -b "${GIT_BRANCH}"

    git add "${dst_name}"
    git commit -m "Add offline migration matrix test results ${dst_name}"

    # 确保远程是 SSH 地址，避免 HTTPS 交互式认证
    local current_url
    current_url=$(git remote get-url "${GIT_REMOTE}" 2>/dev/null || true)
    if [[ "${current_url}" == https://gitee.com/* ]]; then
        local repo_path
        repo_path="${current_url#https://gitee.com/}"
        git remote set-url "${GIT_REMOTE}" "git@gitee.com:${repo_path}"
    fi

    git push "${GIT_REMOTE}" "${GIT_BRANCH}"

    echo "[Git sync OK] pushed to ${GIT_BRANCH}"
    cd "${SCRIPT_DIR}"
}

echo "============================================================"
echo "FusionStor Offline Migration Matrix Test"
echo "Output: ${OUTPUT_DIR}"
echo "Git branch: ${GIT_BRANCH}"
echo "============================================================"

# --------------------------- 参数矩阵 ---------------------------
# 目标显存阈值：实际 64GB 显卡，预留 10GB 损耗后按 54GB 评估
TARGET_GB=54

# InceptionV3：batch 64/128/256/384/512 × 299/320/384（按 zip 组合）
#   - 小 batch（64/128）+ 299：自然峰值 < 54GB，不触发迁移
#   - 中 batch（256）+ 384：需要 reduction，AscendHook 可能通过释放复用完成（events=0）
#   - 大 batch（512）+ 299/320/384：必须触发迁移事件才能接近 54GB
${PYTHON} test_offline_migration.py \
    --models InceptionV3 \
    --batch-sizes 64 128 256 384 512 \
    --input-heights 299 320 384 \
    --input-widths 299 320 384 \
    --policies AscendHook UNLIMITED \
    --gpu-memory-gb ${TARGET_GB} \
    --output-dir "${OUTPUT_DIR}" \
    --pre-profiling-runs 1 \
    --pre-profiling-warmup 1

# ResNet152：batch 64/128/256/384/512 × 224/299/320/384（按 zip 组合）
#   - 224 默认分辨率，64/128/256 batch 覆盖自然容纳到需要 reduction 的区间
#   - 299/320/384 提高分辨率，更容易触发迁移事件
${PYTHON} test_offline_migration.py \
    --models ResNet152 \
    --batch-sizes 64 128 256 384 512 \
    --input-heights 224 299 320 384 \
    --input-widths 224 299 320 384 \
    --policies AscendHook UNLIMITED \
    --gpu-memory-gb ${TARGET_GB} \
    --output-dir "${OUTPUT_DIR}" \
    --pre-profiling-runs 1 \
    --pre-profiling-warmup 1

# --------------------------- 结果汇总 ---------------------------
echo ""
echo "============================================================"
echo "Test completed"
echo "============================================================"

# 合并两个模型的 summary 到一个总表
# test_offline_migration.py 现在会把同一 output_dir 的结果追加到根目录 summary.csv，
# 因此直接读取根目录 summary 生成 summary_combined.csv；
# 若旧版按模型目录输出，则兼容读取。
${PYTHON} - <<PY
import csv
from pathlib import Path

root = Path("${OUTPUT_DIR}")
out_csv = root / "summary_combined.csv"
rows = []

# 新版：根目录 summary.csv 已包含所有模型
root_csv = root / "summary.csv"
if root_csv.exists():
    with open(root_csv) as f:
        rows = list(csv.DictReader(f))

# 兼容旧版：按模型子目录读取
if not rows:
    for sub in ["InceptionV3", "ResNet152"]:
        p = root / sub / "summary.csv"
        if p.exists():
            with open(p) as f:
                rows.extend(list(csv.DictReader(f)))

if rows:
    keys = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Combined summary] {out_csv}")
PY

echo ""
echo "查看汇总："
echo "  cat ${OUTPUT_DIR}/summary_combined.csv"
echo ""
echo "关键列说明："
echo "  baseline_peak_gb  : mem_estimate 中 Hill mem（无迁移、仅 prealloc/pre-dealloc 的峰值）"
echo "  migrated_peak_gb  : mem_estimate 中 First-time Offloading 后 HookID 峰值（有迁移）"
echo "  peak_reduction_gb : baseline_peak_gb - migrated_peak_gb"
echo "  total_events      : prefetch.config 中的迁移事件数"
echo ""

# --------------------------- 自动同步到 Git ---------------------------
# 仅在测试成功完成时执行
sync_to_git "${OUTPUT_DIR}" "${RESULT_DIR_NAME}"

echo ""
echo "============================================================"
echo "All done: results saved at ${OUTPUT_DIR}"
echo "Git branch: ${GIT_BRANCH}"
echo "============================================================"
