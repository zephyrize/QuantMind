#!/usr/bin/env bash
# Source from macOS scripts, including non-interactive shells without conda init.
if ! command -v conda >/dev/null; then
    echo '未找到 Conda，请先安装 Conda 并配置 quant 环境。' >&2
    return 1
fi
conda_base=$(conda info --base) || return 1
source "$conda_base/etc/profile.d/conda.sh" || return 1
conda activate quant || return 1
if [[ ! -x "$CONDA_PREFIX/bin/python" ]]; then
    echo 'Conda quant 环境缺少 Python，请先在该环境中安装 Python 3.12。' >&2
    return 1
fi
# An inherited venv can still precede Conda on PATH after activation.
unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTHONHOME
export PATH="$CONDA_PREFIX/bin:$PATH" PYTHONNOUSERSITE=1
