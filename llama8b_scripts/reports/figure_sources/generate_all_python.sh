#!/bin/bash

# 批量运行所有Python图表脚本
# 使用方法: bash generate_all_python.sh

echo "=========================================="
echo "批量生成Python图表"
echo "=========================================="

# 检查Python和必要的包
if ! command -v python &> /dev/null && ! command -v python3 &> /dev/null; then
    echo "错误: 未检测到 Python"
    exit 1
fi

# 使用python3或python
PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

echo "使用Python: $PYTHON_CMD ($($PYTHON_CMD --version))"

# 检查必要的包
echo ""
echo "检查依赖包..."
if ! $PYTHON_CMD -c "import matplotlib, numpy" 2>/dev/null; then
    echo "警告: 缺少必要的包 (matplotlib, numpy)"
    echo "尝试安装: pip install matplotlib numpy"
    echo ""
    read -p "是否现在安装? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pip install matplotlib numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
    else
        echo "取消安装，退出"
        exit 1
    fi
fi

# 进入python目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/python" || exit 1

# 创建输出目录
OUTPUT_DIR="../../figures"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "开始生成图表..."
echo "输出目录: $OUTPUT_DIR"
echo ""

# 统计
total_files=$(ls -1 *.py 2>/dev/null | wc -l)
success_count=0
fail_count=0

# 遍历所有.py文件
for file in *.py; do
    if [ ! -f "$file" ]; then
        echo "警告: 未找到 .py 文件"
        continue
    fi
    
    echo "[$((success_count + fail_count + 1))/$total_files] 正在运行: $file"
    
    # 执行Python脚本
    if $PYTHON_CMD "$file" 2>&1; then
        ((success_count++))
        echo "  ✓ 成功: $file"
    else
        ((fail_count++))
        echo "  ✗ 失败: $file"
    fi
    echo ""
done

# 输出统计信息
echo "=========================================="
echo "生成完成！"
echo "=========================================="
echo "总计: $total_files 个脚本"
echo "成功: $success_count 个"
echo "失败: $fail_count 个"
echo ""
echo "输出目录: $OUTPUT_DIR"
echo ""

if [ $success_count -gt 0 ]; then
    echo "生成的图表列表:"
    ls -lh "$OUTPUT_DIR"/*.png 2>/dev/null | grep -E "fig[0-9]+.*\.png" | awk '{print "  " $9 " (" $5 ")"}'
fi

echo ""
echo "=========================================="

