#!/bin/bash

# 批量生成所有Mermaid图表
# 使用方法: bash generate_all_mermaid.sh

echo "=========================================="
echo "批量生成Mermaid图表"
echo "=========================================="

# 检查是否安装了mermaid-cli
if ! command -v mmdc &> /dev/null; then
    echo "错误: 未检测到 mermaid-cli (mmdc 命令)"
    echo "请先安装: npm install -g @mermaid-js/mermaid-cli"
    echo ""
    echo "或者使用在线编辑器: https://mermaid.live/"
    exit 1
fi

# 进入mermaid目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/mermaid" || exit 1

# 创建输出目录
OUTPUT_DIR="../../figures"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "开始生成图表..."
echo "输出目录: $OUTPUT_DIR"
echo ""

# 统计
total_files=$(ls -1 *.mmd 2>/dev/null | wc -l)
success_count=0
fail_count=0

# 遍历所有.mmd文件
for file in *.mmd; do
    if [ ! -f "$file" ]; then
        echo "警告: 未找到 .mmd 文件"
        continue
    fi
    
    filename="${file%.mmd}"
    output_file="$OUTPUT_DIR/${filename}.png"
    
    echo "[$((success_count + fail_count + 1))/$total_files] 正在生成: $filename.png"
    
    # 执行转换，设置高分辨率和透明背景
    if mmdc -i "$file" -o "$output_file" \
             -w 1920 -H 1080 \
             -b transparent \
             -s 2 \
             --pdfFit 2>&1 | grep -v "Warning"; then
        ((success_count++))
        echo "  ✓ 成功: $output_file"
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
echo "总计: $total_files 个文件"
echo "成功: $success_count 个"
echo "失败: $fail_count 个"
echo ""
echo "输出目录: $OUTPUT_DIR"
echo ""

if [ $success_count -gt 0 ]; then
    echo "生成的图表列表:"
    ls -lh "$OUTPUT_DIR"/*.png 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
fi

echo ""
echo "=========================================="

