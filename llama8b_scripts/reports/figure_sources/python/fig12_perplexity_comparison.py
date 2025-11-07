"""
图12: 困惑度对比柱状图
对比Dense、SparseGPT、Wanda和MaskLLM方法的WikiText-2困惑度
"""

import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 数据
methods = ['Dense\nLlama8b', 'SparseGPT\n(Prior)', 'Wanda\n(Prior)', 'MaskLLM\n(训练后)']
ppl_values = [5.8, 8.01, 12.74, 7.5]  # WikiText-2 PPL
colors = ['#4CAF50', '#FF9800', '#F44336', '#2196F3']  # 绿、橙、红、蓝
sparsity = ['0%', '50%', '50%', '50%']

# 创建图表
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制柱状图
bars = ax.bar(methods, ppl_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

# 添加数值标签
for i, (bar, ppl, sparse) in enumerate(zip(bars, ppl_values, sparsity)):
    height = bar.get_height()
    
    # PPL值标签
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
            f'{ppl:.2f}',
            ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    # 稀疏率标签
    ax.text(bar.get_x() + bar.get_width()/2., height/2,
            f'稀疏率: {sparse}',
            ha='center', va='center', fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 相对Dense的百分比
    if i > 0:  # 跳过Dense
        relative = (ppl / ppl_values[0] - 1) * 100
        ax.text(bar.get_x() + bar.get_width()/2., 0.5,
                f'+{relative:.0f}%',
                ha='center', va='bottom', fontsize=9, 
                color='red' if relative > 50 else 'orange', fontweight='bold')

# 添加基准线
ax.axhline(y=ppl_values[0], color='green', linestyle='--', linewidth=1.5, 
           alpha=0.6, label='Dense基准')

# 设置标签和标题
ax.set_ylabel('Perplexity (WikiText-2)', fontsize=12, fontweight='bold')
ax.set_title('Llama8b稀疏化方法困惑度对比\n(数值越低越好)', 
             fontsize=14, fontweight='bold', pad=20)

# 设置y轴范围
ax.set_ylim(0, 15)

# 添加网格
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

# 添加图例
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor='#4CAF50', alpha=0.8, edgecolor='black', label='Dense (基线)'),
    plt.Rectangle((0,0),1,1, facecolor='#FF9800', alpha=0.8, edgecolor='black', label='One-shot剪枝'),
    plt.Rectangle((0,0),1,1, facecolor='#2196F3', alpha=0.8, edgecolor='black', label='MaskLLM (本文)'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=10, framealpha=0.9)

# 添加注释
ax.text(0.02, 0.98, 
        '注: 所有稀疏模型均为2:4结构化稀疏 (50%稀疏率)\n'
        'MaskLLM在SparseGPT基础上训练2000步 (~2B tokens)',
        transform=ax.transAxes, fontsize=9,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 调整布局
plt.tight_layout()

# 保存图表
output_path = 'llama8b_scripts/reports/figures/fig12_perplexity_comparison.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"图表已保存到: {output_path}")

# 显示图表
plt.show()

# 打印对比统计
print("\n=== 困惑度对比统计 ===")
print(f"{'方法':<15} {'PPL':>8} {'相对Dense':>12} {'稀疏率':>8}")
print("-" * 50)
for method, ppl, sparse in zip(methods, ppl_values, sparsity):
    method_clean = method.replace('\n', ' ')
    relative = (ppl / ppl_values[0] - 1) * 100
    print(f"{method_clean:<15} {ppl:>8.2f} {relative:>11.1f}% {sparse:>8}")

print("\n关键结论:")
print(f"  • MaskLLM相比SparseGPT提升: {(1 - ppl_values[3]/ppl_values[1])*100:.1f}%")
print(f"  • MaskLLM相比Wanda提升: {(1 - ppl_values[3]/ppl_values[2])*100:.1f}%")
print(f"  • MaskLLM相比Dense降级: {(ppl_values[3]/ppl_values[0] - 1)*100:.1f}%")

