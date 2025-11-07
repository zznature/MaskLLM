"""
图9: Scale和Temperature协同演化图
展示训练过程中Scale和Temperature参数的变化趋势
"""

import matplotlib.pyplot as plt
import numpy as np

# 训练参数
max_steps = 2000
scale_start, scale_end = 100, 500
temp_start, temp_end = 4.0, 0.05

# 生成训练步数
steps = np.arange(0, max_steps + 1, 10)

# 计算Scale (线性增长)
scale = scale_start + (scale_end - scale_start) * (steps / max_steps)

# 计算Temperature (指数衰减)
temp = temp_start * (temp_end / temp_start) ** (steps / max_steps)

# 计算有效温度
effective_temp = temp / scale

# 创建图表
fig, ax1 = plt.subplots(figsize=(12, 6))

# 绘制Scale曲线 (左y轴)
color_scale = 'tab:blue'
ax1.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
ax1.set_ylabel('Scale Multiplier', color=color_scale, fontsize=12, fontweight='bold')
line1 = ax1.plot(steps, scale, color=color_scale, linewidth=2.5, label='Scale')
ax1.tick_params(axis='y', labelcolor=color_scale)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlim(0, max_steps)
ax1.set_ylim(50, 550)

# 创建右y轴绘制Temperature
ax2 = ax1.twinx()
color_temp = 'tab:red'
ax2.set_ylabel('Temperature', color=color_temp, fontsize=12, fontweight='bold')
line2 = ax2.plot(steps, temp, color=color_temp, linewidth=2.5, label='Temperature')
ax2.tick_params(axis='y', labelcolor=color_temp)
ax2.set_ylim(-0.2, 4.5)

# 添加阶段分割线
ax1.axvline(x=500, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
ax1.axvline(x=1500, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)

# 添加阶段标注
ax1.text(250, 520, 'Exploration', ha='center', fontsize=11, 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
ax1.text(1000, 520, 'Convergence', ha='center', fontsize=11,
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
ax1.text(1750, 520, 'Refinement', ha='center', fontsize=11,
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# 标注关键点
key_points = [0, 500, 1000, 1500, 2000]
for step in key_points:
    idx = step // 10
    if idx < len(steps):
        s = scale[idx]
        t = temp[idx]
        # Scale标注
        ax1.plot(step, s, 'o', color=color_scale, markersize=8, zorder=5)
        ax1.annotate(f'{s:.0f}', xy=(step, s), xytext=(step, s+30),
                    fontsize=9, ha='center', color=color_scale, fontweight='bold')
        # Temperature标注
        ax2.plot(step, t, 's', color=color_temp, markersize=8, zorder=5)
        ax2.annotate(f'{t:.2f}', xy=(step, t), xytext=(step, t+0.3),
                    fontsize=9, ha='center', color=color_temp, fontweight='bold')

# 合并图例
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='center left', fontsize=11, framealpha=0.9)

# 添加标题
plt.title('Scale and Temperature Co-evolution\n(Progressive Hardening Strategy)', 
          fontsize=14, fontweight='bold', pad=20)

# 调整布局
plt.tight_layout()

# 保存图表
output_path = 'llama8b_scripts/reports/figures/fig09_scale_temperature_evolution.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Figure saved to: {output_path}")

# 显示图表
plt.show()

# 打印统计信息
print("\n=== Parameter Evolution Statistics ===")
print(f"Scale: {scale_start} -> {scale_end} (increase {scale_end-scale_start})")
print(f"Temperature: {temp_start} -> {temp_end} (decay {(1-temp_end/temp_start)*100:.1f}%)")
print(f"Effective Temp: {effective_temp[0]:.4f} -> {effective_temp[-1]:.6f} (decay {(1-effective_temp[-1]/effective_temp[0])*100:.2f}%)")

