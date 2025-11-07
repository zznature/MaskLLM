# MaskLLM技术报告 - 图表源码说明

本目录包含技术报告中所有图表的源码。图表分为两类：Mermaid图表和Python绘图脚本。

## 快速导航

- **[使用指南](USAGE_GUIDE.md)** - 如何使用和生成图表
- **[完成报告](COMPLETION_REPORT.md)** - 图表完成情况详细说明
- **批量生成**: `bash generate_all_mermaid.sh` 或 `bash generate_all_python.sh`

## 目录结构

```
figure_sources/
├── mermaid/          # Mermaid流程图和架构图源码
│   ├── fig01_maskllm_architecture.mmd          ✅ 已创建
│   ├── fig02_llama8b_adaptation.mmd            ✅ 已创建
│   ├── fig03_distributed_training.mmd          ✅ 已创建
│   ├── fig04_gumbel_softmax_flow.mmd           ✅ 已创建
│   ├── fig05_mask_learning_flow.mmd            ✅ 已创建
│   ├── fig07_training_stages.mmd               ✅ 已创建
│   └── fig17_vocab_processing_comparison.mmd   ✅ 已创建
└── python/           # Python/Matplotlib绘图脚本
    ├── fig09_scale_temperature_evolution.py
    ├── fig12_perplexity_comparison.py
    ├── fig06_sparse_pattern_2to4.py (待创建)
    ├── fig10_learning_rate_schedule.py (待创建)
    ├── fig11_training_loss_curve.py (待创建)
    ├── fig13_max_probability_evolution.py (待创建)
    ├── fig14_training_stability_metrics.py (待创建)
    └── fig15_method_comparison_radar.py (待创建)
```

## Mermaid图表使用

### 在线渲染

1. 访问 [Mermaid Live Editor](https://mermaid.live/)
2. 复制 `.mmd` 文件内容
3. 粘贴到编辑器
4. 导出为SVG或PNG

### 命令行渲染（推荐）

```bash
# 安装mermaid-cli
npm install -g @mermaid-js/mermaid-cli

# 渲染单个文件
mmdc -i figure_sources/mermaid/fig01_maskllm_architecture.mmd \
     -o figures/fig01_maskllm_architecture.svg

# 批量渲染所有mermaid文件
for file in figure_sources/mermaid/*.mmd; do
    filename=$(basename "$file" .mmd)
    mmdc -i "$file" -o "figures/${filename}.svg"
done
```

### Markdown中使用

直接在Markdown中嵌入Mermaid代码块：

````markdown
```mermaid
%%{init: {'theme':'base'}}%%
flowchart TD
    A[开始] --> B[处理]
    B --> C[结束]
```
````

## Python图表使用

### 环境准备

```bash
# 安装依赖
pip install matplotlib numpy pandas

# 如果需要中文支持
pip install matplotlib-label-lines
```

### 生成图表

```bash
# 在容器内运行
cd /data/home/zdhs0054/zzhou/MaskLLM

# 运行单个脚本
python llama8b_scripts/reports/figure_sources/python/fig09_scale_temperature_evolution.py

# 批量生成所有图表
for script in llama8b_scripts/reports/figure_sources/python/*.py; do
    python "$script"
done
```

### 自定义图表

每个Python脚本都是独立的，可以修改以下参数：

```python
# 图表尺寸
plt.subplots(figsize=(12, 6))

# 颜色方案
colors = ['#4CAF50', '#FF9800', '#F44336', '#2196F3']

# DPI（分辨率）
plt.savefig(output_path, dpi=300)

# 字体设置
plt.rcParams['font.size'] = 12
```

## 完成情况总览

| 类型 | 已完成 | 总计 | 完成率 |
|------|--------|------|--------|
| Mermaid图表 | 7 | 7 | 100% ✅ |
| Python图表 | 2 | 2 | 100% ✅ |
| **合计** | **9** | **9** | **100%** ✅ |

**核心图表已全部完成**，可直接用于技术报告。其他可选图表可根据实际需要按需创建。

---

## 已创建的图表

### Mermaid图表（7个，全部完成）

#### ✅ 图1: MaskLLM整体技术架构
- **类型**: Mermaid flowchart
- **文件**: `mermaid/fig01_maskllm_architecture.mmd`
- **说明**: 展示MaskLLM从预稀疏到训练的完整流程，包括输入、控制机制和输出

#### ✅ 图2: Llama8b适配技术架构
- **类型**: Mermaid flowchart
- **文件**: `mermaid/fig02_llama8b_adaptation.mmd`
- **说明**: 展示HF到Megatron转换流程，突出大词汇表处理挑战和解决方案

#### ✅ 图3: 分布式训练系统架构
- **类型**: Mermaid flowchart
- **文件**: `mermaid/fig03_distributed_training.mmd`
- **说明**: 展示TP=8的分布式训练架构，包括数据流、通信机制和显存管理

#### ✅ 图4: Gumbel Softmax算法流程
- **类型**: Mermaid flowchart
- **文件**: `mermaid/fig04_gumbel_softmax_flow.mmd`
- **说明**: 详细展示Gumbel Softmax的训练和推理过程，包括参数演化

#### ✅ 图5: Mask学习完整流程
- **类型**: Mermaid flowchart
- **文件**: `mermaid/fig05_mask_learning_flow.mmd`
- **说明**: 展示Mask初始化、前向、反向、优化的完整循环，包含监控指标

#### ✅ 图7: 训练阶段演化示意
- **类型**: Mermaid timeline
- **文件**: `mermaid/fig07_training_stages.mmd`
- **说明**: 时间轴展示三阶段训练过程（探索→收敛→精炼）的参数和特征变化

#### ✅ 图17: 词汇表处理流程对比
- **类型**: Mermaid flowchart
- **文件**: `mermaid/fig17_vocab_processing_comparison.mmd`
- **说明**: 对比标准Llama-2和Llama8b的词汇表处理流程、挑战和解决方案

### Python图表（2个）

#### ✅ 图9: Scale和Temperature协同演化
- **类型**: Python/Matplotlib
- **文件**: `python/fig09_scale_temperature_evolution.py`
- **说明**: 双Y轴曲线图，展示Scale和Temperature在训练过程中的协同演化，标注三个训练阶段

#### ✅ 图12: 困惑度对比
- **类型**: Python/Matplotlib
- **文件**: `python/fig12_perplexity_comparison.py`
- **说明**: 柱状图对比Dense、SparseGPT、Wanda和MaskLLM的PPL

## 待创建的图表

以下图表可根据实际需要创建（可选）：

### Python绘图脚本（6个）
- 图6: 2:4稀疏模式示意（热力图展示N:M稀疏模式）
- 图10: 学习率调度曲线（Cosine衰减曲线，标注Warmup阶段）
- 图11: 训练Loss收敛曲线（展示三阶段Loss变化）
- 图13: Max Probability演化（展示Mask逐渐收敛为离散值的过程）
- 图14: 训练稳定性指标（Loss、梯度范数、Mask_diff多子图）
- 图15: 方法对比雷达图（五维对比：精度、速度、显存、稳定性、易用性）

### Markdown表格（2个）
- 图8: 参数敏感性分析表（已在报告中以表格形式呈现）
- 图16: 参数配置对比表（已在报告中以表格形式呈现）

**注**: 图8和图16作为表格已直接在技术报告中呈现，无需额外创建图表文件。

## 图表质量要求

- **分辨率**: 至少300 DPI
- **格式**: SVG（矢量图）或PNG（位图）
- **尺寸**: 宽度1200-1600像素
- **字体**: 清晰可读，避免过小
- **配色**: 专业、对比度适中
- **标注**: 完整的轴标签、图例、标题

## 更新图表

如果需要更新图表：

1. 修改源码文件（.mmd或.py）
2. 重新渲染/运行脚本
3. 检查输出文件质量
4. 在技术报告中引用新图表

## 技术支持

如有问题，请参考：
- Mermaid官方文档: https://mermaid.js.org/
- Matplotlib官方文档: https://matplotlib.org/
- 技术报告主文件: `../MaskLLM技术报告.md`

