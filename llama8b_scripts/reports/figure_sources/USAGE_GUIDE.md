# 图表使用指南

本指南说明如何使用已创建的图表源码生成可视化图像。

## Mermaid图表使用方法

### 方法1: 在线编辑器（推荐）

1. 访问 [Mermaid Live Editor](https://mermaid.live/)
2. 复制对应的 `.mmd` 文件内容到编辑器
3. 实时预览渲染效果
4. 点击"Export"导出为PNG/SVG

### 方法2: VS Code插件

1. 安装 "Markdown Preview Mermaid Support" 插件
2. 在Markdown文件中插入Mermaid代码块：
```markdown
\`\`\`mermaid
# 粘贴.mmd文件内容
\`\`\`
```
3. 预览Markdown即可看到图表

### 方法3: 命令行工具（批量生成）

使用Mermaid CLI工具批量生成图像：

```bash
# 安装mermaid-cli
npm install -g @mermaid-js/mermaid-cli

# 进入mermaid目录
cd /data/home/zdhs0054/zzhou/MaskLLM/llama8b_scripts/reports/figure_sources/mermaid

# 单个文件转换
mmdc -i fig01_maskllm_architecture.mmd -o ../../figures/fig01_maskllm_architecture.png

# 批量转换（所有.mmd文件）
for file in *.mmd; do
    mmdc -i "$file" -o "../../figures/${file%.mmd}.png" -w 1920 -H 1080
done
```

## Python图表使用方法

### 运行Python脚本生成图表

```bash
# 进入python目录
cd /data/home/zdhs0054/zzhou/MaskLLM/llama8b_scripts/reports/figure_sources/python

# 运行单个脚本
python fig09_scale_temperature_evolution.py
python fig12_perplexity_comparison.py

# 图表会自动保存到 ../figures/ 目录
```

### 在Jupyter Notebook中使用

```python
# 在Jupyter中运行脚本
%run fig09_scale_temperature_evolution.py

# 或者直接执行代码
import matplotlib.pyplot as plt
import numpy as np
# ... (复制脚本内容)
```

## 图表定制指南

### Mermaid图表定制

在 `.mmd` 文件开头可修改主题配置：

```mermaid
%%{init: {'theme':'base', 'themeVariables': {
  'primaryColor':'#f0f0f0',
  'primaryTextColor':'#000',
  'fontSize':'16px'
}}}%%
```

常用配置项：
- `theme`: `default`, `neutral`, `dark`, `forest`, `base`
- `primaryColor`: 主要颜色
- `primaryTextColor`: 文字颜色
- `fontSize`: 字体大小

### Python图表定制

在脚本中修改以下参数：

```python
# 图表尺寸
fig, ax = plt.subplots(figsize=(12, 6))  # 修改宽度和高度

# DPI（分辨率）
plt.savefig(output_path, dpi=300)  # 提高到600以获得更高清晰度

# 字体和样式
plt.rcParams['font.size'] = 14  # 修改字体大小
plt.rcParams['font.family'] = 'Arial'  # 修改字体

# 配色方案
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # 自定义颜色
```

## 批量生成脚本

### 一键生成所有Mermaid图表

创建脚本 `generate_all_mermaid.sh`：

```bash
#!/bin/bash
cd /data/home/zdhs0054/zzhou/MaskLLM/llama8b_scripts/reports/figure_sources/mermaid

mkdir -p ../../figures

for file in *.mmd; do
    filename="${file%.mmd}"
    echo "Generating $filename.png..."
    mmdc -i "$file" -o "../../figures/${filename}.png" \
         -w 1920 -H 1080 -b transparent
done

echo "All Mermaid diagrams generated successfully!"
```

### 一键生成所有Python图表

创建脚本 `generate_all_python.sh`：

```bash
#!/bin/bash
cd /data/home/zdhs0054/zzhou/MaskLLM/llama8b_scripts/reports/figure_sources/python

for file in *.py; do
    echo "Running $file..."
    python "$file"
done

echo "All Python figures generated successfully!"
```

## 图表质量标准

### 分辨率要求
- **学术论文**: DPI ≥ 300
- **网页展示**: DPI = 150-200
- **演示文稿**: 1920×1080 或更高

### 文件格式选择
- **PNG**: 位图，适合包含复杂渐变的图表
- **SVG**: 矢量图，适合线条图、流程图（Mermaid首选）
- **PDF**: 高质量打印

### 文件命名规范
- 使用描述性名称：`fig{编号}_{描述}.{扩展名}`
- 保持小写，使用下划线分隔
- 例如：`fig01_maskllm_architecture.png`

## 在技术报告中引用图表

### Markdown语法

```markdown
![图1: MaskLLM整体技术架构](figures/fig01_maskllm_architecture.png)

*图1: MaskLLM整体技术架构展示了从预稀疏到训练的完整流程*
```

### LaTeX语法

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.8\textwidth]{figures/fig01_maskllm_architecture.png}
  \caption{MaskLLM整体技术架构}
  \label{fig:maskllm_architecture}
\end{figure}
```

## 故障排除

### Mermaid渲染失败
- **问题**: 图表过于复杂，渲染超时
- **解决**: 
  - 简化图表结构
  - 使用在线编辑器逐步调试
  - 检查语法错误

### Python脚本报错
- **问题**: `ModuleNotFoundError: No module named 'matplotlib'`
- **解决**: 
```bash
pip install matplotlib numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 中文显示乱码
- **问题**: 图表中文字符显示为方框
- **解决**: 
```python
# 在脚本开头添加
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
```

## 图表更新维护

1. **修改源文件**: 编辑 `.mmd` 或 `.py` 文件
2. **重新生成**: 运行对应的生成命令
3. **验证输出**: 检查 `figures/` 目录中的新文件
4. **更新文档**: 如有重大改动，更新技术报告中的引用

## 联系方式

如有问题或建议，请联系项目维护者或查阅：
- Mermaid文档: https://mermaid.js.org/
- Matplotlib文档: https://matplotlib.org/

