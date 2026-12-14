# 一致性引导的自适应投机扩散采样

## 论文与结果

解压后在本目录运行命令。论文入口为 report.tex，实验部分在 results.tex，统计表及图片已包含。Windows 下安装带 ctex 的 XeLaTeX 与中文字体即可编译，无需模型或 GPU。

```powershell
xelatex -halt-on-error report.tex
xelatex -halt-on-error report.tex
```

CGASD/expanded 中每个编号对应同一提示词和初始噪声。00 至 99 对应种子 173100 至 173199。PNG 为原图，JSON 为运行记录与逐窗口决策。stats 子目录含以下数据。

| 文件 | 内容 |
|---|---|
| expanded_summary.csv | 九种配置均值、加速比与最大显存 |
| expanded_runs.csv | 900 条配对输入、计时和评分 |
| pairs.csv | 时间、CLIP、LPIPS、SSIM 和 BRISQUE 的配对比较 |
| metric_pairs.csv | PickScore、DINOv2、BRISQUE 和逐图显存峰值的配对比较 |
| sensitivity.csv | 每次剔除一个主体或风格后的 LPIPS 均值差 |

表内 E 为 CG-ASD，fast 和 safe 分别取风险倍率 0.75 和 1.25。matched 为逐图等预算固定网格。dpm18、uni18 和 heun19 分别为 DPM-Solver++ 2M、UniPC 和 EDM 风格 Heun。配对差值均以 a 减 b 计算，lo 和 hi 为描述性 95% t 区间。peak_MiB 在汇总表中取均值，max_MiB 取最大值。PSNR 对参考图自身为无穷大，CSV 中留空。pick 为 softmax 前的偏好模型分数，dino 为与同种子 DDIM 30 的 CLS 余弦相似度。

## 数据复核

Python 3.11，依赖见 requirements.txt。复核现有结果时，robust.py 只需标准库。analyze.py 需要 NumPy、SciPy、Matplotlib、Pillow 和微软雅黑字体。脚本重新生成图表，正文中的统计解读需在更换数据后复核。

```powershell
python robust.py
python analyze.py
```

## 重跑实验

使用独立副本重跑以保留原始记录。以下命令在 PowerShell 中执行。测试环境为 RTX 5060，PyTorch 2.8.0+cu128。模型权重不随包发布。fetch.py 下载 SD 1.5、CLIP 并校验哈希。fetch_metrics.py 下载 DINOv2、PickScore 与预处理配置。首次评测还需要下载 SqueezeNet 与 BRISQUE 权重。已有 SD、CLIP 时可将 INPUT_DIR 设为它们共同的父目录，跳过 fetch.py。

```powershell
python -m pip install -r requirements.txt
python fetch.py
python fetch_metrics.py
Rename-Item -LiteralPath CGASD/expanded -NewName archived
$methods='ddim30','ddim18','dpm18','uni18','heun19','E','matched','fast','safe'
python CGASD/bench.py 100 @methods
python CGASD/score.py 100 @methods
python metrics.py
python robust.py
python analyze.py
```

仅重评原图时跳过 Rename-Item 与 bench.py。bench.py 在运行中断后可继续生成缺失的图像。score.py 使用 DDIM 30 作为第一列参考，metrics.py 单独在生成后运行，评分耗时不计入推理时间。

## 实现与限制

CGASD/guided.py 实现式 (5) 至 (9)。日志中 noise、clean 尚未除以开发尺度和间距平方根。位置 28 不再选择跨度。CGASD/budgets.json 保存先前一轮自适应轨迹的逐图预算，固定网格只读取次数。若换设备导致本轮 E 的调用次数变化，应据新日志重建预算并重新运行 matched，再检查匹配关系。robust.py 和 analyze.py 均校验逐图预算。

CGASD/cases.py 定义测试组合，CGASD/heun.py 和 text2image.py 实现求解器，UniPC 在 CGASD/bench.py 中调用。全部生成和评测均使用本地模型。每个主体与风格组合只取一个种子，结论仅适用于本组输入与配置。
