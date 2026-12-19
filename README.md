# 中文会议语音识别评测 · zh-asr-bench

用两场长录音比较实时字幕和会后转写。共 234.2 分钟，53,114 个参考字符。仓库提供分场结果、通用文本评分工具和三款 CPU 流式模型的本地回放脚本。音频、参考稿、逐句预测、人员名单与模型权重均不随仓库发布。

## 怎样选

- **普通电脑实时字幕**优先试 Zipformer。首字中位数 530 ms，进程峰值 296 MiB。CTC XL 少 59 次编辑，峰值升至 893 MiB。
- **普通电脑会后转写**可试 Qwen3-ASR 0.6B INT8。4 线程处理两场共用 72.3 分钟，进程峰值 3.13 GiB。3 个非全零分段返回空文本，其中一段对半重试后少 47 次编辑。表中保留首次结果。
- **有 T4 的实时字幕**优先试 Qwen3-ASR 1.7B。相同分块下比 0.6B 少 369 次编辑，两者首字中位数相差 8 ms。计时样本少，不宜据此判断稳定速度差异。

## 实测结果

字符错误率 CER 越低越好。A 场 69.5 分钟、13,809 字，B 场 164.7 分钟、39,305 字。合并 CER 按字符数加权。[下载分场编辑次数和合并计数](results.csv)

| 模型 | 硬件与模式 | A 场 | B 场 | 合并 CER | 首字中位数 |
|---|---|---:|---:|---:|---:|
| Zipformer | CPU 在线 | 13.15% | 24.64% | 21.65% | 530 ms |
| Zipformer CTC XL | CPU 在线 | 13.19% | 24.47% | 21.54% | 553 ms |
| Paraformer | CPU 在线 | 14.34% | 25.89% | 22.89% | 612 ms |
| Qwen3-ASR 0.6B INT8 | CPU 分段 | 10.30% | 22.05% | 18.99% | — |
| Qwen3-ASR 0.6B | T4 流式 | 10.67% | 21.35% | 18.57% | 860 ms |
| Qwen3-ASR 1.7B | T4 流式 | 9.86% | 20.69% | **17.88%** | 868 ms |
| Qwen3-ASR 0.6B | T4 分段 | 10.25% | 21.28% | 18.41% | — |
| Qwen3-ASR 1.7B | T4 分段 | 9.70% | 20.55% | **17.73%** | — |
| GLM-ASR-Nano-2512 | T4 分段 | 9.67% | 20.92% | 18.00% | — |

### 怎么测的

1. 使用 16 kHz 单声道音频。参考稿和预测结果做 Unicode NFKC 归一化、转小写、仅保留字母和数字。逐场用 jiwer 4.0.0 对齐，替换、删除和插入次数之和除以参考字符总数。参考稿经过人工整理，可能省略口头语，插入数不能直接解释为幻觉数。
2. CPU 为 i5-13500H。在线识别使用 sherpa-onnx 1.13.6，3 线程，100 ms 供音，启用端点检测。Qwen CPU 分段使用 sherpa-onnx 离线接口。GPU 流式使用每模型一张 T4、FP16、qwen-asr 0.0.6、vLLM 0.14.0，中文、100 ms 供音、1 秒更新，unfixed_chunk_num=2，unfixed_token_num=5。
3. Qwen 全场流式与分段对照沿用同一组 619 个预计算切点，通常在 20 至 26 秒内选低能量处重置。GPU 分段另用 Transformers 适配权重。CPU 在线模型自主检测端点。不同切分与推理引擎会影响排名。
4. 全场加速回放评估准确率。首字另取两场各 5 个短样原速播放，从估计起声点计时。未覆盖真人麦克风、网络、界面渲染或多人插话。两场也用于调参，没有独立留出集。
5. GPU 流式 0.6B 与 1.7B 的处理时间分别为音频时长的 0.343 和 0.355 倍。两款均在 24 个全零块产生文字。跳过整块全零输入后，合并 CER 分别为 18.53% 和 17.83%。上表未过滤静音，未评估低音量语音误删。

### 补充实验

| 实验 | 观察 |
|---|---|
| 实时初稿交给本机 0.6B 逐段重听 | 原速回放共 1,475 秒。两段 CER 分别从 14.76% 升至 17.27%、从 29.71% 升至 29.97%。切段到重听结果的 P95 为 3.84 秒和 8.36 秒 |
| 有声后静音阈值 1.2 → 0.6 秒 | 10 个短样确认中位数从 1.66 秒降到 0.97 秒。另 522 秒样本中分段数从 49 增至 100 |
| 定向姓名提示 | 16 个片段中有 20 次目标提及。Zipformer 热词权重 3.0 的命中从 4 提至 7，Qwen 0.6B 提示从 5 提至 15。样本和目标词已知，无法外推到陌生姓名 |

## 在自己的数据上运行

建议使用 Python 3.12 和独立虚拟环境。文本文件使用 UTF-8 纯正文，不含时间戳或发言人标签。数据和权重放在仓库外。

~~~bash
python -m pip install -r requirements.txt
python -m unittest
python bench.py
python bench.py --pair ../data/ref.txt ../data/hyp.txt
~~~

无参数时从 CSV 复算各模型合并 CER。可重复传入 --pair，每对独立对齐后合并计数。空预测按全删除计，归一化后为空的参考稿会被拒绝。

### 在 CPU 上回放 WAV

~~~bash
python -m pip install sherpa-onnx==1.13.6 numpy==2.4.6
python stream.py zip ../models/zip ../data/input.wav ../data/ref.txt
~~~

输入为 16 kHz、单声道、16 位 PCM WAV。模型文件放在指定目录的顶层。以下为 [sherpa-onnx 模型包](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 名称。

| 参数 | 模型包 |
|---|---|
| zip | sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30 |
| ctc | sherpa-onnx-streaming-zipformer-ctc-zh-xlarge-int8-2025-06-30 |
| para | sherpa-onnx-streaming-paraformer-bilingual-zh-en |

回放脚本仅打印计数、CER 与实时率 RTF。RTF 为处理时间除以音频时长，包含读包与尾部刷新，不含模型加载。脚本不保存转写。GPU 与首字延迟为实验记录，仓库未提供对应执行器，可参考 [Qwen 官方流式示例](https://github.com/QwenLM/Qwen3-ASR/blob/main/examples/example_qwen3_asr_vllm_streaming.py)。公开计数可以复算表格，无法从头复跑私有会议。
