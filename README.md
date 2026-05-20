# HF generate × torch.export Wrapper

把 `torch.export` 出的 Qwen3 静态图透明包装到 HuggingFace `generate()` 接口的最小实现。

📄 **[在线报告](https://zaxliu.github.io/hf-generate-export-wrapper/)** — 含架构图、四轮实现讲解、对比表、可下载代码

## 文件

- `index.html` — 完整技术分析报告（含 SVG 数据流图、代码片段、Hypothesis 标注）
- `qwen3_0_6b_infer.py` — 完整可运行的 PoC 实现

## 快速运行

```bash
pip install torch transformers
python qwen3_0_6b_infer.py --random-weights --export \
    --device cpu --dtype float32 \
    --max-new-tokens 16 --max-cache-len 128 --temperature 0
```

期望输出最后一行：`Token ids match: True`

## 核心思路

只替换 `model.model` (text model)，不替换 `Qwen3ForCausalLM`：

```
generate() → ForCausalLM.forward → [被替换的 text model]
                                        ↓
                              ExportedTextModelWrapper
                                        ↓
                       按 q_length dispatch prefill / decode 桶
                                        ↓
                              torch.export 出的图模块
```

完整实现细节见在线报告。

## License

MIT
