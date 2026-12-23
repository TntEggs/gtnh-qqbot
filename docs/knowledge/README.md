# 本地知识文档

该目录保存需要随仓库维护、供本地检索和训练使用的 GTNH Markdown：

- `gtnh_power_generation_by_stage.md`：各阶段发电路线与机制。
- `GTNH_2.9.0_星门规则_基地建设门规.md`：2.9.0 星门规则下的基地建设边界。

这些文件是运行时静态知识和数据构建脚本的输入。修改后应同步检查：

- `src/base_advisor/runtime.py`
- `scripts/build_base_situation_dataset.py`
- `scripts/package_base_situation_lora.py`
- `scripts/build_full_gtnh_dataset.py`

来源、许可以及再分发要求见根目录 `DATA-LICENSE.md`。

