# GTNH 题库

该目录保存 1,000 题 GTNH 评测题库的源数据和生成器。

```powershell
node question_bank\build.mjs
```

生成结果写入：

```text
outputs/question_bank/gtnh_qqbot_question_bank_no_ae.csv
```

文件说明：

- `build.mjs`：校验题数、列数并生成 CSV。
- `expanded_rows.mjs`：扩写题目。
- `synthetic_rows.mjs`：合成题目。

题库内容会进入训练和评测流程，不应手工修改生成结果来改善指标。

