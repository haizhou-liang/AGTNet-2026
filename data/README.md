## Activity 数据来源与排序

随包 prepared_activity.pt 与 2026-11-07“原始排序重建_双KAFNet”实验的 data/prepared_activity.pt 字节一致（SHA256：a36b667b24df7565b024e184bc36b31cc249e65a44a70aeda4f3d5b2724073e3）。该实验 prepare_data.py 调用 code/lib/parse_datasets.py 和修正的 code/lib/person_activity.py 生成。

当前 lib/person_activity.py 已同步该修正：记录按首次出现顺序分组，记录内按原始整数时间戳稳定排序，然后以最早时刻为原点量化为毫秒，并按原有规则合并同时间同传感器观测。观测值和掩码随整条原始记录一起处理，真实零值仍有效。切窗前检查时间单调性。

处理输出仍为 activity/processed/data.pt。已有 data.pt 不会自动覆盖；若提供旧的倒序 data.pt，切窗会报错，应在新数据目录用原始文本重新处理。默认训练仍直接读取随包 prepared_activity.pt，不重新生成。此次代码修正未修改冻结数据文件。
