# pairwise-live-transcript-minutes

## 领域

应用开发

## 主题

实时转写与会议纪要

## 题目症状与六项修复（一一对应）

| 症状 | 修复 | 入口函数 |
| --- | --- | --- |
| 两个人的话合并成一段，分不清谁说的 | 说话人按声纹分离（声纹嵌入 + 余弦匹配/聚类 + 说话人档案） | `trs_speaker_split` |
| 转写延迟十秒，字幕和声音对不上 | 字幕按时间戳对齐（到达墙钟 → 音频时钟，固定滞后补偿） | `trs_timestamp_align` |
| 专业术语被识别成同音词，纪要全是错字 | 术语按词表纠正（最长匹配 + 新旧偏移重映射） | `trs_term_correct` |
| 网络抖动后转写中断，恢复丢了中间两分钟 | 中断按断点续传（最后检查点 + 缺口回补 + 按 seq 幂等合并） | `trs_resume_point` |
| 用户导出纪要，时间戳全是零 | 时间戳按录音偏移（转写时钟 + 录音偏移 → SRT 时间码） | `trs_time_offset` |
| 纪要没有结构、两人内容混在一起 | 纪要按段落聚合（说话人切换 / 停顿阈值 / 显式边界） | `trs_paragraph_group` |

## 目录

- `ai/__init__.py`
- `ai/transcript.py`：15 个契约入口的完整纯标准库实现
  - 6 个核心修复入口：`trs_speaker_split` / `trs_timestamp_align` /
    `trs_term_correct` / `trs_resume_point` / `trs_time_offset` /
    `trs_paragraph_group`
  - 9 个生命周期入口：`load_transcript` / `build_transcript` /
    `render_transcript` / `validate_transcript` / `metrics_transcript` /
    `audit_transcript` / `fallback_transcript` / `determinism_transcript` /
    `replay_transcript`
  - 每个核心入口 `fn(1)` 返回内置标准会议场景的 `{"ok": true, ...}`，
    同时给出 `legacy`（旧缺陷行为）与 `fixed`（修复后行为）双视图与探针；
    传入 dict 可运行自定义配置；所有入口对垃圾输入返回 dict、不抛异常。
  - 另有可直接复用的工具函数：`parse_timecode` / `format_timecode` /
    `parse_srt` / `load_transcript_file` / `correct_terms` /
    `apply_term_corrections` / `cosine_similarity` / `cluster_voiceprints` /
    `diarize_turns` / `merge_segments_by_seq` / `coverage_gaps` /
    `shift_timestamp` / `export_with_offset` / `group_paragraphs` /
    `validate_config` 等。
- `tests/test_transcript.py`：15 个参数化冒烟用例（平台契约）
- `tests/test_transcript_behavior.py`：六项修复与生命周期的深度行为测试（45 项断言用例）
- `conftest.py`：把仓库根目录加入 `sys.path`

仓库外的同源行为自检（家族约定，可独立运行）：

```bash
python3 -I /home/zhangfeng/feedback/transcript_selfcheck/behavior_check.py
```

## 运行

```bash
python -m pytest -q
# 69 passed：15 条契约冒烟 + 54 条深度行为/边界回归用例

python -m pytest tests/test_transcript.py -v
```

## 标准场景关键常量（`fn(1)`）

- 会议 `mtg-live-transcript-20261208`：2 位说话人（张锋 `spk-01` / 林岚 `spk-02`）、15 条规范话语、7 个渲染探针帧。
- 声纹：3 个合并段 → 拆出 6 轮，归属准确率 1.0；t=12s 旧段无主、修复命中林岚。
- 对齐：滞后 `lag=10.0s`；旧实现 cue-001 首现 10s、误差 10s；音频钟修复首现 0s、误差 0。
- 术语：内置 14 个术语词表；标准错字纪要纠正 14 处（张峰→张锋、生纹→声纹、时间错→时间戳、断点续穿→断点续传、录音飘移→录音偏移、段落聚和→段落聚合等），无残留。
- 续传：中断缺口 `[120,240]` 共 120s（2 分钟）= seq7–12 六段；旧实现丢失 `[7..12]`，修复从检查点 seq6@120 回补 `[7..12]`，覆盖完整、无重复。
- 偏移：`recording_offset=30s`；旧导出 3 条时间戳全 0；修复后首条时间码 `00:00:30,000 --> 00:00:54,000`，零戳为 0。
- 段落：12 条话语聚合为 7 段（张锋 4 段 / 林岚 3 段），段段单说话人；旧纪要平铺为 1 个混合段落。
- 生命周期：build 六项需求全 met；validate 7/7 通过且坏配置被拒（6 类问题）；audit 8 阶段全 ok；fallback 14 个垃圾探针全安全；determinism 双哈希一致（64 位 sha256）；replay 13 事件/13 迁移。
