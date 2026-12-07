# pairwise-live-transcript-minutes

## 领域

应用开发

## 主题

实时转写与会议纪要

## 说明

说话人按声纹、术语按词表、中断按续传。

## 目录

- `ai/__init__.py`
- `ai/transcript.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_transcript.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
