# pairwise-prompt-ab-eval

## 领域

应用开发

## 主题

提示词 A/B 评测

## 说明

对比按同参数、评分按维度、进度按本地。

## 目录

- `ai/__init__.py`
- `ai/abeval.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_abeval.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
