# 模型选择与本地保存

公开版默认使用基础模型 `models/final_bundle.pkl`。本地标注学习产生的模型可独立保存，供后续预测和比较使用。

## 文件结构

```text
models/
  final_bundle.pkl                 # 公开基础模型
  finetuned_YYYYmmdd_HHMMSS.pkl     # 本地重训模型（按次生成）
  active_model.txt                 # 当前选中的模型文件名
```

启动时读取 `active_model.txt` 指向的模型。如果该文件不存在或指向的模型不存在，则加载基础模型。记录只存文件名。

## 图形界面

- 在「标注学习」页面导入标注并完成训练后，新模型自动保存与选中。
- 模型选择框按修改时间倒序展示本地 `models/*.pkl`，可切换至其他本地模型或基础模型。
- 当前选择保存至 `models/active_model.txt`，重启后仍保留。

## 命令行

```bash
python cpamp_tool.py predict -i new.csv
python cpamp_tool.py predict -i new.csv --base models/final_bundle.pkl
```

## 发布范围

本地重训模型及当前模型选择属于本地状态。公开发行包仅包含基础模型；包含自有标注信息的模型、输入表格及运行结果应留在本地。模型文件可含训练衍生信息，发布前应检查内容。
