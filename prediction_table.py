"""Prediction-window input and presentation. Does not alter trained estimators."""
import csv
import io
from pathlib import Path
import pandas as pd

FIELDS = ["Strain", "CyclizationType", "Medium", "cfuGroup"]
ALIASES = {
    "ID": "id 序号 编号 name", "SMILES": "smiles 结构 分子",
    "Seq": "seq sequence 序列", "Strain": "strain 菌株",
    "CyclizationType": "cyclizationtype cyclization_type 环化类型 环化",
    "Medium": "medium 培养基", "cfuGroup": "cfugroup cfu_group 接种量分组 接种规格",
}
NAMES = {k: col for col, keys in ALIASES.items() for k in keys.split()}


def read_rows(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        rows = pd.read_excel(path, header=None, dtype=str, keep_default_na=False).values.tolist()
    else:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = path.read_text(encoding="gb18030")
        rows = split_rows(text)
    return from_rows(rows)


def split_rows(text):
    first = next((line for line in text.splitlines() if line.strip()), "")
    sep = "\t" if "\t" in first else ";" if ";" in first and "," not in first else ","
    return [r for r in csv.reader(io.StringIO(text), delimiter=sep, strict=True)
            if any(x.strip() for x in r)]


def from_rows(rows, manual=False):
    if not rows:
        raise ValueError("请输入数据或导入文件。")
    cols = [NAMES.get(str(c).strip().lower()) for c in rows[0]]
    if "SMILES" in cols:
        rows = rows[1:]
    elif manual and 1 <= len(rows[0]) <= 3:
        cols = ["SMILES"] if len(rows[0]) == 1 else ["ID", "SMILES", "Seq"][:len(rows[0])]
    else:
        raise ValueError("需要包含 SMILES 的表头。")
    chosen = [c for c in cols if c]
    if len(set(chosen)) != len(chosen):
        raise ValueError("存在重复字段，请检查表头。")
    if not rows:
        raise ValueError("表格中没有数据。")
    data = []
    for i, row in enumerate(rows, 1):
        if len(row) != len(cols):
            raise ValueError(f"第 {i} 条数据列数不一致，请检查分隔符。")
        rec = {k: str(v).strip() for k, v in zip(cols, row) if k}
        rec["ID"] = rec.get("ID") or f"P{i}"
        if not rec["SMILES"]:
            raise ValueError(f"第 {i} 条缺少 SMILES。")
        data.append(rec)
    return pd.DataFrame(data)


def prepare(text, common, strains, types):
    df = from_rows(split_rows(text), manual=common is not None)
    if common is None and not any(c in df for c in FIELDS):
        raise ValueError("文件没有条件列，请选择「统一指定预测条件」。")
    for c in FIELDS:
        if common is not None:
            df[c] = common[c]
        elif c not in df:
            df[c] = ""
    for col, known in zip(FIELDS, [strains, types, []]):
        aliases = {" ".join(x.split()).casefold(): x for x in known}
        def canonical(value):
            v = " ".join(str(value).split())
            return aliases.get(v.casefold(), v)
        df[col] = df[col].map(canonical)
    for i, v in enumerate(df.cfuGroup):
        if str(v) not in ("", "0","1","2","3","4","0.0","1.0","2.0","3.0","4.0"):
            raise ValueError(f"第 {i+1} 条 cfuGroup 应为 0–4 的整数或留空。")
    df["cfuGroup"] = pd.to_numeric(df.cfuGroup, errors="coerce").astype(float)
    return df


def ranked_table(frame):
    """Equal MIC gets equal rank. Missing MIC gets no rank."""
    out = frame.copy()
    q = pd.to_numeric(out["定量_uM"], errors="coerce")
    groups = out.groupby(FIELDS, sort=False, dropna=False).ngroup()
    out["组内排名"] = q.groupby(groups).rank(method="min").astype("Int64")
    return (out.assign(_group=groups).sort_values(["_group","组内排名"], kind="stable")
            .drop(columns="_group").reset_index(drop=True))


def display(value):
    if pd.isna(value) or value == "":
        return "—"
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
