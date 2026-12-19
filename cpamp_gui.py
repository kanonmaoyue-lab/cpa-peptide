"""cpamp_gui.py -- 环肽双通道预测（图形界面 v3）。

═══ 设计要点 ═══
    · 首页三大功能用**渐变按钮**区分（蓝=预测 / 橙=标注学习 / 绿=诊断偏差）
    · 背景很浅的蓝（#F2F7FC），卡片纯白
    · 每个功能独立成页，左上角可返回；每页都有「清空」
    · 菌株输入支持**物种筛选和名称子串检索**（下拉里是训练集的 155 株）
    · 顶部「帮助」打开使用教程（何时该做标注学习 / 诊断）
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path

import pandas as pd
from prediction_table import FIELDS, read_rows, prepare, ranked_table, display

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cpamp_lib"))

ASSETS = ROOT / "assets"
DATA = ROOT / "data"
MODELS = ROOT / "models"
sys.path.insert(0, str(ROOT / "cpamp_lib"))
from cpamp_predict_v2 import active_bundle, remember_bundle

# ── 配色 ──
BG = "#F2F7FC"
CARD = "#FFFFFF"
LINE = "#DCE7F3"
INK = "#1B3A57"
INK2 = "#5B7A99"
HI = "#2E6EB2"

# ── 接种规格（cfuGroup 0–4）──
CFU_OPTS = ["（未提供）", "低（<1E4）", "常规偏低（1E4–1E5）",
            "标准（1E5–1E6）", "偏高（1E6–1E7）", "高（>1E7）"]
CFU_VAL = {CFU_OPTS[0]: None, CFU_OPTS[1]: 0, CFU_OPTS[2]: 1,
           CFU_OPTS[3]: 2, CFU_OPTS[4]: 3, CFU_OPTS[5]: 4}
MED_OPTS = ["（未提供）", "MHB", "CAMHB", "LBB", "TSB", "RPMI-1640"]

SAMPLE = """# 每行一条，格式：ID,SMILES[,序列]（可从 Excel 直接复制三列）
P1,NC(=O)C[C@@H]1NC(=O)[C@@H](NC(=O)[C@@H](N)CO)CS/C=C/NC(=O)CNC1=O,SSNGC
P2,C[C@@H]1NC(=O)[C@@H]2CCCN2C(=O)[C@H](CO)NC(=O)[C@H](Cc2ccccc2)NC(=O)CNC1=O,FSPAG"""

HELP_SEGS = [
    ("title", "环肽双通道预测 · 使用教程"),
    ("gap", ""),
    ("body", "输入环肽结构，同时给出两个通道的预测："),
    ("item", "· 定量：预测 MIC（µM）+ 90% 预测区间 + 信赖等级"),
    ("item", "· 定性：勾选辅助信息可查五类概率，均未针对指定菌株"),
    ("gap", ""),

    ("h1", "一、预测（最常用）"),
    ("body", "1. 粘贴或导入含 SMILES 的表格"),
    ("body", "2. 统一模式对整批指定条件；文件模式使用逐行条件，缺失不填补。"),
    ("body", "3. 预览并确认实际条件。点「按 MIC 排序」在相同条件内排名。"),
    ("gap", ""),
    ("warn", "⚠ 影响最大的是「环化类型」：不填会按「训练集未见过」处理，"),
    ("warn", "   预测向训练均值收缩（×0.51），数值偏保守。能填就填。"),
    ("gap", ""),

    ("h1", "二、诊断偏差 —— 什么时候做？"),
    ("body", "触发条件：手上已有一批这条肽的实测 MIC，想先确认模型在你的体系里准不准。"),
    ("gap", ""),
    ("body", "做法："),
    ("item", "1. 准备 CSV：SMILES, Strain, MIC_uM（列名大小写不敏感）"),
    ("item", "2. 到「诊断偏差」上传，点「开始诊断」"),
    ("item", "3. 看输出的「偏差（实测 − 预测）」："),
    ("ok",   "     |平均偏差| < 0.3 log  →  模型基本可用，不必重训"),
    ("bad",  "     |平均偏差| ≥ 0.3 log  →  存在系统性偏差，建议做标注学习"),
    ("gap", ""),

    ("h1", "三、标注学习 —— 什么时候做？"),
    ("body", "触发条件（满足任一）："),
    ("item", "· 你的肽属于训练集里没有的成环化学类型"),
    ("item", "· 诊断显示存在系统性偏差（|偏差| ≥ 0.3 log）"),
    ("item", "· 有一批同系列新肽的实测数据，希望模型针对它们更准"),
    ("gap", ""),
    ("body", "为什么必须重训：遇到没见过的成环类型时，零标注的 R² 只有约 0.02（不可用）。"),
    ("body", "只把预测整体平移的捷径我们验证过，仅能恢复 19–42% 的收益，所以必须重训。"),
    ("gap", ""),
    ("body", "需要多少标注（实测）："),
    ("tbl",  "       新增标注数          该类型 R²"),
    ("tbl",  "       ────────────────────────────"),
    ("tbl",  "            0              0.02  （不可用）"),
    ("hi",   "           10              0.147"),
    ("tbl",  "           25              0.248"),
    ("tbl",  "           50              0.334"),
    ("gap", ""),
    ("body", "做法："),
    ("item", "1. 准备 CSV：SMILES, Strain, MIC_uM[, CyclizationType]"),
    ("item", "2. 到「标注学习」上传，点「开始学习」"),
    ("item", "3. 后台重训约 3–8 分钟，完成后自动切换为新模型"),
    ("item", "4. 之后所有预测都用新模型（右上角显示当前模型）"),
    ("gap", ""),

    ("h1", "四、推荐的先后顺序"),
    ("flow", "预测  →  诊断偏差  →  标注学习  →  再预测"),
    ("body", "括号内为条件：预测（随时）→ 诊断（有实测值时）→ 标注学习（偏差大或遇新类型时）"),
    ("gap", ""),

    ("h1", "五、怎么看排名和辅助信息"),
    ("body", "同一菌株、环化类型、接种组和培养基内按 MIC 升序排名。同值并列，缺值不排名。"),
    ("body", "辅助通道描述广义活性，导出中的综合判定不能用来否决特定菌株的定量结果。"),
    ("gap", ""),

    ("h1", "六、怎么读「信赖等级」"),
    ("body", "四根轴：菌株在训练集内 / 环化类型在训练集内 / 结构相似度 ≥ 0.7 / 条件是否标准"),
    ("item", "全满足 → 高；违反 1 项 → 中；违反 ≥2 项 → 低；未指定菌株 → 仅定性"),
]

HELP_STYLE = {
    "title": ("Times New Roman", 16, "bold", "#1B3A57"),
    "h1":    ("Times New Roman", 12, "bold", "#2E6EB2"),
    "body":  ("Times New Roman", 11, "normal", "#33475B"),
    "item":  ("Times New Roman", 11, "normal", "#4A6076"),
    "warn":  ("Times New Roman", 11, "normal", "#C0622A"),
    "ok":    ("Times New Roman", 11, "normal", "#2E8B62"),
    "bad":   ("Times New Roman", 11, "bold", "#C0392B"),
    "tbl":   ("Times New Roman", 11, "normal", "#2E8B62"),
    "hi":    ("Times New Roman", 12, "bold", "#E2802C"),
    "flow":  ("Times New Roman", 13, "bold", "#2E8B62"),
    "gap":   ("Times New Roman", 6, "normal", "#000000"),
}

def _runs(s):
    """把字符串按 ASCII / 非 ASCII 切段，供中英分别选字体。"""
    out, cur, cur_lat = [], "", None
    for ch in s:
        lat = ord(ch) < 128
        if cur_lat is None or lat == cur_lat:
            cur += ch
            cur_lat = lat
        else:
            out.append((cur_lat, cur))
            cur, cur_lat = ch, lat
    if cur:
        out.append((cur_lat, cur))
    return out


FONT_LAT = "Times New Roman"
FONT_CJK = "宋体"



class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk, self.root = tk, ttk, root
        root.title("环肽双通道预测")
        root.geometry(f"{min(1240,root.winfo_screenwidth()-30)}x{min(895,root.winfo_screenheight()-90)}")
        root.minsize(960, 610)
        root.configure(bg=BG)
        try:
            root.iconphoto(True, tk.PhotoImage(
                file=str(ASSETS / "logo.png")))
        except Exception:
            pass

        self._imgs = {}
        self.state = {"model": active_bundle(), "rows": None,
                      "result": None, "busy": False}

        # 菌株 / 环化类型清单
        self.strains, self.cyc = [], []
        self._strain_labels = {}
        try:
            self.strains = pd.read_csv(DATA / "strains.csv")["strain"] \
                .astype(str).tolist()
        except Exception:
            pass
        # 带支撑度的显示标签（选择时再还原为原始菌株名）
        try:
            import json as _j
            sup = _j.loads((ASSETS / "strain_support.json")
                           .read_text(encoding="utf-8"))
        except Exception:
            sup = {}
        self._strain_raw = {}
        for st in self.strains:
            inf = sup.get(st)
            if inf:
                lab = f"{st}   ·  {inf['n']}对·{inf['level']}"
            else:
                lab = f"{st}   ·  未审计"
            self._strain_labels[lab] = st
            self._strain_raw[st] = lab
        self._strain_opts = list(self._strain_labels.keys())
        try:
            self.cyc = pd.read_csv(DATA / "cyc_types.csv")["type"] \
                .astype(str).tolist()
        except Exception:
            self.cyc = ["DSB", "AMD", "EST", "DCB", "TIE", "none"]

        self._topbar()
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill="both", expand=True)
        self.pages = {}
        self._page_home()
        self._page_predict()
        self._page_learn()
        self._page_diag()
        self.show("predict")

    # ══════════════════ 顶栏 ══════════════════
    def _topbar(self):
        tk, ttk = self.tk, self.ttk
        bar = tk.Frame(self.root, bg=CARD, height=86)
        self.topbar = bar
        bar.pack(fill="x", side="top")
        bar.pack_propagate(False)
        tk.Frame(bar, bg=LINE, height=1).pack(fill="x", side="bottom")

        left = tk.Frame(bar, bg=CARD)
        left.pack(side="left", padx=18)
        try:
            img = tk.PhotoImage(file=str(ASSETS / "logo.png"))
            img = img.subsample(3, 3)          # 192 → 64
            self._imgs["logo"] = img
            tk.Label(left, image=img, bg=CARD).pack(side="left", pady=10)
        except Exception:
            pass
        tx = tk.Frame(left, bg=CARD)
        tx.pack(side="left", padx=12)
        tk.Label(tx, text="环肽双通道预测", bg=CARD, fg=INK,
                 font=("微软雅黑", 18, "bold")).pack(anchor="w")
        tk.Label(tx, text="菌株 MIC 预测  /  条件分组排序",
                 bg=CARD, fg=INK2, font=(FONT_CJK, 10)).pack(anchor="w")

        right = tk.Frame(bar, bg=CARD)
        right.pack(side="right", padx=18)

        ttk.Button(right, text="?  帮助", width=10,
                   command=self._help).pack(side="right")
        self.model_box = ttk.Combobox(right, state="readonly", width=42)
        self.model_box.pack(side="right", padx=(0, 6))
        tk.Label(right, text="当前模型", bg=CARD, fg=INK2).pack(side="right", padx=6)
        self.model_box.bind("<<ComboboxSelected>>", self._on_model_pick)
        self._refresh_model_box()

    # ── 模型选择（条状，按修改时间倒序）────────────────────────
    def _model_choices(self):
        """扫描 models/*.pkl，返回 [(显示名, 路径)]，最近修改的排最前。"""
        items = []
        try:
            pk = sorted(MODELS.glob("*.pkl"),
                        key=lambda q: q.stat().st_mtime, reverse=True)
        except Exception:
            pk = []
        for q in pk:
            if q.name == "final_bundle.pkl":
                tag = "基础模型"
            elif q.name == "finetuned_bundle.pkl":
                tag = "重训模型"
            else:
                try:
                    tag = time.strftime("%m-%d %H:%M",
                                        time.localtime(q.stat().st_mtime))
                except Exception:
                    tag = ""
            mb = q.stat().st_size / 1e6
            items.append((f"{q.name}  ·  {tag}  ·  {mb:.0f}MB", q))
        return items

    def _refresh_model_box(self):
        """重建下拉列表，并把当前生效的模型设为选中项。"""
        self._model_map = self._model_choices()
        try:
            self.model_box["values"] = [k for k, _ in self._model_map]
        except Exception:
            return
        cur = Path(self.state["model"])
        for k, p in self._model_map:
            try:
                if p.resolve() == cur.resolve():
                    self.model_box.set(k)
                    return
            except Exception:
                continue
        try:
            self.model_box.set(cur.name)
        except Exception:
            pass

    def _on_model_pick(self, _evt=None):
        """用户在下拉条里选了某个模型。"""
        sel = ""
        try:
            sel = self.model_box.get()
        except Exception:
            pass
        for k, p in getattr(self, "_model_map", []):
            if k == sel:
                if self.state.get("raw") is not None:
                    self._reset_results()
                self.state["model"] = p
                remember_bundle(None if p.name == "final_bundle.pkl" else p)
                break
        msg = f"当前模型：{Path(self.state['model']).name}"
        for attr in ("model_lbl", "model_lbl_top"):
            w = getattr(self, attr, None)
            if w is not None:
                try:
                    w.config(text=msg)
                except Exception:
                    pass
        try:
            self.info.config(text=f"已切换到 {Path(self.state['model']).name}"
                                  "（重启后保持）")
        except Exception:
            pass

    def _switch_model(self):
        """兼容旧调用：在基础模型与最近一次重训之间轮换。"""
        base = MODELS / "final_bundle.pkl"
        cur = Path(self.state["model"])
        alt = next((p for _, p in self._model_choices()
                    if p.name != "final_bundle.pkl"), None)
        if cur.resolve() == base.resolve():
            if alt is None:
                return
            self.state["model"] = alt
            remember_bundle(alt)
        else:
            self.state["model"] = base
            remember_bundle(None)
        self._refresh_model_box()
        msg = f"当前模型：{Path(self.state['model']).name}"
        for attr in ("model_lbl", "model_lbl_top"):
            w = getattr(self, attr, None)
            if w is not None:
                try:
                    w.config(text=msg)
                except Exception:
                    pass

    def _help(self):
        tk = self.tk
        w = tk.Toplevel(self.root)
        w.title("使用教程")
        w.geometry("840x820")
        w.configure(bg=CARD)
        holder = tk.Frame(w, bg=CARD)
        holder.pack(fill="both", expand=True)
        t = tk.Text(holder, wrap="word", bg=CARD, fg=INK, bd=0, padx=22,
                    pady=16, spacing1=3, spacing3=3)
        vsb = tk.Scrollbar(holder, orient="vertical", command=t.yview)
        t.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        t.pack(side="left", fill="both", expand=True)

        # 每个「一、二、三…」分栏用不同颜色
        H1_COLORS = ["#2E6EB2", "#2E8B62", "#D9772B", "#7A5BA6",
                     "#B8860B", "#3E7C8C"]

        # 每种样式配「拉丁 / 中文」两个标签
        for tag, (fam, size, weight, color) in HELP_STYLE.items():
            for suf, f2 in (("lat", FONT_LAT), ("cjk", FONT_CJK)):
                t.tag_configure(
                    f"{tag}_{suf}", font=(f2, size, weight), foreground=color,
                    spacing1=8 if (tag == "h1" and suf == "lat") else 2,
                    spacing3=5 if (tag == "h1" and suf == "lat") else 1)

        h1i = 0
        for tag, txt in HELP_SEGS:
            tg = tag
            if tag == "h1":
                tg = f"h1x{h1i}"
                col = H1_COLORS[h1i % len(H1_COLORS)]
                for suf, f2 in (("lat", FONT_LAT), ("cjk", FONT_CJK)):
                    t.tag_configure(f"{tg}_{suf}", font=(f2, 12, "bold"),
                                    foreground=col, spacing1=9,
                                    spacing3=6)
                h1i += 1
            if not txt:
                t.insert("end", "\n", f"{tg}_lat")
                continue
            for is_lat, seg in _runs(txt):
                t.insert("end", seg,
                         f"{tg}_{'lat' if is_lat else 'cjk'}")
            t.insert("end", "\n", f"{tg}_lat")
        t.config(state="disabled")
        tk.Button(w, text="关闭", command=w.destroy, bg=HI, fg="white",
                  relief="flat", font=("微软雅黑", 10),
                  width=10).pack(pady=10)

    # ══════════════════ 页面切换 ══════════════════
    def show(self, name):
        for f in self.pages.values():
            f.pack_forget()
        if (getattr(self, "topbar", None) is not None
                and not self.topbar.winfo_ismapped()):
            self.topbar.pack(fill="x", side="top", before=self.body)
        self.pages[name].pack(fill="both", expand=True)

    def _card(self, parent, title=None):
        tk = self.tk
        outer = tk.Frame(parent, bg=BG)
        f = tk.Frame(outer, bg=CARD, highlightbackground=LINE,
                     highlightthickness=1)
        f.pack(fill="both", expand=True)
        if title:
            tk.Label(f, text=title, bg=CARD, fg=INK,
                     font=("微软雅黑", 10, "bold")).pack(
                anchor="w", padx=14, pady=(9, 3))
        return outer, f

    # ══════════════════ 首页 ══════════════════
    CAT_FONT = "华文琥珀"

    CAT_FONT = "华文琥珀"

    # 首页版式（对齐参考图）
    CARD_W, CARD_H = 364, 356
    CARD_GAP = 34
    CARD_TOP = 318

    def _page_home(self):
        tk = self.tk
        p = tk.Frame(self.body, bg=BG)
        self.pages["home"] = p

        import json as _json
        L = {}
        try:
            L = _json.loads((ASSETS / "art_layout.json")
                            .read_text(encoding="utf-8"))
        except Exception:
            pass
        self.home_layout = L
        iw, ih = L.get("img", [1240, 809])

        cv = tk.Canvas(p, width=iw, height=ih, bd=0, highlightthickness=0,
                       bg="#F4F9FE")
        cv.pack(fill="both", expand=True)
        self.home_cv = cv

        try:
            bg = tk.PhotoImage(file=str(ASSETS / "art_bg.png"))
            self._imgs["art_bg"] = bg
            cv.create_image(0, 0, image=bg, anchor="nw")
        except Exception:
            pass

        # 标题（原生）
        cv.create_text(iw // 2, L.get("title_y", 75), text="选择功能",
                       fill="#17395B", font=("华文琥珀", 32))
        cv.create_text(iw // 2, L.get("sub_y", 140),
                       text="定量 MIC  ·  定性活性  ·  可标注学习",
                       fill="#3E6B96", font=("微软雅黑", 14))

        specs = [("predict", "预  测", "Prediction",
                  "输入结构 → 双通道结果\n含 90% 区间与信赖等级"),
                 ("learn", "标注学习", "Fine-tuning",
                  "用自有标注重训\n让模型针对你的肽更准"),
                 ("diag", "诊断偏差", "Diagnostics",
                  "先看模型准不准\n再决定要不要重训")]
        zones = {}
        for key, cn, en, desc in specs:
            d = L.get(key)
            if not d:
                continue
            x, y, w, h = d["x"], d["y"], d["w"], d["h"]
            zones[key] = (x, y, x + w, y + h)
            try:
                im = tk.PhotoImage(file=str(ASSETS / f"art_card_{key}.png"))
                im = im.subsample(2, 2)      # 790×780 → 395×390（含 20px 投影留白）
                self._imgs[f"art_{key}"] = im
                cv.create_image(x - 20, y - 20, image=im, anchor="nw",
                                tags=(f"c{key}",))
            except Exception:
                cv.create_rectangle(x, y, x + w, y + h, fill="#2E6EB2",
                                    outline="", tags=(f"c{key}",))
            cx = x + w / 2
            # 文字位置按设计图比例（相对卡片高度）
            cv.create_text(cx, y + h * 0.570, text=cn, fill="#FFFFFF",
                           font=("微软雅黑", 21, "bold"), tags=(f"c{key}",))
            cv.create_text(cx, y + h * 0.678, text=en, fill="#F2F8FF",
                           font=("Times New Roman", 15, "italic"),
                           tags=(f"c{key}",))
            cv.create_text(cx, y + h * 0.838, text=desc, fill="#F6FBFF",
                           justify="center", font=("微软雅黑", 10),
                           anchor="center", tags=(f"c{key}",))

        self.home_zones = zones

        def _hit(ev):
            for key, (x1, y1, x2, y2) in zones.items():
                if x1 <= ev.x <= x2 and y1 <= ev.y <= y2:
                    self.show(key)
                    return

        def _cur(ev):
            on = any(v[0] <= ev.x <= v[2] and v[1] <= ev.y <= v[3]
                     for v in zones.values())
            cv.configure(cursor="hand2" if on else "")

        cv.bind("<Button-1>", _hit)
        cv.bind("<Motion>", _cur)

    @staticmethod
    def _card_color(key):
        return {"predict": "#1F4E79", "learn": "#9C5A1E",
                "diag": "#1F5C43"}.get(key, CARD)

    # ══════════════════ 通用：返回 / 清空 ══════════════════
    def _back_row(self, parent, clear_cmd):
        tk, ttk = self.tk, self.ttk
        r = tk.Frame(parent, bg=BG)
        r.pack(fill="x", padx=16, pady=(10, 4))
        ttk.Button(r, text="← 返回", width=9,
                   command=lambda: self.show("home")).pack(side="left")
        ttk.Button(r, text="清空", width=8,
                   command=clear_cmd).pack(side="right")

    # ══════════════════ 预测页 ══════════════════

    def _page_predict(self):
        tk, ttk = self.tk, self.ttk
        P = self.pages["predict"] = tk.Frame(self.body, bg=BG)
        style = ttk.Style()
        style.configure("Mic.Treeview", rowheight=31, font=(FONT_CJK, 10),
                        foreground=INK, background=CARD, fieldbackground=CARD)
        style.configure("Mic.Treeview.Heading", font=(FONT_CJK, 9, "bold"))
        style.map("Mic.Treeview", background=[("selected", "#116B72")],
                  foreground=[("selected", "white")])
        def row(parent, color=BG):
            f = tk.Frame(parent, bg=color)
            f.pack(fill="x", padx=16, pady=5)
            return f
        def action(parent, label, command, color="#106C70"):
            b = tk.Button(parent, text=label, command=command, bg=color, fg="white",
                          activebackground="#125263", activeforeground="white",
                          font=(FONT_CJK, 10, "bold"), relief="flat", cursor="hand2",
                          padx=16, pady=5, disabledforeground="#A4B7C6")
            b.pack(side="left", padx=(0, 8))
            return b
        nav = row(P)
        ttk.Button(nav, text="‹  首页", command=lambda: self.show("home")).pack(side="left")
        tk.Label(nav, text="  MIC 预测与排序", bg=BG, fg=INK,
                 font=(FONT_CJK, 14, "bold")).pack(side="left")
        ttk.Button(nav, text="清空", command=self._clear_predict).pack(side="right")
        ttk.Button(nav, text="导入 CSV / Excel", command=self._import).pack(side="right", padx=8)
        card = tk.Frame(P, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        card.pack(fill="x", padx=16, pady=3)
        tabs = row(card, CARD)
        self.source = tk.StringVar(value="统一指定预测条件")
        self.tabs = []
        for name in ("统一指定预测条件", "使用文件中的条件"):
            self.tabs.append(action(tabs, name, lambda k=name: self._mode(k)))
        self.hint = tk.Label(tabs, bg=CARD, fg=INK2, font=(FONT_CJK, 9))
        self.hint.pack(side="left")
        self.p_txt = tk.Text(card, height=3, wrap="none", font=("Consolas", 10),
                             relief="flat", bg="#F1F6FA", fg=INK, padx=10, pady=6, undo=True)
        xbar = ttk.Scrollbar(card, orient="horizontal", command=self.p_txt.xview)
        self.p_txt.configure(xscrollcommand=xbar.set)
        self.p_txt.pack(fill="x", padx=16, pady=(4,0))
        xbar.pack(fill="x", padx=16, pady=(0,4))
        self.controls = g = tk.Frame(card, bg=CARD)
        self.strain_var = tk.StringVar(value=self._strain_raw.get("Escherichia coli K-12", ""))
        self.type_var = tk.StringVar(value="（未提供）")
        self.med_var = tk.StringVar(value="MHB")
        self.cfu_var = tk.StringVar(value=CFU_OPTS[3])
        for i, (label, var, items, width) in enumerate([
            ("菌株 / 编号搜索", self.strain_var, self._strain_opts, 42),
            ("环化类型", self.type_var, ["（未提供）"] + self.cyc, 14),
            ("培养基", self.med_var, MED_OPTS, 14),
            ("接种量", self.cfu_var, CFU_OPTS, 19)]):
            g.columnconfigure(i, weight=3 if not i else 1)
            tk.Label(g, text=label, fg=INK2, bg=CARD, font=(FONT_CJK, 9)).grid(
                row=0, column=i, sticky="w")
            cb = ttk.Combobox(g, textvariable=var, width=width, values=items,
                              state="normal" if not i else "readonly")
            cb.grid(row=1, column=i, sticky="ew", padx=(0, 8), pady=3)
            if i == 0:
                self.strain_box = cb
        self.species = tk.StringVar(value="全部物种")
        species = sorted({" ".join(st.split()[:2]) for st in self.strains})
        species_box = ttk.Combobox(g, textvariable=self.species, values=["全部物种"]+species,
                                   state="readonly", width=26)
        species_box.grid(row=0, column=0, sticky="e", padx=8)
        def filter_species(event=None):
            pool = [x for x in self._strain_opts if self.species.get()=="全部物种"
                    or " ".join(x.split()[:2])==self.species.get()]
            self.strain_var.set("")
            self.strain_box.configure(values=pool)
            self.strain_box.bind("<KeyRelease>", lambda e: self.strain_box.configure(
                values=[x for x in pool if self.strain_var.get().lower() in x.lower()]))
        saved = self.strain_var.get()
        filter_species()
        self.strain_var.set(saved)
        species_box.bind("<<ComboboxSelected>>", filter_species)
        self._mode(self.source.get())
        bar = row(P)
        self.run_btn = action(bar, "预览条件并预测", self._run)
        self.rank_btn = action(bar, "按 MIC 排序 ↑", self._rank, "#24486C")
        self.export_btn = ttk.Button(bar, text="导出结果", command=self._export)
        self.copy_btn = ttk.Button(bar, text="复制表格", command=self._copy_table)
        for btn in (self.copy_btn, self.export_btn):
            btn.pack(side="right", padx=4)
        self.info = tk.Label(bar, bg=BG, fg=INK2, anchor="w", font=(FONT_CJK, 9))
        self.info.pack(side="left", fill="x", expand=True)
        detail = tk.Frame(P, bg=CARD)
        detail.pack(side="bottom", fill="x", padx=16, pady=(4, 12))
        self.aux = tk.BooleanVar(value=False)
        tk.Checkbutton(detail, text="显示定性辅助信息（不针对所选菌株）", variable=self.aux,
                       command=self._detail, bg=CARD, fg=INK2).pack(anchor="w", padx=8)
        self.dtxt = tk.Text(detail, height=3, bg=CARD, fg=INK, relief="flat",
                            font=(FONT_CJK, 9), wrap="word", state="disabled")
        scroll = ttk.Scrollbar(detail, orient="vertical", command=self.dtxt.yview)
        scroll.pack(side="right",fill="y")
        self.dtxt.configure(yscrollcommand=scroll.set)
        self.dtxt.pack(fill="x", padx=12, pady=(0, 5))
        self.cols = ["组内排名","ID","定量_uM","定量区间","信赖等级","Strain",
                     "CyclizationType","Medium","cfuGroup","状态"]
        self.tree = self._grid(P, self.cols, [72,112,110,145,76,235,85,80,70,115])
        self.tree.bind("<<TreeviewSelect>>", self._detail)
        self._reset_results()
        def changed(*args):
            if self.state.get("raw") is not None:
                self._reset_results()
        for var in (self.strain_var,self.type_var,self.med_var,self.cfu_var):
            var.trace_add("write", changed)
        def edited(event):
            if self.p_txt.edit_modified():
                self.p_txt.edit_modified(False)
                changed()
        self.p_txt.bind("<<Modified>>",edited)

    def _grid(self, parent, cols, widths):
        ttk = self.ttk
        f = self.tk.Frame(parent, bg=CARD)
        f.pack(fill="both", expand=True, padx=16)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        t = ttk.Treeview(f, columns=cols, show="headings", style="Mic.Treeview",
                         selectmode="browse", height=4)
        labels = {"定量_uM":"MIC (µM)", "定量区间":"90% 预测区间", "Strain":"菌株",
                  "CyclizationType":"环化类型", "Medium":"培养基", "cfuGroup":"接种组"}
        for c, width in zip(cols, widths):
            t.heading(c, text=labels.get(c,c))
            t.column(c, width=width, minwidth=width, anchor="w")
        t.tag_configure("odd", background="#F2F7FA")
        t.grid(row=0, column=0, sticky="nsew")
        for axis, orient, r, c in [("x","horizontal",1,0),("y","vertical",0,1)]:
            sb = ttk.Scrollbar(f, orient=orient, command=getattr(t, axis+"view"))
            sb.grid(row=r, column=c, sticky="nsew")
            t.configure(**{axis+"scrollcommand": sb.set})
        return t

    def _mode(self, name):
        self.source.set(name)
        if hasattr(self, "tree") and self.state.get("raw") is not None:
            self._reset_results()
        for b in self.tabs:
            on = b["text"] == name
            b.configure(bg="#106C70" if on else "#E6EFF4", fg="white" if on else INK)
        if name.startswith("统一"):
            self.controls.pack(fill="x", padx=16, pady=(0, 9))
            self.hint.config(text="每行 ID,SMILES[,Seq]  ·  整批使用下方条件，覆盖文件条件")
        else:
            self.controls.pack_forget()
            self.hint.config(text="首行保留表头  ·  逐行读取，空值不使用窗口默认值")

    def _reset_results(self):
        self.state.update(raw=None, ranked=None, rows=None, result=None)
        self.tree.delete(*self.tree.get_children())
        for b in (self.rank_btn, self.export_btn, self.copy_btn):
            b.config(state="disabled")
        self.rank_btn.config(text="按 MIC 排序 ↑")
        self.info.config(text="就绪  ·  预测前可逐行核对条件")
        self._detail()

    def _clear_predict(self):
        if self.state["busy"]:
            return
        self.p_txt.delete("1.0","end")
        self._reset_results()

    def _import(self):
        from tkinter import filedialog, messagebox
        if self.state["busy"]:
            return
        path = filedialog.askopenfilename(filetypes=[("CSV / Excel", "*.csv *.tsv *.xlsx *.xls")])
        if not path:
            return
        try:
            data = read_rows(path)
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc))
            return
        self._clear_predict()
        self.p_txt.insert("1.0", data.to_csv(index=False, sep="\t", lineterminator="\n"))
        self._mode("使用文件中的条件" if any(c in data for c in FIELDS) else "统一指定预测条件")
        self.info.config(text=f"已载入 {len(data)} 条  ·  {self.source.get()}")

    def _input_frame(self):
        common = None
        if self.source.get().startswith("统一"):
            sv = self.strain_var.get().strip()
            common = dict(Strain=self._strain_labels.get(sv, sv),
                          CyclizationType=self.type_var.get().replace("（未提供）",""),
                          Medium=self.med_var.get().replace("（未提供）",""),
                          cfuGroup=CFU_VAL[self.cfu_var.get()])
            if common["cfuGroup"] is None:
                common["cfuGroup"] = ""
        return prepare(self.p_txt.get("1.0","end-1c"), common, self.strains, self.cyc)

    def _run(self):
        from tkinter import messagebox
        if self.state["busy"]:
            return
        try:
            d = self._input_frame()
        except Exception as exc:
            messagebox.showerror("请检查输入", str(exc))
            return
        tk = self.tk
        w = tk.Toplevel(self.root, bg=BG)
        w.title("核对实际预测条件")
        w.transient(self.root)
        w.geometry(f"{min(1100,self.root.winfo_width())}x460")
        mode, model = self.source.get(), self.state["model"]
        tk.Label(w, text=f"{mode}    /    {len(d)} 条    /    {Path(model).name}",
                 bg=BG, fg=INK, font=(FONT_CJK, 12, "bold")).pack(anchor="w", padx=16, pady=12)
        note = ("整批覆盖文件内的四项条件" if mode.startswith("统一") else "逐行使用文件条件，缺失项保留为空")
        note += "   ·   — 表示未提供   ·   接种组 0–4 从低到高"
        if (d.Strain == "").any():
            note += "   ·   缺菌株行无 MIC"
        tk.Label(w, text=note, bg=BG, fg="#96531C").pack(anchor="w", padx=16, pady=(0,8))
        cols = ["ID"] + FIELDS + ["核对","SMILES"]
        table = self._grid(w, cols, [100,245,105,85,75,190,220])
        for i, r in d.iterrows():
            flags = []
            if r.Strain not in self.strains:
                flags.append("未收录菌株" if r.Strain else "无菌株")
            if r.CyclizationType not in self.cyc:
                flags.append("环化未收录" if r.CyclizationType else "无环化标签")
            values = [display(r[c]) for c in cols[:-2]] + [" / ".join(flags), r.SMILES]
            table.insert("", "end", values=values, tags=("odd",) if i%2 else ())
        def start():
            w.destroy()
            self._start(d, model, mode)
        self.ttk.Button(w, text="确认并开始预测", command=start).pack(side="right", padx=16,pady=12)
        self.ttk.Button(w, text="返回修改", command=w.destroy).pack(side="right")
        w.grab_set()

    def _start(self, d, model, mode):
        from tkinter import messagebox
        self._reset_results()
        self.state["busy"] = True
        self.run_btn.config(state="disabled")
        self.model_box.config(state="disabled")
        self.learn_btn.config(state="disabled")
        self.p_txt.config(state="disabled")
        for b in self.tabs:
            b.config(state="disabled")
        controls = [(w, w.cget("state")) for w in self.controls.winfo_children()
                    if w.winfo_class()=="TCombobox"]
        for w, _ in controls:
            w.config(state="disabled")
        self.info.config(text=f"正在预测 {len(d)} 条…")
        def finish(result, error):
            self.state["busy"] = False
            self.model_box.config(state="readonly")
            self.learn_btn.config(state="normal")
            self.p_txt.config(state="normal")
            for b in self.tabs:
                b.config(state="normal")
            for w, state in controls:
                w.config(state=state)
            self.run_btn.config(state="normal")
            if error:
                self.info.config(text="预测失败")
                messagebox.showerror("预测失败", error)
                return
            self.state["raw"] = result
            self._fill(result)
        def work():
            try:
                from cpamp_predict_v2 import predict
                result = predict(d, use_esm=True, calibrate=True, verbose=False, bundle=model)
                result["预测模型"] = Path(model).name
                result["条件来源"] = mode
                if "定量_uM" not in result:
                    result["定量_uM"] = float("nan")
                result.rename(columns={"判定":"定性辅助_判定","判定类型":"定性辅助_判定类型"},inplace=True)
                lead = ["ID", "定量_uM", "定量_uM_low90", "定量_uM_high90", "信赖等级",
                        "状态"] + FIELDS + ["预测模型","条件来源"]
                result = result[[c for c in lead if c in result] + [c for c in result if c not in lead]]
                self.root.after(0, finish, result, None)
            except Exception:
                self.root.after(0, finish, None, traceback.format_exc()[-800:])
        threading.Thread(target=work, daemon=True).start()

    def _fill(self, result):
        self.state.update(result=result, rows=result)
        self.tree.delete(*self.tree.get_children())
        for i, r in result.iterrows():
            vals = {c: display(r.get(c)) for c in self.cols}
            if pd.notna(r["定量_uM"]):
                vals["定量_uM"] = f"{r['定量_uM']:.5g}"
                vals["定量区间"] = f"{r['定量_uM_low90']:.3g} – {r['定量_uM_high90']:.3g}"
            elif vals["状态"] == "成功":
                vals["状态"] = "缺菌株，无 MIC"
            self.tree.insert("", "end", iid=str(i), values=[vals[c] for c in self.cols],
                             tags=("odd",) if i%2 else ())
        n = result["定量_uM"].notna().sum()
        label = "组内升序" if "组内排名" in result else "输入顺序"
        self.info.config(text=f"{label}   ·   MIC {n}/{len(result)}   ·   {result['预测模型'].iloc[0]}")
        self.rank_btn.config(state="normal" if n else "disabled",
                             text="恢复输入顺序" if "组内排名" in result else "按 MIC 排序 ↑")
        self.export_btn.config(state="normal")
        self.copy_btn.config(state="normal")
        self.tree.selection_set("0")
        self.tree.yview_moveto(0)

    def _rank(self):
        if "组内排名" in self.state["result"]:
            self._fill(self.state["raw"])
        else:
            ranked = ranked_table(self.state["raw"])
            self.state["ranked"] = ranked
            self._fill(ranked)

    @staticmethod
    def _clean_frame(df):
        """Excel 空值写为空单元格，保留原始数值精度。"""
        return df.astype(object).where(df.notna(), None)

    def _save_xlsx(self, path, raw, ranked):
        from openpyxl import Workbook
        from openpyxl.utils.dataframe import dataframe_to_rows

        wb = Workbook()
        ws = wb.active
        ws.title = "默认顺序"
        for row in dataframe_to_rows(self._clean_frame(raw), index=False,
                                     header=True):
            ws.append(row)
        if ranked is not None:
            ws2 = wb.create_sheet("排序后顺序")
            for row in dataframe_to_rows(self._clean_frame(ranked),
                                         index=False, header=True):
                ws2.append(row)
        for sh in wb.worksheets:
            for row in sh:
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
            sh.freeze_panes = "A2"
            for col in sh.columns:
                w = max((len(str(c.value)) if c.value is not None else 0)
                        for c in col)
                sh.column_dimensions[col[0].column_letter].width = \
                    min(max(10, w + 2), 42)
        wb.save(path)

    def _export(self):
        """导出：Excel 两个工作表；CSV 则按顺序各写一个文件。"""
        from tkinter import filedialog, messagebox

        raw = self.state.get("raw")
        ranked = self.state.get("ranked")
        if raw is None:
            messagebox.showinfo("提示", "请先点「开始预测」")
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="导出预测结果", defaultextension=".xlsx",
            initialfile=f"预测结果_{ts}.xlsx",
            filetypes=[("Excel 工作簿", "*.xlsx"), ("CSV 文件", "*.csv")])
        if not path:
            return
        p = Path(path)
        try:
            if p.suffix.lower() == ".csv":
                raw.to_csv(p, index=False, encoding="utf-8-sig")
                msg = f"默认顺序：{p.name}（{len(raw)} 条）"
                if ranked is not None:
                    p2 = p.with_name(p.stem + "_排序后" + p.suffix)
                    ranked.to_csv(p2, index=False, encoding="utf-8-sig")
                    msg += f"\n排序后顺序：{p2.name}（{len(ranked)} 条）"
                self.info.config(text="已导出 CSV")
                messagebox.showinfo("导出完成", msg)
                return

            self._save_xlsx(p, raw, ranked)
            if ranked is None:
                body = (f"{p.name}\n\n当前只有「默认顺序」工作表"
                        f"（{len(raw)} 条）。\n如需排序后顺序，"
                        "请先点「按 MIC 排序」再导出。")
            else:
                body = (f"{p.name}\n\n工作簿含两个工作表：\n"
                        f"· 默认顺序：{len(raw)} 条（预测时的原始顺序）\n"
                        f"· 排序后顺序：{len(ranked)} 条（按相同条件下的 MIC 升序，"
                        "含「组内排名」）")
            self.info.config(text="已导出 Excel")
            messagebox.showinfo("导出完成", body)
        except PermissionError:
            messagebox.showerror(
                "导出失败", f"文件被占用，无法写入：\n{p}\n\n请关闭该文件后重试。")
        except Exception:
            messagebox.showerror("导出失败", traceback.format_exc()[-600:])

    def _copy_table(self):
        """把当前表格按制表符复制到剪贴板，可直接粘进 Excel。"""
        items = self.tree.get_children()
        if not items:
            return
        lines = ["\t".join(self.cols)]
        for i in items:
            vals = self.tree.item(i, "values")
            lines.append("\t".join("" if v is None else str(v) for v in vals))
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        self.root.update()
        self.info.config(text=f"已复制 {len(items)} 行到剪贴板")

    def _detail(self, _e=None):
        sel = self.tree.selection()
        lines = ["选择结果查看依据。排名仅在菌株、环化、培养基和接种组相同的记录内比较。"]
        if sel and self.state["rows"] is not None:
            r = self.state["rows"].iloc[int(sel[0])]
            lines = [f"{r['ID']}   ·   {r['条件来源']}   ·   {r['预测模型']}   ·   {r['状态']}",
                     f"菌株：{display(r.Strain)}   ·   环化：{display(r.CyclizationType)}   ·   培养基：{display(r.Medium)}   ·   接种组：{display(r.cfuGroup)}",
                     display(r.get("说明"))]
            if self.aux.get():
                for name in ("总抗菌","抗细菌","抗革兰阳性","抗革兰阴性","抗真菌"):
                    key = "定性_" + name
                    if pd.notna(r.get(key)):
                        lines.append(f"{name}    概率 {r[key]:.3f}    校准阳性率 {r.get(key+'_校准','—')}    {r.get(key+'_可靠度','')}")
                if len(lines) == 3:
                    lines.append("没有可用的定性结果")
        self.dtxt.config(height=min(8, max(3, (self.root.winfo_height()-545)//23)) if self.aux.get() else 3)
        self.dtxt.config(state="normal")
        self.dtxt.delete("1.0", "end")
        self.dtxt.insert("1.0", "\n".join(lines))
        self.dtxt.config(state="disabled")

    # ══════════════════ 标注学习页 ══════════════════
    def _page_learn(self):
        tk, ttk = self.tk, self.ttk
        P = tk.Frame(self.body, bg=BG)
        self.pages["learn"] = P
        self._back_row(P, lambda: self._clear_learn())

        wrap, card = self._card(P, "什么时候需要标注学习")
        wrap.pack(fill="x", padx=16, pady=4)
        body = tk.Frame(card, bg=CARD)
        body.pack(fill="x", padx=12, pady=(0, 10))
        tk.Label(body, justify="left", bg=CARD, fg=INK,
                 font=(FONT_CJK, 10),
                 text="遇到训练集里没有的成环化学类型时，零标注的 R² 只有约 0.02，不可用；\n"
                      "用少量自有标注重训后即可使用。实测收益见下表。"
                 ).pack(anchor="w")

        mid = tk.Frame(body, bg=CARD)
        mid.pack(anchor="w", pady=6)
        tab = ttk.Treeview(mid, columns=("a", "b"), show="headings",
                           height=5, selectmode="none")
        tab.heading("a", text="新增标注数")
        tab.heading("b", text="该类型 R²")
        tab.column("a", width=150, anchor="center")
        tab.column("b", width=150, anchor="center")
        tab.pack()
        for i, (n, r) in enumerate((("0", "0.02（不可用）"), ("10", "0.147"),
                                    ("25", "0.248"), ("50", "0.334"))):
            tab.insert("", "end", values=(n, r), tags=("hl",) if i == 1 else ())
        tab.tag_configure("hl", background="#FFF4E6")

        tk.Label(body, justify="left", bg=CARD, fg="#C0622A",
                 font=(FONT_CJK, 9),
                 text="注：只把预测整体平移（不重训）仅能恢复 19–42% 的收益，故必须重训。"
                 ).pack(anchor="w")

        wrap2, card2 = self._card(
            P, "上传标注（CSV / Excel：SMILES, Strain, MIC_uM[，CyclizationType]）")
        wrap2.pack(fill="x", padx=16, pady=4)
        row = tk.Frame(card2, bg=CARD)
        row.pack(fill="x", padx=10, pady=(0, 10))
        self.learn_path = tk.StringVar(value="（未选择）")
        tk.Entry(row, textvariable=self.learn_path, width=74,
                 bg="#FBFDFF", fg=INK, bd=1, relief="solid").pack(
            side="left", padx=(0, 6))
        ttk.Button(row, text="浏览…", command=self._pick_learn).pack(
            side="left")

        bar = tk.Frame(P, bg=BG)
        bar.pack(fill="x", padx=16, pady=6)
        self.learn_btn = ttk.Button(bar, text="开始学习", command=self._learn)
        self.learn_btn.pack(side="left")
        self.learn_info = tk.Label(bar, text="", bg=BG, fg=INK2,
                                   font=(FONT_CJK, 10))
        self.learn_info.pack(side="left", padx=12)

        wrap3, card3 = self._card(P, "日志")
        wrap3.pack(fill="both", expand=True, padx=16, pady=(2, 10))
        self.learn_log = tk.Text(card3, height=9, wrap="word",
                                 font=("Consolas", 9), bg="#FBFDFF", fg=INK,
                                 bd=0, padx=8, pady=8)
        self.learn_log.pack(fill="both", expand=True)

    def _clear_learn(self):
        self.learn_path.set("（未选择）")
        self.learn_log.delete("1.0", "end")
        self.learn_info.config(text="已清空")

    def _pick_learn(self):
        from tkinter import filedialog
        f = filedialog.askopenfilename(
            filetypes=[("CSV/Excel", "*.csv *.xlsx *.xls"), ("全部", "*.*")])
        if f:
            self.learn_path.set(f)

    def _learn(self):
        from tkinter import messagebox
        import cpamp_tool as T
        f = self.learn_path.get()
        if not f or f == "（未选择）":
            messagebox.showwarning("提示", "请先选择标注文件")
            return
        self.learn_btn.config(state="disabled")
        self.run_btn.config(state="disabled")
        self.learn_log.delete("1.0", "end")
        self.learn_info.config(text="重训中，请勿关闭窗口…")

        def log(m):
            self.learn_log.insert("end", m + "\n")
            self.learn_log.see("end")

        def work():
            t0 = time.time()
            try:
                lab = T.load_labels(f)
                self.root.after(0, lambda: log(f"读入标注 {len(lab)} 条"))
                out = MODELS / f"finetuned_{time.strftime('%Y%m%d_%H%M%S')}.pkl"
                T.cmd_finetune(type("A", (), {
                    "labels": f, "out": str(out), "base": None})())
                dt = time.time() - t0
                self.root.after(0, self._reset_results)
                self.state["model"] = out
                remember_bundle(out)
                self.root.after(0, self._refresh_model_box)
                self.root.after(0, lambda: (
                    log(f"完成，用时 {dt:.0f} 秒"),
                    log(f"新模型已保存：{out.name}"),
                    log("已写入 models/active_model.txt，重启窗口后仍生效"),
                    self.model_lbl.config(text=f"当前模型：{out.name}"),
                    self.model_lbl_top.config(
                        text=f"当前模型：{out.name}"),
                    self.learn_info.config(
                        text=f"已保存并切换到 {out.name}（重启后仍生效）")))
            except Exception:
                tb = traceback.format_exc()[-1000:]
                self.root.after(0, lambda: (
                    log("失败：\n" + tb),
                    self.learn_info.config(text="失败")))
            finally:
                self.root.after(0, lambda: self.learn_btn.config(state="normal"))
                self.root.after(0, lambda: self.run_btn.config(state="normal"))
        threading.Thread(target=work, daemon=True).start()

    # ══════════════════ 诊断页 ══════════════════
    def _page_diag(self):
        tk, ttk = self.tk, self.ttk
        P = tk.Frame(self.body, bg=BG)
        self.pages["diag"] = P
        self._back_row(P, lambda: self._clear_diag())

        wrap, card = self._card(P, "① 数据格式要求（先按此格式处理数据，再上传）")
        wrap.pack(fill="x", padx=16, pady=4)
        tk.Label(card, justify="left", bg=CARD, fg=INK,
                 font=("Consolas", 9),
                 text="SMILES        分子结构（也认「结构」「分子」）\n"
                      "Strain        菌株名，需与训练集一致（也认「菌株」）\n"
                      "MIC_uM        实测 MIC，单位 µM（也认「MIC」）\n"
                      "CyclizationType  建议提供（环化类型），便于定位偏差来源"
                 ).pack(anchor="w", padx=12, pady=(0, 10))

        wrap2, card2 = self._card(P, "② 上传实测数据")
        wrap2.pack(fill="x", padx=16, pady=4)
        row = tk.Frame(card2, bg=CARD)
        row.pack(fill="x", padx=10, pady=(0, 10))
        self.diag_path = tk.StringVar(value="（未选择）")
        tk.Entry(row, textvariable=self.diag_path, width=74,
                 bg="#FBFDFF", fg=INK, bd=1, relief="solid").pack(
            side="left", padx=(0, 6))
        ttk.Button(row, text="浏览…", command=self._pick_diag).pack(
            side="left")

        tk.Label(P, justify="left", bg=BG, fg=INK2,
                 font=(FONT_CJK, 10),
                 text="③ 推荐顺序：  处理数据 → 诊断偏差 → （偏差大时）标注学习 → 再预测"
                 ).pack(anchor="w", padx=18, pady=(8, 2))

        bar = tk.Frame(P, bg=BG)
        bar.pack(fill="x", padx=16, pady=4)
        ttk.Button(bar, text="开始诊断", command=self._diag).pack(side="left")
        self.diag_info = tk.Label(bar, text="", bg=BG, fg=INK2,
                                  font=(FONT_CJK, 10))
        self.diag_info.pack(side="left", padx=12)

        wrap3, card3 = self._card(P, "④ 诊断结果")
        wrap3.pack(fill="both", expand=True, padx=16, pady=(2, 10))
        self.diag_out = tk.Text(card3, height=9, wrap="word",
                                font=("Consolas", 9), bg="#FBFDFF", fg=INK,
                                bd=0, padx=10, pady=8)
        self.diag_out.pack(fill="both", expand=True)

    def _clear_diag(self):
        self.diag_path.set("（未选择）")
        self.diag_out.delete("1.0", "end")
        self.diag_info.config(text="已清空")

    def _pick_diag(self):
        from tkinter import filedialog
        f = filedialog.askopenfilename(
            filetypes=[("CSV/Excel", "*.csv *.xlsx *.xls"), ("全部", "*.*")])
        if f:
            self.diag_path.set(f)

    def _diag(self):
        from tkinter import messagebox
        import numpy as np
        import cpamp_tool as T
        f = self.diag_path.get()
        if not f or f == "（未选择）":
            messagebox.showwarning("提示", "请先选择文件")
            return
        self.diag_info.config(text="计算中…")

        def work():
            try:
                from cpamp_predict_v2 import predict
                lab = T.load_labels(f)
                r = predict(lab, use_esm=True, calibrate=True, verbose=False,
                            bundle=self.state["model"])
                pred = pd.to_numeric(r.get("定量_log10uM"),
                                     errors="coerce").to_numpy(float)
                y = lab["y"].to_numpy(float)
                d = y - pred
                ok = np.isfinite(d)
                n = int(ok.sum())
                mu = float(d[ok].mean())
                txt = (f"可比较 {n} 条\n\n"
                       f"偏差（实测 − 预测）\n"
                       f"  均值 {mu:+.4f}   中位 {np.median(d[ok]):+.4f}"
                       f"   SD {d[ok].std():.4f}\n"
                       f"  平均绝对误差 {np.mean(np.abs(d[ok])):.4f} log\n\n")
                if abs(mu) >= 0.3:
                    txt += (f"⇒ 存在系统性偏差 {mu:+.2f} log"
                            f"（约 {10**mu:.1f} 倍）\n"
                            f"   建议：到「标注学习」用这份数据重训，再预测。")
                else:
                    txt += "⇒ 未见明显系统偏差（|偏差| < 0.3 log），可直接使用。"
                self.root.after(0, lambda: (
                    self.diag_out.delete("1.0", "end"),
                    self.diag_out.insert("1.0", txt),
                    self.diag_info.config(text="完成")))
            except Exception:
                tb = traceback.format_exc()[-800:]
                self.root.after(0, lambda: (
                    messagebox.showerror("诊断失败", tb),
                    self.diag_info.config(text="失败")))
        threading.Thread(target=work, daemon=True).start()


def _dep_check():
    """启动前检查关键依赖；缺失时给出可执行的修复命令。"""
    miss = []
    for mod, pkg in (("lightgbm", "lightgbm"), ("rdkit", "rdkit"),
                     ("numpy", "numpy"), ("pandas", "pandas"),
                     ("scipy", "scipy")):
        try:
            __import__(mod)
        except Exception:
            miss.append(pkg)
    if not miss:
        return True
    import tkinter as tk
    from tkinter import messagebox
    r = tk.Tk(); r.withdraw()
    msg = (
        "缺少依赖：" + "、".join(miss) + "\n\n"
        "当前解释器：\n  " + sys.executable + "\n\n"
        "请改用项目虚拟环境启动：\n"
        "  ..\\.venv\\Scripts\\python.exe cpamp_gui.py\n\n"
        "或直接双击项目里的「start.bat」。\n\n"
        "若虚拟环境也没装，执行：\n"
        "  ..\\.venv\\Scripts\\pip install " + " ".join(miss)
    )
    messagebox.showerror("依赖缺失", msg)
    r.destroy()
    return False

def main():
    import tkinter as tk
    if not _dep_check():
        return 2
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
