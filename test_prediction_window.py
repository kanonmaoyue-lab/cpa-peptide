import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import tkinter as tk
import pandas as pd
from prediction_table import prepare, ranked_table, read_rows
from cpamp_gui import App, ROOT

class TestWindow(unittest.TestCase):
    def test_import_and_rank(self):
        table = "编号,结构,菌株,环化类型,培养基,cfuGroup,序列\n001,CC,A,opa,MHB,0,AG\n002,CCC,B,,,\u002c\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.csv"
            p.write_text(table, encoding="utf-8-sig")
            d = read_rows(p)
            d.to_excel(p.with_suffix(".xlsx"),index=False)
            pd.testing.assert_frame_equal(d, read_rows(p.with_suffix(".xlsx")))
        d = prepare(table, None, ["A","B"], ["OPA"])
        self.assertEqual(d.ID.tolist(), ["001","002"])
        self.assertEqual(d.CyclizationType.tolist(), ["OPA",""])
        self.assertTrue(pd.isna(d.cfuGroup.iloc[1]))
        self.assertEqual(d.cfuGroup.iloc[0],0)
        self.assertEqual(d.Seq.iloc[0],"AG")
        for bad in (table.replace(",0,",",5,"), "ID,SMILES\n1,CC", table.replace("001,CC","001,")):
            with self.assertRaises(ValueError):
                prepare(bad, None, [], [])
        x = pd.concat([d,d,d],ignore_index=True)
        x["定量_uM"] = [3,1,2,None,2,4]
        x["定性_总抗菌"] = [0,0,.1,0,.9,0]
        r = ranked_table(x)
        self.assertEqual(r["组内排名"].fillna(-1).tolist(), [1,1,3,1,2,-1])
        self.assertEqual(r["定性_总抗菌"].iloc[0],.1)

    def test_app(self):
        from openpyxl import load_workbook
        root = tk.Tk()
        self.addCleanup(root.destroy)
        errors = []
        root.report_callback_exception = lambda t,e,b: errors.append(str(e))
        app = App(root)
        root.update()
        root.geometry("1024x680")
        root.update()
        self.assertIn("OPA",app.cyc)
        self.assertGreater(app.tree.winfo_height(),60)
        print("Layout", root.winfo_geometry(),app.tree.winfo_geometry(),flush=True)
        demo = next((ROOT/"examples").glob("*.csv")) if (ROOT/"examples").exists() else ROOT/"测试数据_预测_精简.csv"
        smiles = read_rows(demo).SMILES.iloc[0]
        with tempfile.TemporaryDirectory() as tmp, patch("tkinter.messagebox.showerror",side_effect=lambda t,m: errors.append(m)):
            path = Path(tmp)/"in.csv"
            path.write_text(f"ID,SMILES,Strain,CyclizationType,cfuGroup,Medium\n001,{smiles},Acinetobacter baumannii,OPA,2,MHB\n002,{smiles},,AMD,,\n003,invalid,A,OPA,0,MHB\n",encoding="utf-8")
            with patch("tkinter.filedialog.askopenfilename",return_value=str(path)):
                app._import()
            root.update()
            self.assertFalse(app.controls.winfo_ismapped())
            d = app._input_frame()
            self.assertEqual(d.Strain.iloc[1],"")
            app.tabs[0].invoke()
            app.type_var.set("OPA")
            root.update()
            self.assertTrue(app.controls.winfo_ismapped())
            self.assertTrue((app._input_frame().CyclizationType=="OPA").all())
            self.assertEqual(app._input_frame().Strain.nunique(),1)
            app.tabs[1].invoke()
            app._run()
            root.update()
            w = root.grab_current()
            self.assertIsNotNone(w,errors)
            next(b for b in w.winfo_children() if b.winfo_class()=="TButton" and "确认" in b["text"]).invoke()
            limit = time.monotonic()+150
            def poll():
                if not app.state["busy"] or time.monotonic()>limit:
                    root.quit()
                else:
                    root.after(50,poll)
            root.after(50,poll)
            root.mainloop()
            root.update()
            self.assertFalse(errors,errors)
            raw = app.state["raw"]
            self.assertEqual(raw["定量_uM"].notna().tolist(),[True,False,False])
            self.assertEqual(raw["预测模型"].iloc[0],Path(app.state["model"]).name)
            print("OPA model",raw["新颖度_环化"].iloc[0],raw["预测模型"].iloc[0],flush=True)
            if Path(app.state["model"]).name == "finetuned_bundle.pkl":
                self.assertEqual(raw["新颖度_环化"].iloc[0],"已知")
            app.aux.set(True)
            app._detail()
            app._rank()
            root.update()
            self.assertNotIn("判定",app.cols)
            dest=Path(tmp)/"results.xlsx"
            app._save_xlsx(dest,raw,app.state["ranked"])
            wb=load_workbook(dest)
            self.assertEqual(len(wb.sheetnames),2)
            self.assertEqual(wb.worksheets[0]["A2"].value,"001")
            for sheet in wb:
                headers = [v.value for v in sheet[1]]
                self.assertEqual(sheet.cell(2,headers.index("条件来源")+1).value,"使用文件中的条件")
                self.assertEqual(sheet.cell(2,headers.index("CyclizationType")+1).value,"OPA")
                self.assertEqual(sheet.cell(2,headers.index("Strain")+1).value,"Acinetobacter baumannii")
            self.assertEqual(wb.worksheets[1].cell(2,headers.index("组内排名")+1).value,1)
            with patch("tkinter.filedialog.asksaveasfilename",return_value=str(Path(tmp)/"rows.csv")), patch("tkinter.messagebox.showinfo"):
                app._export()
            exported = pd.read_csv(Path(tmp)/"rows_排序后.csv",dtype={"ID":str})
            self.assertEqual(exported.ID.tolist(),["001","002","003"])
            self.assertEqual(exported["组内排名"].notna().sum(),1)
            wb.close()
            app._rank()
            self.assertEqual(app.state["result"].ID.tolist(),["001","002","003"])
            app._clear_predict()
            app.tabs[0].invoke()
            app.p_txt.insert("1.0", f"001,{smiles}\n002,{smiles}")
            app.type_var.set("OPA")
            root.update()
            app._run()
            root.update()
            w = root.grab_current()
            next(b for b in w.winfo_children() if b.winfo_class()=="TButton" and "确认" in b["text"]).invoke()
            limit = time.monotonic()+150
            root.after(50,poll)
            root.mainloop()
            root.update()
            self.assertFalse(errors, errors)
            app._rank()
            self.assertEqual(app.state["ranked"]["组内排名"].tolist(), [1,1])
            self.assertEqual(app.state["raw"]["CyclizationType"].tolist(), ["OPA","OPA"])
            app.med_var.set("CAMHB")
            self.assertIsNone(app.state["raw"])
            app._clear_predict()
            self.assertIsNone(app.state["raw"])
            self.assertFalse(errors,errors)

if __name__ == "__main__":
    unittest.main()
