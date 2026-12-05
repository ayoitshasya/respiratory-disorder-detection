import win32com.client, os, shutil
src = r"D:\respiratory-disorder-detection-main\excp_assignments\Task10_Data_Recording_Template.xlsx"
tmp = r"C:\Users\somin\AppData\Local\Temp\claude\d--respiratory-disorder-detection-main\7ce0b09f-a2ae-44f3-aae5-8cf507a42a11\scratchpad\t10_selftest.xlsx"
shutil.copy(src, tmp)
xl = win32com.client.DispatchEx("Excel.Application")
xl.Visible = False
xl.DisplayAlerts = False
try:
    wb = xl.Workbooks.Open(tmp)
    def put(sheet, row, vals, col=3):
        for i, v in enumerate(vals):
            wb.Worksheets(sheet).Cells(row, col + i).Value = v
    put("HM-1", 12, [3.30, 3.29, 6.4, 9.0])      # pass
    put("HM-1", 13, [3.40, 3.29, 6.4, 60])       # fail (DC 3.03 %, ripple 60)
    put("HM-4", 12, [0.33, 0.5])                  # pass; margin check
    put("HM-7", 12, [0.04, 55, 150])              # I_avg
    put("HM-11", 12, ["S01", 97, 98, 72, 74])
    put("HM-12", 12, [150, 590, 88.5, 1200, 300])
    put("SM-1", 12, ["ens", 700, 1000, 380, 771])
    put("SM-3", 12, ["Normal", 500, 771])
    put("SM-9", 12, ["case1", 1.2, 200, 1.0, 1.0])
    xl.Calculate()
    def dump(sheet, rows, cols):
        ws = wb.Worksheets(sheet)
        for r in rows:
            print(sheet, r, [ws.Cells(r, c).Value for c in cols])
    dump("HM-1", (12, 13), range(3, 12)); dump("HM-4", (12,), range(3, 9)); dump("HM-7", (12,), range(3, 12))
    dump("HM-12", (12,), range(3, 15)); dump("SM-1", (12,), range(3, 12)); dump("SM-3", (12,), range(3, 8)); dump("SM-9", (12,), range(3, 12))
    # verdicts and error scan
    errs = 0
    for ws in wb.Worksheets:
        ur = ws.UsedRange
        for row in ur.Rows:
            for cell in row.Cells:
                v = cell.Value
                if isinstance(v, int) and v < 0 and v in (-2146826281, -2146826246, -2146826259, -2146826252, -2146826265, -2146826288, -2146826273):
                    errs += 1
                    print("ERR", ws.Name, cell.Address)
    print("error cells:", errs)
    sm = wb.Worksheets("Summary")
    for r in range(2, 8):
        print([sm.Cells(r, c).Value for c in (1, 5)])
    wb.Close(False)
finally:
    xl.Quit()
