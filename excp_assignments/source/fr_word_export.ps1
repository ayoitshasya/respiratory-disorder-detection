param(
  [Parameter(Mandatory=$true)][string]$Docx,
  [string]$Pdf = "",
  [switch]$Update
)
# Opens the report in Word, updates all fields (TOC, lists of figures/tables, page numbers), optionally saves the docx and exports a PDF.
$ErrorActionPreference = "Stop"
# C: is almost full on this machine: keep Word's temporary files on D:
$wt = Join-Path "D:\pulmoscan_tools" "tmp\word"
New-Item -ItemType Directory -Force $wt | Out-Null
$env:TEMP = $wt; $env:TMP = $wt
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try { $w.Options.SaveInterval = 0; $w.Options.CreateBackup = $false; $w.Options.AllowFastSave = $false } catch {}
try {
  $d = $w.Documents.Open($Docx, $false, $false)
  if ($Update) {
    $d.Repaginate()
    foreach ($t in $d.TablesOfContents) { $t.Update() }
    foreach ($t in $d.TablesOfFigures) { $t.Update() }
    $d.Fields.Update() | Out-Null
    foreach ($t in $d.TablesOfContents) { $t.Update() }
    foreach ($t in $d.TablesOfFigures) { $t.Update() }
    $d.Repaginate()
    $d.Save()
  }
  $pages = $d.ComputeStatistics(2)
  Write-Output "PAGES=$pages"
  if ($Pdf -ne "") { $d.ExportAsFixedFormat($Pdf, 17) ; Write-Output "PDF=$Pdf" }
  $d.Close($false)
} finally {
  $w.Quit()
}
