# Windows PowerShell version of run_all.sh  (run from the project root, venv activated)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\src"
foreach ($s in "stable","bursty","extreme","masked") { python experiments.py calibrate $s }
python experiments.py test
python experiments.py ablate
python experiments.py scale
python experiments.py spray
python experiments.py signif
python experiments.py memory
python make_report.py
Write-Host "Done. Figures/tables are in paper\figs and paper\tables; CSVs in results\."
