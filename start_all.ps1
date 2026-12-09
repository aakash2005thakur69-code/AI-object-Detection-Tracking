$be = Start-Process .\venv\Scripts\python.exe -ArgumentList "run_backend.py" -NoNewWindow -PassThru
Start-Job { Start-Sleep 6; Start-Process chrome "http://localhost:5173" } | Out-Null
try { Set-Location frontend; npm run dev } finally { Stop-Process -Id $be.Id -ErrorAction SilentlyContinue; Set-Location .. }
