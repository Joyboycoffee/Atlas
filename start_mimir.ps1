Stop-Process -Name mimir -Force -ErrorAction SilentlyContinue
Stop-Process -Name jarvis -Force -ErrorAction SilentlyContinue
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:9878/shutdown' -TimeoutSec 2 -ErrorAction SilentlyContinue | Out-Null } catch {}
Start-Sleep -Milliseconds 800
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*mimir_tts_server.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 400

Copy-Item 'C:\Users\Gourav\Documents\GitHub\Mimir\rust_mimir\target\release\mimir.exe' -Destination 'C:\Users\Gourav\Documents\GitHub\Mimir\mimir.exe' -Force

$wmi = [wmiclass]"Win32_Process"
$res = $wmi.Create("C:\Users\Gourav\Documents\GitHub\Mimir\mimir.exe", "C:\Users\Gourav\Documents\GitHub\Mimir", $null)
if ($res.ReturnValue -eq 0) {
    Write-Output "Mimir launched successfully with PID $($res.ProcessId)"
} else {
    Write-Error "Failed to launch Mimir: return value $($res.ReturnValue)"
}
