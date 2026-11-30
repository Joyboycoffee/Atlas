Stop-Process -Name jarvis -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 600
Copy-Item 'C:\Users\Gourav\Documents\GitHub\Atlas\rust_atlas\target\release\jarvis.exe' -Destination 'C:\Users\Gourav\Documents\GitHub\Atlas\jarvis.exe' -Force

$wmi = [wmiclass]"Win32_Process"
$res = $wmi.Create("C:\Users\Gourav\Documents\GitHub\Atlas\jarvis.exe", "C:\Users\Gourav\Documents\GitHub\Atlas", $null)
if ($res.ReturnValue -eq 0) {
    Write-Output "Jarvis launched successfully with PID $($res.ProcessId)"
} else {
    Write-Error "Failed to launch Jarvis: return value $($res.ReturnValue)"
}
