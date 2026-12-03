param(
    [switch]$VerifyOnly
)

$TaskName = "MimirVoiceStartup"
$MimirDir = "C:\Users\Gourav\Documents\GitHub\Mimir"
$MimirExe = "$MimirDir\mimir.exe"
$UserId = "$env:USERDOMAIN\$env:USERNAME"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if ($VerifyOnly) {
    $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($t) {
        Write-Output "Task '$TaskName' registered | State=$($t.State) | RunLevel=$($t.Principal.RunLevel)"
    } else {
        Write-Output "Task '$TaskName' NOT registered yet."
    }
    exit 0
}

if (-not $isAdmin) {
    Write-Output "Requesting one-time Administrator approval to register elevated Mimir startup task..."
    $proc = Start-Process -FilePath "powershell.exe" -Verb RunAs -PassThru -Wait -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`""
    )
    exit $proc.ExitCode
}

$action = New-ScheduledTaskAction -Execute $MimirExe -WorkingDirectory $MimirDir
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
$principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null

# Remove legacy standard-user HKCU Run key so Windows never spawns an unprivileged duplicate
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
if (Get-ItemProperty -Path $runKey -Name "MimirVoice" -ErrorAction SilentlyContinue) {
    Remove-ItemProperty -Path $runKey -Name "MimirVoice" -Force -ErrorAction SilentlyContinue
    Write-Output "Removed legacy non-admin HKCU Run\MimirVoice entry."
}

# Relaunch elevated Mimir immediately via the new Highest-privilege task
Get-Process mimir -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 400
Start-ScheduledTask -TaskName $TaskName
Write-Output "Registered elevated Admin logon task '$TaskName' and launched Mimir as Administrator."
