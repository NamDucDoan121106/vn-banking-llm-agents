# Manage Windows Task Scheduler job for daily real-time forward testing (15:15 Mon-Fri)
param(
    [ValidateSet("Status", "Install", "Uninstall")]
    [string]$Action = "Status",
    [string]$TaskName = "HOSE_AI_LiveBot_Daily",
    [string]$RunTime = "15:15"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RunnerScript = Join-Path $PSScriptRoot "run_live_bot_daily.ps1"

switch ($Action) {
    "Status" {
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($null -eq $task) {
            Write-Output "Task '$TaskName' is NOT installed. Run with -Action Install to register daily $RunTime (Mon-Fri) forward-test sync."
        } else {
            $info = Get-ScheduledTaskInfo -TaskName $TaskName
            Write-Output "Task '$TaskName' State=$($task.State) NextRun=$($info.NextRunTime) LastRun=$($info.LastRunTime) LastResult=$($info.LastTaskResult)"
        }
    }
    "Install" {
        $arg = "-NoProfile -ExecutionPolicy Bypass -File `"$RunnerScript`""
        $act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg -WorkingDirectory $RepoRoot
        $trig = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $RunTime
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
        Register-ScheduledTask -TaskName $TaskName -Action $act -Trigger $trig -Settings $settings -Description "Daily HOSE AI Multi-Agent Live Data Sync & Forward-Test Logger" -Force | Out-Null
        Write-Output "Installed scheduled task '$TaskName' -> runs '$RunnerScript' Mon-Fri at $RunTime."
    }
    "Uninstall" {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
        Write-Output "Uninstalled scheduled task '$TaskName'."
    }
}
