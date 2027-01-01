; GALLOP Windows installer (Inno Setup 6).
;
; The CI workflow supplies MyAppVersion, PayloadDir and OutputDir. The payload
; directory contains the bundled standalone Python runtime, uv.exe, the helper
; scripts and the CI-built GALLOP wheel. Runtime dependencies (Torch, Triton,
; CUDA libraries) are downloaded during post-install provisioning.

#define MyAppName "GALLOP"
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0-dev"
#endif
#ifndef PayloadDir
  #define PayloadDir "..\..\dist\windows-installer\payload"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\windows-installer"
#endif

[Setup]
AppId={{D4B4A2DF-6B42-4E62-9D0A-2B5C1F7A9E10}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher=GALLOP
AppPublisherURL=https://github.com/mspillman/gallop
AppSupportURL=https://github.com/mspillman/gallop/issues
DefaultDirName={localappdata}\Programs\GALLOP
DefaultGroupName=GALLOP
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=GALLOP-Setup-{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=gallop.ico
SetupLogging=yes
UninstallDisplayName=GALLOP
UninstallDisplayIcon={app}\gallop.ico
LicenseFile=..\..\LICENSE
VersionInfoVersion={#MyAppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc"

[Icons]
Name: "{autoprograms}\GALLOP"; Filename: "{app}\env\Scripts\gallop-ui.exe"; WorkingDir: "{app}"; IconFilename: "{app}\gallop.ico"; Comment: "Launch GALLOP"
Name: "{autodesktop}\GALLOP"; Filename: "{app}\env\Scripts\gallop-ui.exe"; WorkingDir: "{app}"; IconFilename: "{app}\gallop.ico"; Comment: "Launch GALLOP"; Tasks: desktopicon

[Run]
Filename: "{app}\env\Scripts\gallop-ui.exe"; Description: "Launch GALLOP"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\env"
Type: filesandordirs; Name: "{app}\env.new"
Type: filesandordirs; Name: "{app}\env.old"
Type: filesandordirs; Name: "{app}\wheel"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\python"
Type: files; Name: "{app}\uv.exe"
Type: files; Name: "{app}\runtime.json"
Type: files; Name: "{app}\runtime.json.tmp"

[Code]
var
  ProfilePage: TInputOptionWizardPage;
  ProfileChoice: Integer;
  RuntimeForm: TSetupForm;
  RuntimePhaseLabel: TNewStaticText;
  RuntimeDetailLabel: TNewStaticText;
  RuntimeProgressBar: TNewProgressBar;
  RuntimeLogMemo: TNewMemo;
  RuntimeProgressFile: String;
  RuntimeLogPath: String;
  RuntimeStatus: String;
  RuntimeErrorText: String;
  RuntimeLastLogLine: Integer;
  RuntimeUpdating: Boolean;
  RuntimeTimerId: UINT_PTR;
  RuntimeTimerCallback: INT_PTR;
  LastDiskWarningApprovedMB: Int64;

function SetTimer(hWnd: HWND; nIDEvent: UINT_PTR; uElapse: UINT; lpTimerFunc: INT_PTR): UINT_PTR;
  external 'SetTimer@user32.dll stdcall';
function KillTimer(hWnd: HWND; uIDEvent: UINT_PTR): BOOL;
  external 'KillTimer@user32.dll stdcall';

function HasCommandLineSwitch(const Switch: String): Boolean;
var
  Index: Integer;
begin
  Result := False;
  for Index := 1 to ParamCount do
  begin
    if (CompareText(ParamStr(Index), Switch) = 0) or
       (CompareText(Copy(ParamStr(Index), 1, Length(Switch) + 1), Switch + '=') = 0) then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

function ParseKeyValue(const Lines: TArrayOfString; const Key: String): String;
var
  Index: Integer;
  Line: String;
  Prefix: String;
begin
  Result := '';
  Prefix := Key + '=';
  for Index := 0 to GetArrayLength(Lines) - 1 do
  begin
    Line := Lines[Index];
    if Pos(Prefix, Line) = 1 then
    begin
      Result := Copy(Line, Length(Prefix) + 1, Length(Line));
      Exit;
    end;
  end;
end;

function FreeSpaceMB(const Path: String): Int64;
var
  FreeBytes, TotalBytes: Int64;
  CheckPath: String;
begin
  Result := -1;
  CheckPath := ExtractFileDrive(Path);
  if CheckPath = '' then
    CheckPath := Path;
  if (Length(CheckPath) = 2) and (Copy(CheckPath, 2, 1) = ':') then
    CheckPath := CheckPath + '\';
  if GetSpaceOnDisk64(CheckPath, FreeBytes, TotalBytes) then
    Result := FreeBytes div 1048576;
end;

function CountLogLines(const LogPath: String): Integer;
var
  Lines: TArrayOfString;
begin
  if LoadStringsFromFile(LogPath, Lines) then
    Result := GetArrayLength(Lines)
  else
    Result := 0;
end;

procedure DiskRequirements(const ProfileId: String; var RecommendedMB, HardMB, CacheMB: Int64);
begin
  if ProfileId = 'cpu' then
  begin
    RecommendedMB := 2048;
    HardMB := 1536;
    CacheMB := 1024;
  end
  else if Copy(ProfileId, 1, 10) = 'gpu-legacy' then
  begin
    RecommendedMB := 8192;
    HardMB := 6144;
    CacheMB := 3072;
  end
  else
  begin
    RecommendedMB := 10240;
    HardMB := 8192;
    CacheMB := 3072;
  end;
end;

function ConfirmDiskSpace(const ProfileId: String): Boolean;
var
  RecommendedMB, HardMB, CacheMB: Int64;
  TargetFreeMB, CacheFreeMB: Int64;
  TargetDrive, CacheDrive: String;
  TargetLow, CacheLow: Boolean;
  MessageText: String;
  TargetFreeText: String;
begin
  Result := True;
  DiskRequirements(ProfileId, RecommendedMB, HardMB, CacheMB);
  if (LastDiskWarningApprovedMB > 0) and
     (LastDiskWarningApprovedMB >= RecommendedMB) then
    Exit;

  TargetFreeMB := FreeSpaceMB(ExpandConstant('{app}'));
  CacheFreeMB := FreeSpaceMB(ExpandConstant('{localappdata}'));
  TargetDrive := ExtractFileDrive(ExpandConstant('{app}'));
  CacheDrive := ExtractFileDrive(ExpandConstant('{localappdata}'));

  if (TargetFreeMB < 0) and (CacheFreeMB < 0) then
    Exit;

  TargetLow := (TargetFreeMB >= 0) and (TargetFreeMB < RecommendedMB);
  CacheLow := (CacheFreeMB >= 0) and (TargetDrive <> CacheDrive) and
    (CacheFreeMB < CacheMB);
  if not (TargetLow or CacheLow) then
    Exit;

  MessageText := '';
  if TargetLow then
  begin
    if TargetFreeMB < HardMB then
      MessageText := 'WARNING: low disk space for the selected GALLOP runtime.'
    else
      MessageText := 'Disk space warning for the selected GALLOP runtime.';
    if TargetFreeMB >= 0 then
      TargetFreeText := IntToStr(TargetFreeMB) + ' MB'
    else
      TargetFreeText := 'unknown';
    MessageText := MessageText + #13#10 + #13#10 +
      'Profile: ' + ProfileId + #13#10 +
      'Recommended free space: about ' + IntToStr(RecommendedMB div 1024) + ' GB' +
      ' (' + IntToStr(RecommendedMB) + ' MB)' + #13#10 +
      'Free space on target drive ' + TargetDrive + ': ' + TargetFreeText;
  end;
  if CacheLow then
  begin
    if MessageText <> '' then
      MessageText := MessageText + #13#10 + #13#10;
    MessageText := MessageText +
      'The uv download cache is on ' + CacheDrive + ', which has ' +
      IntToStr(CacheFreeMB) + ' MB free.' + #13#10 +
      'Recommended cache free space: at least ' + IntToStr(CacheMB) + ' MB.';
  end;
  MessageText := MessageText + #13#10 + #13#10 +
    'Downloading the CUDA/Torch wheels can take several GB. The installer can ' +
    'continue anyway, but it may fail if a drive fills up.' + #13#10 + #13#10 +
    'Continue anyway?';

  Result := MsgBox(MessageText, mbConfirmation, MB_YESNO) = IDYES;
  if Result then
    LastDiskWarningApprovedMB := RecommendedMB;
end;

function PhaseCaption(const Phase: String): String;
begin
  if Phase = 'starting' then
    Result := 'Starting runtime installation...'
  else if Phase = 'venv' then
    Result := 'Creating private Python environment...'
  else if Phase = 'resolving' then
    Result := 'Resolving Python packages...'
  else if Phase = 'downloading' then
    Result := 'Downloading Torch/Triton/CUDA packages...'
  else if Phase = 'installing' then
    Result := 'Installing Python packages...'
  else if Phase = 'retrying' then
    Result := 'Download interrupted - retrying...'
  else if Phase = 'finalising' then
    Result := 'Finalising installation...'
  else if Phase = 'complete' then
    Result := 'Installation complete.'
  else if Phase = 'failed' then
    Result := 'Installation failed.'
  else
    Result := Phase;
end;

procedure RuntimeFormCloseQuery(Sender: TObject; var CanClose: Boolean);
begin
  CanClose := False;
end;

procedure CreateRuntimeForm;
var
  LeftMargin, ContentWidth, LabelTop: Integer;
begin
  RuntimeForm := CreateCustomForm(640, 430, False, False);
  RuntimeForm.Caption := 'Installing GALLOP runtime';
  RuntimeForm.CenterOnShow := True;
  RuntimeForm.OnCloseQuery := @RuntimeFormCloseQuery;

  LeftMargin := ScaleX(16);
  ContentWidth := RuntimeForm.ClientWidth - ScaleX(32);

  RuntimePhaseLabel := TNewStaticText.Create(RuntimeForm);
  RuntimePhaseLabel.Left := LeftMargin;
  RuntimePhaseLabel.Top := ScaleY(14);
  RuntimePhaseLabel.Width := ContentWidth;
  RuntimePhaseLabel.AutoSize := False;
  RuntimePhaseLabel.WordWrap := True;
  RuntimePhaseLabel.Caption := 'Starting runtime installation...';
  RuntimePhaseLabel.Parent := RuntimeForm;
  RuntimePhaseLabel.AdjustHeight;

  LabelTop := RuntimePhaseLabel.Top + RuntimePhaseLabel.Height + ScaleY(6);
  RuntimeDetailLabel := TNewStaticText.Create(RuntimeForm);
  RuntimeDetailLabel.Left := LeftMargin;
  RuntimeDetailLabel.Top := LabelTop;
  RuntimeDetailLabel.Width := ContentWidth;
  RuntimeDetailLabel.AutoSize := False;
  RuntimeDetailLabel.WordWrap := True;
  RuntimeDetailLabel.Height := ScaleY(34);
  RuntimeDetailLabel.Caption := 'Preparing...';
  RuntimeDetailLabel.Parent := RuntimeForm;

  RuntimeProgressBar := TNewProgressBar.Create(RuntimeForm);
  RuntimeProgressBar.Left := LeftMargin;
  RuntimeProgressBar.Top := RuntimeDetailLabel.Top + RuntimeDetailLabel.Height + ScaleY(8);
  RuntimeProgressBar.Width := ContentWidth;
  RuntimeProgressBar.Height := ScaleY(18);
  RuntimeProgressBar.Min := 0;
  RuntimeProgressBar.Max := 100;
  RuntimeProgressBar.Position := 0;
  RuntimeProgressBar.State := npbsNormal;
  RuntimeProgressBar.Parent := RuntimeForm;

  RuntimeLogMemo := TNewMemo.Create(RuntimeForm);
  RuntimeLogMemo.Left := LeftMargin;
  RuntimeLogMemo.Top := RuntimeProgressBar.Top + RuntimeProgressBar.Height + ScaleY(8);
  RuntimeLogMemo.Width := ContentWidth;
  RuntimeLogMemo.Height := RuntimeForm.ClientHeight - RuntimeLogMemo.Top - ScaleY(16);
  RuntimeLogMemo.ScrollBars := ssVertical;
  RuntimeLogMemo.WordWrap := False;
  RuntimeLogMemo.ReadOnly := True;
  RuntimeLogMemo.Parent := RuntimeForm;

  RuntimeForm.Show;
  RuntimeForm.BringToFront;
  RuntimeForm.Refresh;
end;

procedure UpdateRuntimeProgress;
var
  Lines: TArrayOfString;
  LogLines: TArrayOfString;
  Status, Phase, PercentText, MessageText, ErrorText: String;
  Percent, Index, LogCount: Integer;
begin
  if LoadStringsFromLockedFile(RuntimeProgressFile, Lines) then
  begin
    Status := ParseKeyValue(Lines, 'status');
    Phase := ParseKeyValue(Lines, 'phase');
    PercentText := ParseKeyValue(Lines, 'percent');
    MessageText := ParseKeyValue(Lines, 'message');
    ErrorText := ParseKeyValue(Lines, 'error');
    if Status <> '' then
      RuntimeStatus := Status;
    if ErrorText <> '' then
      RuntimeErrorText := ErrorText;
    if Phase <> '' then
      RuntimePhaseLabel.Caption := PhaseCaption(Phase);
    if MessageText <> '' then
      RuntimeDetailLabel.Caption := Copy(MessageText, 1, 160);
    Percent := StrToIntDef(PercentText, RuntimeProgressBar.Position);
    if Percent < 0 then
      Percent := 0;
    if Percent > 100 then
      Percent := 100;
    RuntimeProgressBar.Position := Percent;
    if Status = 'error' then
      RuntimeProgressBar.State := npbsError;
  end;
  if LoadStringsFromLockedFile(RuntimeLogPath, LogLines) then
  begin
    LogCount := GetArrayLength(LogLines);
    if LogCount > RuntimeLastLogLine then
    begin
      for Index := RuntimeLastLogLine to LogCount - 1 do
        RuntimeLogMemo.Lines.Add(LogLines[Index]);
      RuntimeLastLogLine := LogCount;
      while RuntimeLogMemo.Lines.Count > 700 do
        RuntimeLogMemo.Lines.Delete(0);
      RuntimeLogMemo.SelStart := Length(RuntimeLogMemo.Text);
      RuntimeLogMemo.SelLength := 0;
    end;
  end;
  RuntimeForm.Refresh;
end;

procedure RuntimeTimerProc(Arg1: HWND; Arg2: UINT; Arg3: UINT_PTR; Arg4: DWORD);
begin
  if RuntimeUpdating then
    UpdateRuntimeProgress;
end;

procedure InitializeWizard;
begin
  ProfilePage := CreateInputOptionPage(
    wpSelectDir,
    'Hardware profile',
    'Choose how GALLOP should select its GPU runtime',
    'Automatic detection queries the NVIDIA driver directly without requiring nvidia-smi on PATH. GPU installs typically need around 10 GB free disk space (including the download cache); CPU-only needs around 2 GB.',
    True,
    False
  );
  ProfilePage.Add('Detect automatically (recommended)');
  ProfilePage.Add('CPU only');
  ProfilePage.Values[0] := True;
  ProfileChoice := 0;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  DiskProfile: String;
begin
  Result := True;
  if CurPageID = ProfilePage.ID then
  begin
    ProfileChoice := ProfilePage.SelectedValueIndex;
    LastDiskWarningApprovedMB := 0;
    if ProfileChoice = 1 then
      DiskProfile := 'cpu'
    else
      DiskProfile := 'auto';
    if not ConfirmDiskSpace(DiskProfile) then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  OutputFile, Params, DetectedProfile, DisplayName, Reason, NeedsManual: String;
  Lines: TArrayOfString;
  LogPath: String;
  RecommendedMB, HardMB, CacheMB, TargetFreeMB: Int64;
  RuntimeSucceeded, ExecOK: Boolean;
begin
  if CurStep <> ssPostInstall then
    Exit;

  if HasCommandLineSwitch('/SKIPRUNTIME') then
  begin
    Log('Skipping runtime provisioning because /SKIPRUNTIME was specified.');
    Exit;
  end;

  if ProfileChoice = 1 then
  begin
    DetectedProfile := 'cpu';
    DisplayName := 'CPU only';
    Reason := 'CPU-only profile selected by the user.';
  end
  else
  begin
    OutputFile := ExpandConstant('{tmp}\gallop-detect.txt');
    DeleteFile(OutputFile);
    Params := '"' + ExpandConstant('{app}\tools\detect_profile.py') +
      '" --format lines --output "' + OutputFile + '"';
    if not Exec(
      ExpandConstant('{app}\python\python.exe'),
      Params,
      ExpandConstant('{app}'),
      SW_HIDE,
      ewWaitUntilTerminated,
      ResultCode
    ) or (ResultCode <> 0) then
    begin
      MsgBox(
        'GALLOP could not run hardware detection. The CPU-only profile will be used; you can override the profile later.',
        mbError,
        MB_OK
      );
      DetectedProfile := 'cpu';
      DisplayName := 'CPU only';
      Reason := 'Hardware detection failed.';
    end
    else if not LoadStringsFromFile(OutputFile, Lines) then
    begin
      MsgBox(
        'GALLOP could not read hardware detection output. The CPU-only profile will be used.',
        mbError,
        MB_OK
      );
      DetectedProfile := 'cpu';
      DisplayName := 'CPU only';
      Reason := 'Hardware detection output was missing.';
    end
    else
    begin
      DetectedProfile := ParseKeyValue(Lines, 'profile');
      DisplayName := ParseKeyValue(Lines, 'display_name');
      Reason := ParseKeyValue(Lines, 'reason');
      NeedsManual := ParseKeyValue(Lines, 'needs_manual_override');
      if (DetectedProfile = '') or (NeedsManual = 'true') then
      begin
        MsgBox(
          Reason + #13#10 + #13#10 +
          'The CPU-only profile will be used. Update the NVIDIA driver and rerun the installer to enable GPU acceleration.',
          mbError,
          MB_OK
        );
        DetectedProfile := 'cpu';
        DisplayName := 'CPU only';
      end;
    end;
  end;

  DiskRequirements(DetectedProfile, RecommendedMB, HardMB, CacheMB);
  TargetFreeMB := FreeSpaceMB(ExpandConstant('{app}'));
  if not ConfirmDiskSpace(DetectedProfile) then
    RaiseException('GALLOP installation paused because of low disk space. Free up space and rerun the installer.');

  if (ProfileChoice = 0) and (DetectedProfile <> 'cpu') then
  begin
    if MsgBox(
      'Detected GPU profile: ' + DisplayName + #13#10 +
      'Profile id: ' + DetectedProfile + #13#10 +
      'Recommended free disk space: about ' + IntToStr(RecommendedMB div 1024) + ' GB' + #13#10 +
      'Free space on target drive: ' + IntToStr(TargetFreeMB) + ' MB' + #13#10 + #13#10 +
      Reason + #13#10 + #13#10 +
      'GALLOP will download and install this runtime now. Continue?',
      mbConfirmation,
      MB_YESNO
    ) = IDNO then
    begin
      MsgBox(
        'GPU profile installation was cancelled; the CPU-only profile will be used instead.',
        mbInformation,
        MB_OK
      );
      DetectedProfile := 'cpu';
      DisplayName := 'CPU only';
    end;
  end;

  LogPath := ExpandConstant('{app}\logs\install.log');
  RuntimeLogPath := LogPath;
  RuntimeProgressFile := ExpandConstant('{app}\logs\progress.txt');
  ForceDirectories(ExpandConstant('{app}\logs'));
  DeleteFile(RuntimeProgressFile);
  RuntimeLastLogLine := CountLogLines(LogPath);
  RuntimeStatus := 'starting';
  RuntimeErrorText := '';

  Params := '"' + ExpandConstant('{app}\tools\setup_runtime.py') +
    '" --app-dir "' + ExpandConstant('{app}') + '"' +
    ' --profile ' + DetectedProfile +
    ' --log "' + LogPath + '"';

  CreateRuntimeForm;
  RuntimeUpdating := False;
  RuntimeSucceeded := False;
  ExecOK := False;
  ResultCode := -1;
  RuntimeTimerId := 0;
  try
    RuntimeTimerCallback := CreateCallback(@RuntimeTimerProc);
    RuntimeTimerId := SetTimer(0, 0, 200, RuntimeTimerCallback);
    RuntimeUpdating := True;
    RuntimeForm.Refresh;
    try
      ExecOK := Exec(
        ExpandConstant('{app}\python\python.exe'),
        Params,
        ExpandConstant('{app}'),
        SW_HIDE,
        ewWaitUntilTerminated,
        ResultCode
      );
      if not ExecOK then
        RuntimeErrorText := 'Could not start or wait for the runtime installer process.';
    finally
      RuntimeUpdating := False;
      if RuntimeTimerId <> 0 then
      begin
        KillTimer(0, RuntimeTimerId);
        RuntimeTimerId := 0;
      end;
    end;
    UpdateRuntimeProgress;
    if not ExecOK then
      RuntimeStatus := 'error';
    RuntimeSucceeded := ExecOK and (ResultCode = 0) and (RuntimeStatus = 'success');
    if (not RuntimeSucceeded) and (RuntimeErrorText = '') then
      RuntimeErrorText := 'Runtime installer exited with code ' + IntToStr(ResultCode) + '.';
  finally
    RuntimeUpdating := False;
    RuntimeForm.Hide;
    RuntimeForm.Free;
  end;

  if not RuntimeSucceeded then
  begin
    if RuntimeErrorText = '' then
      RuntimeErrorText := 'Unknown error.';
    if MsgBox(
      'GALLOP could not finish installing its runtime.' + #13#10 + #13#10 +
      Copy(RuntimeErrorText, 1, 600) + #13#10 + #13#10 +
      'See the log for details:' + #13#10 + LogPath + #13#10 + #13#10 +
      'Open the log file now?',
      mbError,
      MB_YESNO
    ) = IDYES then
      ShellExecAsOriginalUser('open', LogPath, '', '', SW_SHOWNORMAL, ewNoWait, ResultCode);
    RaiseException('GALLOP runtime installation failed. See log: ' + LogPath);
  end
  else
    Log('GALLOP runtime installed successfully using profile ' + DetectedProfile);
end;
