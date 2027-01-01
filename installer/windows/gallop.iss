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
SetupLogging=yes
UninstallDisplayName=GALLOP
LicenseFile=..\..\LICENSE
VersionInfoVersion={#MyAppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc"

[Icons]
Name: "{autoprograms}\GALLOP"; Filename: "{app}\env\Scripts\gallop-ui.exe"; WorkingDir: "{app}"; Comment: "Launch GALLOP"
Name: "{autodesktop}\GALLOP"; Filename: "{app}\env\Scripts\gallop-ui.exe"; WorkingDir: "{app}"; Comment: "Launch GALLOP"; Tasks: desktopicon

[Run]
Filename: "{app}\env\Scripts\gallop-ui.exe"; Description: "Launch GALLOP"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\env"
Type: filesandordirs; Name: "{app}\wheel"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\python"
Type: files; Name: "{app}\uv.exe"
Type: files; Name: "{app}\runtime.json"

[Code]
var
  ProfilePage: TInputOptionWizardPage;
  ProfileChoice: Integer;
  RuntimeProgressPage: TOutputProgressWizardPage;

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

function ParseDetectValue(const Lines: TArrayOfString; const Key: String): String;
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

procedure InitializeWizard;
begin
  ProfilePage := CreateInputOptionPage(
    wpSelectDir,
    'Hardware profile',
    'Choose how GALLOP should select its GPU runtime',
    'Automatic detection queries the NVIDIA driver directly without requiring nvidia-smi on PATH. CPU-only skips the multi-GB GPU download.',
    True,
    False
  );
  ProfilePage.Add('Detect automatically (recommended)');
  ProfilePage.Add('CPU only');
  ProfilePage.Values[0] := True;
  ProfileChoice := 0;

  RuntimeProgressPage := CreateOutputProgressPage(
    'Installing GALLOP runtime',
    'Downloading and installing the selected PyTorch, Triton and GALLOP packages. This can take several minutes on a slow connection.'
  );
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = ProfilePage.ID then
    ProfileChoice := ProfilePage.SelectedValueIndex;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  OutputFile: String;
  Params: String;
  Lines: TArrayOfString;
  DetectedProfile: String;
  DisplayName: String;
  Reason: String;
  NeedsManual: String;
  LogPath: String;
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
      DetectedProfile := ParseDetectValue(Lines, 'profile');
      DisplayName := ParseDetectValue(Lines, 'display_name');
      Reason := ParseDetectValue(Lines, 'reason');
      NeedsManual := ParseDetectValue(Lines, 'needs_manual_override');
      if (DetectedProfile = '') or (NeedsManual = 'true') then
      begin
        if not InputQuery(
          'Manual profile selection',
          Reason + #13#10 + #13#10 +
          'Enter a profile id (for example cpu, gpu-latest-cu132, or gpu-legacy-cu126):',
          DetectedProfile
        ) then
          DetectedProfile := 'cpu';
        if DetectedProfile = '' then
          DetectedProfile := 'cpu';
      end;
    end;
  end;

  if (ProfileChoice = 0) and (DetectedProfile <> 'cpu') then
  begin
    if MsgBox(
      'Detected GPU profile: ' + DisplayName + #13#10 +
      'Profile id: ' + DetectedProfile + #13#10 + #13#10 +
      Reason + #13#10 + #13#10 +
      'GALLOP will download and install this runtime now. Continue?',
      mbConfirmation,
      MB_YESNO
    ) = IDNO then
    begin
      if not InputQuery(
        'Profile override',
        'Enter an alternate profile id (or cpu):',
        DetectedProfile
      ) then
        DetectedProfile := 'cpu';
      if DetectedProfile = '' then
        DetectedProfile := 'cpu';
    end;
  end;

  LogPath := ExpandConstant('{app}\logs\install.log');
  Params := '"' + ExpandConstant('{app}\tools\setup_runtime.py') +
    '" --app-dir "' + ExpandConstant('{app}') + '"' +
    ' --profile ' + DetectedProfile +
    ' --log "' + LogPath + '"';

  RuntimeProgressPage.Show;
  try
    RuntimeProgressPage.SetProgress(0, 1);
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
        'GALLOP could not finish installing its runtime.' + #13#10 + #13#10 +
        'See the log for details:' + #13#10 + LogPath + #13#10 + #13#10 +
        'You can rerun the installer to retry; user workspaces are not removed.',
        mbError,
        MB_OK
      );
    end
    else
    begin
      RuntimeProgressPage.SetProgress(1, 1);
      Log('GALLOP runtime installed successfully using profile ' + DetectedProfile);
    end;
  finally
    RuntimeProgressPage.Hide;
  end;
end;
