; Inno Setup script: turns dist\VisionLab into a Windows installer (VisionLab-Setup-<version>.exe).
; Build:  iscc /DAppVersion=1.0.0 packaging\installer.iss     (packaging\build.ps1 does this for you)

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{8E6C2F7A-5B1D-4C3E-9A7F-2D4B6E8C1A90}
AppName=VisionLab
AppVersion={#AppVersion}
AppVerName=VisionLab {#AppVersion}
AppPublisher=VisionLab
AppComments=Object detection studio for images, videos and webcams (Ultralytics YOLO)
; Per-user install: no administrator rights needed, updates replace this folder only.
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\VisionLab
DefaultGroupName=VisionLab
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\VisionLab.exe
SetupIconFile=..\assets\icons\app.ico
WizardStyle=modern
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=VisionLab-Setup-{#AppVersion}
#if FileExists(AddBackslash(SourcePath) + "..\LICENSE")
LicenseFile=..\LICENSE
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\VisionLab\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\VisionLab"; Filename: "{app}\VisionLab.exe"
Name: "{autodesktop}\VisionLab"; Filename: "{app}\VisionLab.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VisionLab.exe"; Description: "{cm:LaunchProgram,VisionLab}"; Flags: nowait postinstall skipifsilent

; Settings, history and exports live in %LOCALAPPDATA%\VisionLab and are kept on uninstall,
; so reinstalling or updating never loses the user's work.
