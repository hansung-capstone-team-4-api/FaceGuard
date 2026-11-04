; Uninstall (not an update): remove what the app left outside its install folder.
; Models are re-downloadable; the gallery (%APPDATA%\FaceGuard) holds the user's photos and stays.
!macro customUnInstall
  ${ifNot} ${isUpdated}
    RMDir /r "$LOCALAPPDATA\FaceGuard"
    RMDir /r "$LOCALAPPDATA\faceguard-updater"
    RMDir /r "$TEMP\faceguard"
    RMDir /r "$TEMP\faceguard-paste"
  ${endIf}
!macroend
