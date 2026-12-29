================================================================
 PolyglotSTT  v1.7  -  offline update  (upgrades v1.6.3)
================================================================

WHAT THIS IS
------------
A complete, self-contained update for PolyglotSTT. It carries the
v1.7 source code, every Python dependency wheel, a portable
Python 3.11 runtime and the two Cohere Transcribe 2 models, so the
target PC needs NO internet access.

WHAT'S NEW IN v1.7
------------------
New engine: Cohere Transcribe 2 (2B) and Cohere Transcribe 2 Nano
(450M), selectable in Live, Note, SRT File and Import. 14 languages
(en fr de it es pt el nl pl zh ja ko vi ar), punctuation,
capitalisation and word-level timestamps, transcription only.

Both are bundled here:
  cohere-transcribe-2.0-Q8_0.gguf        2.35 GB  (default, best)
  cohere-transcribe-2.0-nano-Q8_0.gguf   528 MB   (fast, light)

HOW TO INSTALL (offline PC)
---------------------------
1. Copy this folder to the offline PC. Keep the folder structure
   (payload\ must sit next to apply_offline_update.bat).

2. Close PolyglotSTT if it is running.

3. Double-click  apply_offline_update.bat

   If it does not find the install by itself (it looks next to the
   package, one level up and in sibling folders), pass the path:

       apply_offline_update.bat "D:\Apps\PolyglotSTT"

4. Wait for "Update finished". Start the app with run.bat. The
   window shows v1.7 and "Cohere Transcribe 2" in the engine menu.

FIRST USE OF COHERE
-------------------
Live:  Setup -> Engine: Cohere Transcribe 2 -> Model: Q8_0 or Nano
       (Nano Q8_0 is the fast default for most PCs)
Note / SRT / Import: same engine menu on each tab.
Models already present are used directly - nothing is downloaded.

WHAT IS KEPT ON THE TARGET PC
-----------------------------
  moonshine_config.json   your settings (backed up first as
                          moonshine_config.pre-1.7.json)
  models_cache\           all your other engines and models
  notes_audio\, logs\, cache\

Nothing outside the PolyglotSTT folder is touched. No admin rights
and no installer are needed.

WHAT'S IN THE PACKAGE
---------------------
  apply_offline_update.bat   the one-click updater
  readme.txt                 this file
  payload\source\            v1.7 program files
  payload\wheels\            every dependency wheel (~500 MB)
  payload\python\            portable Python 3.11 runtime
  payload\models\cohere-transcribe-2\   the two Cohere GGUFs

TROUBLESHOOTING
---------------
* "target is not a PolyglotSTT folder"
  Pass the correct path as the first argument (see step 3).
* Antivirus blocks the files
  Allow the extracted folder, then re-run the updater.
* Setup fails while installing wheels
  Make sure the whole payload\ folder was extracted (not copied
  file by file) and that there is ~3 GB free on disk.
* Cohere is slow on an old CPU
  Use Cohere Transcribe 2 Nano Q4_K_M after the update (pick it in
  the Model menu - it downloads only if the PC has internet).

Total size on disk: about 5 GB extracted.
