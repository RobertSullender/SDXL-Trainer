# Changelog

## 0.1.63

- Standardize action button labels across the desktop and crop reviewer. **Browse…** retains its file-picker cue.
- Refresh the Dataset screenshot and align the README and offline wiki instructions with the current interface.
- Keep unsaved captions in the editor when a save fails, and handle PNG transparency keys when preparing images.
- Restore the offline documentation links in the Debian package and the desktop-only test run.

## 0.1.62

- Group the Dataset import method, options, and file and folder buttons on one row. Place **Resume Crops** below the import buttons.
- Shorten the method choices to **Crop** and **Pad**. Enable **Pad Color** when Pad is selected.

## 0.1.61

- Add **Study Dataset**, a read-only draft report with per-resolution image counts, distinct prepared images and micro-batches per full pass.
- Inspect tag and description phrase frequencies by caption mode, find missing or unreadable captions and open a matching image in the Dataset editor.
- Compare caption variants for exact copies and find groups above or below an expected copy count.

## 0.1.60

- Show separate instructions in the empty Description and Tags fields on the Dataset tab.

## 0.1.59

- Align **Typing Suggestions** and **Lock Editing** together at the upper-right edge of the Dataset caption editor.

## 0.1.58

- Add selection-wide trim, lock and unlock beneath the caption editor. Add Dataset shortcuts for those actions and for switching between Description and Tags.
- Restore the project setting to trim generated captions to 77 tokens. Enable it on new projects and preserve the existing wording when appending to a full field.
- Make typing suggestions optional, keep Tab completions within the current comma- or period-delimited text, and restore vertical caret movement. Keep separate Manual bulk inputs for Description and Tags.
- Review multiple selected images in one re-crop window and apply the approved crops together. Update the Dataset action labels and offline instructions.

## 0.1.57

- Restrict Manual caption operations to selected unlocked images. Default to Append, support Prepend and Fill empty, and confirm each Clear. Clear the bulk input after successful application.
- Suggest tags and phrases from the open dataset while typing in the caption and bulk editors. Tab accepts the highlighted suggestion.
- Preserve full draft captions during import, generation and editing. Show over-limit counts in red, and ask before shortening overlong sections when locking. Finalized captions still fit both SDXL text encoders.

## 0.1.56

- Fix blank Description and Tags on the first import into an empty project. File, folder and approved-crop imports now use the selected model's tokenizers as soon as a valid TXT pair needs them.
- Preserve the draft and saved crop approvals if the configured tokenizers fail to load so the import can be retried.

## 0.1.55

- Stack **Remove Image** above **Re-crop Image** in the upper-right corner of the Dataset preview.

## 0.1.54

- Use one Description and Tags pair for every image and select the caption policy at training time.
- Import usable images even with missing or malformed captions, and preserve both caption fields during re-crop.
- Add direct section generation, comma-separated append, inline manual bulk editing and preview actions.
- Enable crop review by default, require both fields for locking and finalization, and support smaller tiled windows.

## 0.1.53

- Replace arbitrary long-caption chunking and native truncation with Standard, Description Only, Tags Only, Alternate Description & Tags, and Both Description & Tags (separate windows).
- Limit every populated caption body to 77 tokens including BOS/EOS on both SDXL tokenizers. Add separate Description/Tags fields and immediate exact input limits using the small bundled tokenizers 0.22.2 engine.
- Keep one project-wide caption policy shared between LoRA and Full Fine-Tune. New projects start in Standard; performance defaults and training resets preserve the chosen policy.
- Parse and serialize canonical section headings, trim imported bodies with a report, map plain text to a section, and validate required sections before finalization or model loading.
- Make generation, refinement, clearing, trimming, bulk edits and generated prepend/append section-aware. Trim the final combined body; preserve untargeted bodies, their incomplete-generation warnings, and caption locks.
- Add project-specific Standard, Description and Tags prompt presets. Generate requested pairs through two targeted Qwen requests and commit each pair atomically. Caption trimming is mandatory; remove its old optional checkbox.
- Alternate deterministically on successive image visits, including accumulation, resume and numerical retries. Both uses two independent windows with Description-first pooled conditioning and one image loss.
- Version strict conditioning and reject old chunked/native checkpoint resumes instead of silently changing their meaning. Keep completed Diffusers and ComfyUI/Diffusers LoRA output formats.
- Normalize Transformers 5 CLIP-L LoRA names to the canonical `text_model` prefix required by ComfyUI SDXL aliases.
- Update the README, offline wiki, installer dependency/license notices and validation record. Preserve source images, models and projects during application updates.

## 0.1.52

- Add a per-image **Lock caption** control that saves finished captions as read-only in the project.
- Skip locked captions during generation, refinement, clearing, trimming, and bulk edits. Unlock the caption before re-cropping its image.

## 0.1.51

- Add independent, fully editable Refine system and user prompts, saved with each project. Refinement no longer appends hidden captioning instructions.
- Add individual and paired Refine prompt resets, with offline spelling suggestions for all four prompt fields. Normal captioning prompts remain independent.

## 0.1.50

- Re-import a matching source TXT caption when re-cropping a draft image, including when its prepared pixels are unchanged. Keep the numbered draft filename and preserve the original pair.
- Reject invalid source captions before replacing the draft image or text. Without a source TXT, retain the existing caption behavior for changed and unchanged pixels.

## 0.1.49

- Remove experimental Tor web lookup and its captioning controls. Existing project data remains in place.
- Save and resume crop reviews, import approved images before the whole folder is reviewed, and shorten the remaining review list after import.
- Add a larger interactive crop editor with an adjustable gray display backdrop and reset.
- Re-crop draft images from their originals; changed pixels clear the draft caption while finalized exports are preserved.

## 0.1.48

- Add experimental, project-specific **Tor lookup** for captioning and refinement. It starts off, verifies Tor before loading the model, and uses bounded text-only search/read tools with approved source domains.
- Add Wikipedia reference search, optional Bing/DuckDuckGo providers, a known reference URL, and separate lookup context/timeout/tool limits. Unavailable references stop the affected caption without replacing it.
- Add **Sources…** and private local reference records, excluded from Git and dataset exports. Images remain local; written names are retained as source context without identifying people from appearance.

## 0.1.47

- Gray out **Refine selected captions** in prepend and append modes, and block refinement until **Replace existing** is selected.

## 0.1.46

- Separate generated descriptions from existing caption text with a blank line in prepend and append modes.

## 0.1.45

- Add **Generated captions** choices to replace, prepend, or append the image description while preserving existing website tags.
- Remember caption placement per project and keep the Dataset dropdown synchronized with **Caption settings**. Automatic 77-token trimming applies only to the generated portion when preserving existing text.

## 0.1.44

- Import matching UTF-8 TXT captions alongside their images under the established numbered names.
- Add **Refine selected captions** to revise existing text against the processed images, retain supplied model/channel context, and clean scraper field labels using the project's caption settings.
- Add experimental **Suggest watermark crops** for selected source images in crop review, using one local model load per batch. Each image gets its own smallest-necessary edge trim. Optional **Auto-approve suggestions** starts off.

## 0.1.43

- Load folder preview thumbnails as you scroll through all supported images in the folder.
- Fix clipped file thumbnails and missing labels after changing folders. Clear the previous file selection when navigating.

## 0.1.42

- Show image thumbnails in the file picker's icon view and preview the current or highlighted folder's images in the folder picker.

## 0.1.41

- Pressing **Esc** or clicking **Close** in the enlarged Dataset viewer places the cursor at the end of the last viewed image's caption.

## 0.1.40

- Closing the enlarged Dataset viewer with **Esc** or **Close** selects the last image you viewed and opens its caption for editing.

## 0.1.39

- Browse draft images in the enlarged Dataset viewer with the Left and Right arrow keys or **Previous** and **Next**. The viewer shows your position and preserves the Dataset selection when closed.

## 0.1.38

- Add optional crop and bucket review before importing files or folders. Preview the final training pixels, override the suggested SDXL bucket, and approve individual crops or reuse a crop across selected images of matching dimensions.

## 0.1.37

- Add **Clear selected captions…** beside **Caption selected** on the Dataset page. The same operation is available in **Bulk caption…**.
- Add offline spelling suggestions to the system and user prompts in **Caption settings**.

## 0.1.36

- Add **Clear selected captions** to **Bulk caption…**. Clear draft caption text and incomplete-caption warnings from the highlighted images so they can be captioned again.

## 0.1.35

- Click the Dataset image preview to open a larger viewer. A purple border highlights the preview on hover. The viewer fits the image to the window and offers an actual-size view for inspecting details.

## 0.1.34

- Show the training method and latest completed checkpoint step in each **Saved runs** entry.

## 0.1.33

- Add **Saved runs** in **Training → Files** to load the latest completed checkpoint from a project run. Use **Checkpoint step** to choose an older step or **Resume checkpoint → Browse…** to open a run elsewhere.

## 0.1.32

- Add **Checkpoint step** to switch between completed checkpoints after selecting a run folder. Selecting an older step suggests a new output when the original run is selected. Custom outputs carry across step changes.

## 0.1.31

- Select a run folder in **Resume checkpoint** to load its highest completed checkpoint step and saved training settings. You can still select an older checkpoint directly and choose a new output folder.

## 0.1.30

- Selecting a resume checkpoint loads the owning run's saved training settings. **Run output** starts at the owning run folder and remains editable.

## 0.1.29

- Fill **Run output** with the owning run folder when selecting a standard resume checkpoint. Choose a new empty output folder afterward to resume there.

## 0.1.28

- Remember a separate run output folder for LoRA and full fine-tuning. Switching methods restores the saved output and resume checkpoint together. Both methods share the model, Diffusers file variant, and dataset.

## 0.1.27

- Remember LoRA and full fine-tuning settings separately in each project. Switching **Training method** restores that method's settings or starts it with its defaults on first use. **Reset all training settings** resets the chosen method.

## 0.1.26

- Choose **LoRA defaults** or **Full fine-tune defaults** when resetting training settings. Each uses the fast profile for its method and sets the UNet learning rate to `1e-4` for LoRA or `1e-6` for full fine-tuning.
- Show the selected training method and optimizer when applying **Fast training defaults**.

## 0.1.25

- Add **Reset all training settings** to restore built-in defaults and save the reset settings to the open project. The reset keeps the model path and file variant, dataset path, and output path, and clears the resume checkpoint selection.

## 0.1.24

- Save and restore the full Training form for each project in `training-settings.json`. **Save training settings** is available with a project open.
- Start new projects with built-in training defaults and the shared SDXL model and Diffusers file variant from **Models & runtime → Local runtime**. Carry previous application-wide training settings into the last-open project.

## 0.1.23

- Save the whole Caption settings form to the open project. **Save caption settings** is disabled until a project is open.
- Add **Models & runtime → Shared caption paths** for the Qwen GGUF, vision projector, and llama.cpp server. Previously saved shared paths carry over and new projects start with those paths and 77-token trimming enabled.

## 0.1.22

- Keep the selected Qwen model, projector, and server paths when resetting all caption settings.
- Update the default system prompt for SDXL captioning and tagging.

## 0.1.21

- Add **Reset all caption settings** to restore and save the open project's caption defaults.

## 0.1.20

- Save the entire Caption settings form per project and restore it on reopening. New projects start with automatic 77-token trimming enabled.

## 0.1.19

- Start new projects with **Trim generated captions to 77 tokens** enabled, including when a project was purged in the same session.

## 0.1.18

- Default **Trim generated captions to 77 tokens** to on when there is no saved preference.

## 0.1.17

- Generate captions for every highlighted image in draft order with **Caption selected**. The 77-token setting applies to each result.

## 0.1.16

- Add **Trim generated captions to 77 tokens** in Caption settings. Enable it to fit generated captions into one window using both local SDXL tokenizers.

## 0.1.15

- Add **Trim to 77 tokens** using both local SDXL tokenizers. The edit keeps the start of the caption and looks for a clean stopping point within one CLIP window.
- Let **Bulk caption…** target the selected draft images or the entire draft, and add **Append to captions**.

## 0.1.14

- Add **Fill empty captions** to **Bulk caption…** alongside **Set every caption** and **Prepend to captions**.
- Close gaps in draft numbering after image removal, keeping each image paired with its caption. The next import continues the sequence, and finalized exports keep their existing filenames.

## 0.1.13

- Add **Allow upscaling** to file and folder imports. Clear it to skip images that need enlargement for the selected fit. The import summary reports the skipped count.
- Add **Bulk caption…** to set every draft caption or prepend shared text across the dataset.

## 0.1.12

- Add **All aspect ratios** to the project dataset chooser. One training run reads all the existing bucket folders in the selected export revision directly, with matching image dimensions within each micro batch.

## 0.1.11

- Export `adapters/lora_comfyui.safetensors` for Artificial-It and ComfyUI and `adapters/lora_diffusers.safetensors` for Diffusers automatically after each completed LoRA run. Keep `pytorch_lora_weights.safetensors` as a compatibility alias for the Diffusers adapter.

## 0.1.10

- Finalize each occupied resolution bucket as an independent training dataset, named `Project:WIDTHXHEIGHT` inside a numbered export revision.
- Choose a bucket or an earlier dataset from **Training → Files → Choose project dataset…**. Older mixed-resolution snapshots remain available.

## 0.1.9

- Make fast training selections application-wide defaults: frozen text encoders/VAE, BF16 UNet/text weights and forward, FP32 VAE, GPU saved activations, and gradient checkpointing.
- Select paged 8-bit AdamW with the local `130` override for full fine-tuning, and ordinary AdamW with optional fused CUDA updates for LoRA; retain every previous optimizer and offload path.
- Prepare frozen text and VAE caches on GPU before trainable components occupy VRAM, and add bounded text caching with 4 GiB text and 1 GiB VAE RAM limits allocated only as used.
- Default to one deterministic sampled latent per image; retain the posterior cache with fresh sampling as an explicit choice.
- Keep complete-caption chunking as the default; add optional native-window conditioning without editing stored captions or captioning prompts.
- Add explicit TF32 acceleration for reduced-precision forward, while FP32 forward retains strict TF32-disabled behavior.
- Add a performance-only **Fast training defaults** action and one-time saved-settings migration that preserve paths, learning rates, duration, seed, and captioning settings.
- Release disposable frozen-cache RAM entries before checkpoint serialization while retaining their validated disk files.
- Load visible dataset thumbnails lazily to reduce large-project startup work.

## 0.1.8

- Add selectable BF16 and FP16 model/forward precision, fp32 optimizer masters, dynamic FP16 loss scaling, and Diffusers weight-file variants while preserving the fp32 path.
- Add optional fp32 precision for both trainable CPU text encoders independently of UNet weight precision.
- Add opt-in CUDA paged AdamW with 8-bit moments, explicit direct-weight precision warnings, native runtime probing, and resumable paged state.
- Add GPU-text UNet staging and optional CUDA updates for fp32 optimizer masters when all trainable weights share one GPU; automatic updates for reduced-precision trainable weights remain on CPU.
- Train and finalize long captions with chunked dual-CLIP conditioning and automatic local-caption continuation; persist warnings for incomplete captions until reviewed.
- Add draft image removal and project-specific caption prompts with individual reset buttons.
- Add an official FP16 Diffusers model download preset in a separate library folder.
- Reuse unchanged staged UNet snapshots, cache verified frozen-VAE posteriors in bounded RAM, and stream checkpoint tensors and optimizer state to reduce redundant work and temporary memory.
- Reserve additional RAM headroom for fp32 masters, release RAM gradients during checkpoint saving, and recheck memory before reallocation.

## 0.1.7

- Add CPU/GPU component placement and staged UNet offloading for memory-constrained SDXL training.
- Add bounded disk-backed gradient writeback for staged training and document resource limits.
- Fix CLIP-L key normalization during single-file SDXL checkpoint export.
- Validate short multi-image full and LoRA runs on the RTX 5080 Laptop GPU.

## 0.1.6

- Improve checkbox visibility in the dark theme.
- Record full-size all-component GPU memory test results and limitations.

## 0.1.5

- Add adaptive RAM or disk gradient storage and bounded GPU-streamed fp32 updates to Disk AdamW, with selectable CPU updates. Keep moments disk-backed, avoid per-tensor forced flushes, and retain checkpoint backend compatibility.
- Cache frozen-VAE posterior parameters while sampling fresh latents on each image visit; VAE training bypasses the cache.
- Add optional phase timings, throughput, and local live NVIDIA GPU, VRAM, system memory, and swap monitoring.
- Keep UNet, both text encoders, and VAE training controls available for LoRA and full training.

## 0.1.4

- Finalize datasets inside the current project as numbered, verified snapshots. Continue editing and add images before creating another snapshot.
- Keep new training runs and launch records inside the project by default.
- Add confirmed full project purge for project-contained datasets, runs, and logs, while preserving external files.
- Strengthen Git ignore rules for generated datasets, model weights, and logs.
- Remove the project rename control; project names are chosen when creating a project.

## 0.1.3

- Enable minimize, maximize, and restore controls for themed file browsers.

## 0.1.2

- Repair access to the bundled caption server when upgrading from older installs with restricted directory permissions.
- Automatically select an existing app-managed training runtime when upgrading from the default system Python; preserve explicitly selected custom runtimes.

## 0.1.1

- Create named projects under `~/SDXL-Trainer/projects` by default, with a configurable parent folder.
- Add safe project renaming without changing imported pixels, captions, or manifests.
- Use matching dark Qt file browsers throughout the application.
- Remember the selected model-library folder and project location.
- Correct installed runtime permissions so regular users can start the bundled caption server.
- Recover the bundled caption-server path when upgrading an unresolved legacy default.
- Derive Debian build versions and filenames from the application version.
- Preserve existing model downloads, custom model paths, settings, and datasets during upgrades.

## 0.1.0

- Initial desktop implementation, dataset preparation, Qwen captioning, model downloader, SDXL training, checkpoint export, offline wiki, and Debian packaging.
