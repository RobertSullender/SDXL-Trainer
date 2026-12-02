# Validation record

The versioned entries below record what was tested in each release. The current workflows and controls are documented in the [offline wiki](src/sdxl_trainer/wiki/01-start-here.md).

## 0.1.63 desktop and release checks

On Ubuntu 26.04.1, 887 tests passed with 6 skipped using the local ML runtime and RTX 5080. In the desktop-only environment, 669 passed with 96 skipped. A separate 109-test run covered the final PNG decoder, dataset preparation and crop workflows on the system Pillow installation.

Local Qwen3.5-9B generated a Description and Tags for a synthetic image, then refined each section. The two SDXL encoders agreed on all four lengths. The generated sections used 36 and 19 tokens, and the refined sections used 22 and 10. These requests check the model integration and output format on one image.

Qt checks exercised failed caption and settings saves, switching images with the mouse and keyboard, closing and retrying, and reading pending edits in Study Dataset. PNG fixtures checked transparent color keys, 16-bit grayscale values and agreement between crop previews and written RGB pixels. The README screenshot uses a disposable project with four synthetic mountain illustrations.

A separate training worker on the RTX 5080 used a small synthetic model and two 1024 × 1024 images. It selected CUDA binary 130 for paged AdamW, completed two optimizer steps, saved the step-2 checkpoint and exported the Diffusers model.

## 0.1.61 Study Dataset

An offscreen Qt check opened a synthetic draft with 2,300 numbered PNG/TXT pairs. It contained 575 distinct prepared PNGs across three resolutions, a blank Tags section, one unreadable caption and intentional repeats. At micro-batch 4, the report counted 576 micro-batches per full pass. Searching for “WaRM   lighting” in Both mode found 2,300 Description occurrences and 2,299 tag occurrences across 2,299 entries representing 575 distinct images.

The same session exercised bucket filtering, thumbnail scrolling, highlighted matches, all four caption modes, expected-copy filters and **Show in Dataset**. A target of four exposed the group of three and the group of five. The report also identified the two caption issues. Closing during the initial scan and pressing Esc during a frequency scan stopped the outstanding work. All 4,601 project files retained their hashes and modification times.

On this local fixture, reading the draft and displaying its issues took about 0.12 seconds. Displaying 1,107 terms and the matches for the most frequent term took about 0.32 seconds across all buckets. These are measurements for an in-memory filesystem and an offscreen window.

## 0.1.58 Dataset shortcuts and multi-image editing

The desktop workflow was exercised in a disposable three-image project with both real SDXL Base tokenizers. Ctrl+T shortened the selected captions. Ctrl+L and Ctrl+U changed the lock state of exactly two images. Alt+D and Alt+T focused the matching editor. Switching sections restored each pending Manual bulk input. Tab completion before “, 1 woman. Another sentence.” preserved the entire neighboring text. The resulting bucket passed export verification.

The crop reviewer applied two different approved crops in the same operation. Both PNGs changed, the third stayed intact, and every source image and paired TXT retained its original hash. Native tests also covered repeated imports of one source, partial approval, missing and changed originals, cancellation during a background scan and rollback after a failed write.

Generation tests supplied a deterministic overlong answer and exercised the project checkbox both on and off. Both SDXL tokenizers checked each generated Description and Tags body. Gen-Append tests covered empty fields, partially filled fields and existing text already above 77 tokens. These checks exercise the desktop’s edit and save paths independently of Qwen sampling.

## 0.1.57 caption editing, suggestions and locking

The complete host suite passed **817 tests with 6 skipped**. Tests used disposable drafts for caption changes. Manual bulk checks covered selected and locked images, Fill empty with existing text, confirmation on every Clear, and retaining the bulk input after a cancellation or write failure.

With the real SDXL tokenizers, deleting the space in “soft orange” took a sample Description from 77 to 78 tokens on both encoders. The counter turned red and the editor accepted further Backspaces. The overlong draft survived reopening. Canceling the lock warning preserved the text. Approving it shortened only the overlong section, and the resulting three-image bucket passed finalization and verification.

Native Qt tests exercised Tab completion, editing accepted wording, Unicode cursor positions, undo and project switching. A separate 2,300-caption synthetic draft indexed in the background while the Qt event loop continued processing events. Its final entry was available for completion.

## 0.1.56 first-import captions

350 checks passed across caption parsing, token counting, dataset import, crop review, desktop workflows and packaging. The cold-start tests delayed the tokenizer response until a valid TXT had been read. They covered both file pickers with crop review on and off, plus rollback and retry after a tokenizer startup failure.

A fresh desktop project imported four local JPG/TXT pairs while its real SDXL tokenizers were still starting. Both sections of every imported caption matched the source text. Each section counted 52 tokens on both CLIP-L and CLIP-G. The eight source files retained their original hashes.

## 0.1.54 dataset workflow

On 2026-11-30 the full host suite passed **803 tests with 6 skipped** in 148.85 seconds. It exercised native Qt, local caption-server communication, CPU and CUDA training, checkpoints and adapter export. Full-size SDXL training was last measured in the 0.1.53 runs below.

Both file and folder import were exercised with crop review enabled and disabled. Mixed batches included correctly headed text, overlong sections and unusable sidecars. The usable images retained their order. Each valid section fit both SDXL tokenizers, and images with unusable captions had editable blank sections once the tokenizers were ready. Re-crop tests compared the saved caption bytes. Finalization rejected blank fields, and the same completed export passed validation for all four training choices.

Native UI checks covered locking after filling both fields, section-specific generation, preserving existing text during Gen-Append and inline manual edits across selected and locked images. At window sizes from 640 × 430 to 1320 × 900 the preview, editors and caption actions occupied separate rows. The Dataset page scrolled to the finalization control and restored the full sidebar when widened.

An independent CPU check used the actual ComfyUI loader at commit `5a665890` with one synthetic LoRA projection per SDXL text encoder. With the old CLIP-L key spelling ComfyUI applied only the CLIP-G projection. With the corrected export spelling introduced in 0.1.53, both projections loaded and their weight changes matched the expected scaled matrix products. This measured loader behavior with synthetic weights. No image-quality measurement was made.

## 0.1.53 strict caption modes

On 2026-11-30, 62 focused caption-policy/tokenizer checks and 18 packaging checks passed during implementation. A comparison with the locally downloaded SDXL Base tokenizers matched the serialized desktop/worker backends on 52 encodings, including Unicode, whitespace, punctuation, special-marker strings and long text. A real tokenizer subprocess exported both backends, and its count and trim results matched the lightweight local counter. Isolated system Python imported the bundled tokenizer without Torch, Transformers, or Hub libraries. The native desktop loaded the real model's tokenizer descriptors, enabled both caption fields and released its ML bootstrap process; the layout was inspected with the updated screenshot.

Parser and editor/workflow coverage includes selected and optional sections, 76/77/78 limits on both tokenizers, import mapping/shortening, malformed headings, reserved markers, UTF-16 cursor positions, spelling/paste/typing limits, locks, autosave before a model change, project prompt presets, atomic two-request generation, body-aware bulk edits, format conversion and strict preflight. Targeted edits preserve warnings belonging to untouched sections; interrupted generated writes retain previous warnings. Packaging checks copy only the pinned tokenizer package and metadata/license, never neighboring ML packages or weights. The final complete host suite passed **810 tests, with 6 skipped**, in 156.06 seconds using the supported CUDA 13.0 bitsandbytes override. It included the native Qt workflows, local caption protocol, dataset integrity, CPU/GPU training, checkpoint resume and export regressions.

### Live local Qwen pair generation

The local HauhauCS Qwen3.5-9B Q8_0 model and matching BF16 vision projector completed two actual caption requests for the same processed synthetic image, using the distinct built-in Description and Tags prompt presets on one managed server. Both responses completed without section headings: Description counted **45/45 tokens** and Tags **56/56 tokens** on CLIP-L/CLIP-G, with no trimming needed. The resulting structured pair finalized and passed verification for Both mode. The server stopped afterward; user settings, model assets, original source PNG and processed PNG remained unchanged. This is a protocol/workflow smoke check, not a recognition-accuracy or caption-quality benchmark.

### Real RTX 5080 smoke runs

Four disposable synthetic images used two actual SDXL buckets: two square 1024×1024 images and two landscape 1216×832 images. All five modes completed **four LoRA optimizer steps**, with micro batch 1 and gradient accumulation 2, for eight image visits and two complete passes per mode. Losses and adapter tensors were finite; adapters changed from initialization, and complete Diffusers components and both named LoRA export formats were verified. Standard, Description Only, Tags Only and Alternate supplied 77 conditioning positions; Both supplied 154. Alternate supplied Description on the first pass and Tags on the second. These checks used an actual NVIDIA GeForce RTX 5080 Laptop GPU reporting 16,303 MiB total memory.

These LoRA runs used a **BF16 source variant**, BF16 UNet/text weights and forward precision, and VAE weights loaded for FP32 computation. Their optimizer-step wall times were approximately **0.88–1.52 seconds**, excluding model startup, cache preparation and final export. Sampled GPU use reached **6,720 MiB**. The Standard run recorded approximately **1,377 MiB of worker swap** during its run; the other four mode runs sampled zero worker swap. The runs were short and sequential with different startup/cache conditions, so their total wall times are not a controlled performance comparison.

**Full fine-tuning with Both and all components enabled** completed two optimizer steps using the existing Disk AdamW, CPU text-encoder and staged-UNet memory path, with disk gradients and saved-activation offload. Both text encoders, the UNet and VAE all had verified weight changes; diffusion and VAE losses were finite. The final Diffusers output and version-2 checkpoint metadata were verified before disposable heavy outputs were removed. Source model files and original synthetic images were unchanged.

The full run sampled a peak of **15,056 / 16,303 MiB GPU memory**, zero worker swap, and at least **15.08 GiB available host RAM**. The two optimizer steps took **443.64 and 505.64 seconds**, with total wall time about **1,051.38 seconds**. This establishes a bounded functional/memory-fit result for that existing slow CPU/disk offload path; it is not a fast-training result or a promise that a longer dataset run will fit.

The VAE in these tests came from **BF16 source weights upcast for FP32 compute**. Upcasting does not recover original FP32 source precision. An initial attempt to load the original FP32 source was stopped by the test's worker-swap guard before training. Accordingly, these are not FP32-source benchmarks or image-quality comparisons, and no visual-quality advantage is established for any caption mode.

### Resume and adapter compatibility

The real GPU Alternate run stopped after its Description pass, resumed at optimizer steps 3–4 and used Tags for the next four image visits. Strict policy, section order and checkpoint sampler state were preserved. An independent uninterrupted CUDA comparison was **not bitwise equal**, but its losses already differed before the interruption; the later adapter difference therefore cannot isolate a resume defect. The comparison is recorded as inconclusive rather than passed. Tiny CPU resume tests check exact weights and visit sequences, including mid-epoch stops and gradient accumulation across an epoch boundary, and passed.

The ComfyUI export maps Transformers 5 CLIP-L adapter keys to the canonical `text_model` aliases. Export tensor shapes, paired factors and naming were checked; **ComfyUI and Artificial-It were not launched** for an application-level loading test. Completed Diffusers and LoRA outputs retain their established filenames and formats.

Historical records below describe previous releases. Their arbitrary long-caption modes and checkpoint compatibility do not apply to the new strict caption policy. Manual testing of real captions, generation wording, fixed-prompt samples and longer training runs remains necessary.

## 0.1.52 caption locks

On 2026-11-27, 135 lock/dataset/crop-session/removal checks, 13 lock UI checks, 25 existing caption/bulk/refinement UI regressions, and 13 packaging checks passed. Locking saves pending caption edits before making the editor read-only. Locks persist in project metadata, survive renumbering and reopening, and require explicit unlocking before manual edits or re-cropping. Generation, refinement, clearing, bulk replacement/prepend/append, and token trimming skip locked captions; mixed selections retain their selected scope and show eligible counts. Backend guards reject direct attempts to overwrite locked captions, including generated text and re-crop source-pair reloads. Spell-check suggestions cannot bypass read-only editing.

A disposable native workflow also verified save-before-lock, mixed generation/bulk edits, re-crop rejection, persistence and explicit unlock. The Dataset layout was inspected at 1020×740; the lock marker leaves the filename readable. Locked caption text can still be copied, counted and finalized, and the draft-only lock field is excluded from training exports. Older projects and newly imported images default to unlocked. Application locks do not change filesystem permissions or replace existing image/project deletion confirmations.

## 0.1.51 independent refinement prompts

On 2026-11-21, all 68 caption-protocol checks, 17 prompt/refinement UI checks, the all-pages UI check and 13 packaging checks passed. Refinement sends the editable Refine system prompt exactly and the Refine user prompt followed only by the quoted draft; normal caption prompts and hidden refinement directives are not appended. Tests cover blank Refine prompts, invalid values, continuation behavior, spelling support, per-project saves/autosave/restore, normal-versus-Refine reset isolation, and older project files without the new fields. Shared generation controls, trimming and the Replace-mode guard remain covered.

The Caption settings page was inspected at the minimum 1020×740 window size. A disposable UI/payload smoke check also verified normal captioning isolation, project switching, individual and paired resets, unchanged source images and unchanged draft captions while editing settings. These checks validate configuration and transport behavior; wording quality still depends on the selected local model and prompts.

## 0.1.50 re-crop caption pairs

On 2026-11-21, 36 crop/session/app checks and 72 dataset checks passed. Re-cropping reloads a matching source TXT into the existing numbered draft caption, including when the resulting pixels are identical. Tests cover blank text, UTF-8 BOM handling, the original filename after draft renumbering, missing-pair fallbacks, and malformed/NUL/symlink/directory sidecars. Invalid captions stop replacement; injected failures after caption publication restore the PNG, caption, manifest and in-memory state. The Dataset editor shows the re-imported source text without restoring stale draft edits. Originals and finalized exports are preserved. No additional re-crop button was added to the enlarged Dataset viewer.

## 0.1.49 saved crop review and re-cropping

On 2026-11-21, 103 dataset/session/removal checks, 21 crop-review UI checks, eight app crop-workflow checks, seven existing caption/import UI checks, 58 local caption-protocol checks, and 13 packaging checks passed. Tests use disposable sources and projects; no training run or downloaded-model change is needed for these edits.

The native workflow was also exercised with landscape and portrait image/TXT pairs: save an unfinished review, import one approved image while another remains pending, reopen saved progress with imported rows hidden, edit in the enlarged window, reset the gray backdrop, and import the remainder without duplicates. A subsequent draft re-crop changed pixels and cleared only that image's caption. Both originals and a previously finalized snapshot remained byte-identical. Full-resolution zoom was tested with a 2400×3000 source, including percentage zoom after resizing and a fixed source-pixel view. Display backdrop changes do not affect prepared PNGs.

Session tests cover atomic saves, changed originals, invalid state, forbidden upscaling, and recovery when the draft import commits before its progress save. Stable import markers prevent a resumed session from creating duplicates. Re-crop tests cover rollback of PNG, caption, manifest and in-memory state after failures. Old projects load with optional crop metadata absent, and removed Tor preferences are ignored. The experimental Tor lookup UI, transport, model tools and source-record writer have been removed; existing private project files are preserved.

## 0.1.48 experimental Tor reference lookup (retired in 0.1.49)

On 2026-11-19, Tor Browser's SOCKS5 listener on 127.0.0.1:9150 passed the Tor Project's HTTPS exit check. The application transport verified Tor, used remote DNS and verified TLS, searched Wikipedia's reference API, and read the Virabhadrasana and Trikonasana articles. Lookup remains off for new projects and after resetting caption settings.

The selected local HauhauCS Qwen3.5-9B Q8_0 model and BF16 projector completed a two-image UI batch on the RTX 5080 Laptop GPU with 16,384-position lookup context. Both temporary images were simple yoga illustrations with candidate pose labels in their source captions. The actual sequence was structured search, reference-page read, then caption generation. After automatic trimming, the local SDXL tokenizers counted 77/77 and 71/71 tokens. Source records were saved separately, finalized exports passed verification, and all original image/TXT pairs remained byte-identical. These controlled checks establish integration and memory fit for this captioning batch, not recognition accuracy for unfamiliar poses or identities. No personal images were uploaded, and no image-based identity matching was implemented.

The live model initially ignored forced tool choices when multiple tools were advertised. Required steps now expose only the required tool and explicitly request its call. Invalid responses were rejected before replacing captions. Successful lookup requires an actual page read; search links alone are insufficient.

Public source availability varied through Tor: Pocket Yoga returned verification content, DuckDuckGo challenged requests, and Bing RSS returned unrelated results for the tested pose queries. A Yoga Journal page was readable in an initial curl check, but the application later rejected a cross-domain redirect. Wikipedia reference search and article reads worked with the application. No challenge bypass or direct-network fallback was used. Supplied names and written credits remain source context, not visually verified identities.

Automated checks passed: 52 transport tests, 76 caption-protocol tests, 23 lookup UI/provenance checks, 97 dataset/removal/packaging checks, and eight existing caption UI regressions. Coverage includes cancellation, Tor failure, unsafe destinations and redirects, challenge pages, bounded requests, preserving old captions, project-only preferences, offline crop review, duplicate-entry attribution through renumbering, and excluding reference records from training exports. Source URLs are plain text in the review dialog; opening it does not launch a browser. The private SQLite reference file is ignored by Git.

## 0.1.47 refinement mode guard

On 2026-11-19, seven focused UI checks passed. They verify that refinement is disabled in prepend/append modes, direct calls cannot save captions/settings or start confirmation/model work, and pending edits, caption files, and incomplete warnings are preserved. Controls refresh when either placement dropdown changes, images are selected, a project is reopened, or caption settings are reset. Normal Replace-mode refinement and cancellation remain covered.

## 0.1.46 caption spacing

On 2026-11-19, eight focused caption-placement checks passed. They verify that prepend and append insert a blank line between the generated description and preserved website text, with automatic trimming enabled or disabled, and retain completed captions after cancellation or failure on a later image.

## 0.1.45 generated-caption placement

On 2026-11-19, 22 focused checks passed for replace/prepend/append selection and configuration validation. Native UI tests use temporary images and controlled caption-server responses to verify selected-image ordering, pending editor saves, exact preservation of existing nonblank website text, and trimming only the generated portion before combining it with a newline. They also cover blank-only captioning, project-specific persistence, synchronized controls, reset/new-project defaults, refinement as a replacement, retained incomplete-caption warnings, and recovery after a failed or cancelled batch.

The Dataset layout was inspected at 1320×900 and the minimum 1020×740 window size. All 13 packaging checks passed. Tests use disposable projects and leave source image/TXT pairs unchanged.

## 0.1.44 local vision refinement and crop proposals

On 2026-11-19, the selected HauhauCS Qwen3.5-9B Q8_0 GGUF and its BF16 projector completed live requests using the bundled llama.cpp b11960 server on the RTX 5080 Laptop GPU. Temporary geometric images tested caption correction, supplied channel-name retention, scraper-label removal, and crop tools for horizontal and vertical watermark bands. A deliberately incorrect draft was corrected to the visible red circle and blue square. A second draft retained the supplied channel name and removed field labels and its URL. The model returned the full frame for an image with no watermark bands.

The normalized tool coordinates were valid and supported all four crop edges. Their placement was approximate. A left watermark band occupying 120 pixels received a proposed left boundary at 102 pixels, so a proposal can retain part of a watermark. With the default auto-approval setting off, suggestions remain pending for manual inspection, adjustment, and approval. These synthetic checks establish local protocol compatibility and basic visual behavior. Accuracy across the user's image collection still requires review.

The Dataset workflow also imported two temporary image/TXT pairs and refined both through the selected live model. Their supplied channel name was retained, mismatched descriptions were corrected to their different visible colors, and field labels and a URL were removed. Automatic trimming produced 77 tokens on both local SDXL tokenizers for each result. Finalized export verification passed and all four original files remained byte-identical.

An additional neutral cartoon portrait test retained the supplied fictional model/person and channel names at the start of its caption, while removing conflicting beach/swimming tags and scraper field labels.

The live crop-review controls were exercised with two selected source images of different dimensions and orientations. One model load produced separate top-edge and right-edge proposals. Auto-approval was initially off, then explicitly enabled for the test. Both validated proposals became approved, imported with their matching caption files, and preserved the original files.

Automated regressions cover imported TXT pairing and rollback, selected-caption refinement with optional dual-tokenizer trimming, invalid tool responses, model cancellation and unloading, and preservation of the existing crop after a failed suggestion.

## 0.1.9 fast full-caption training checks

On 2026-11-04, the complete automated suite passed **418 tests, with 6 skipped** on the local runtime and GPU. After adding checkpoint-time cache RAM release, the affected cache, long-caption and fast-training integration checks passed again (**44 tests**). Additional cache tests cover releasing only disposable RAM copies, encoder-free disk reloads, unchanged fixed samples, and unchanged posterior sampling streams.

The new fast profiles were exercised on independent temporary copies of two finalized images: a 1216×832 image with a **1,225-token** caption and a 1664×640 image with a **905-token** caption, counts including BOS/EOS. Both use complete-caption chunking. The stored conditioning tensors had **1,309 and 1,001 positions**, demonstrating 17 and 13 native CLIP windows rather than caption truncation. Source images, captions, model files, and captioning prompts were not modified.

Both tests used the canonical local SDXL Base 1.0 Diffusers files, BF16 UNet/text storage and forward, FP32 frozen VAE, GPU cache preparation, one deterministic cached latent per image, GPU saved activations, checkpointing, micro batch 1, accumulation 1, and explicit TF32 acceleration. LoRA used fused GPU AdamW at `1e-4`; full fine-tuning used paged 8-bit AdamW with the `130` binary override at `1e-6`. These test rates are independent of the user's preserved experiment rates.

- **LoRA:** two optimizer steps took approximately **0.75 and 0.50 seconds**, after about **3.11 seconds** of frozen-cache preparation. Sampled peak GPU use was **7,216 MiB**; observed worker swap was zero. A resumable checkpoint and complete Diffusers output were produced, and adapter B weights changed.
- **Full fine-tune:** the initial two steps took **2.52 and 2.72 seconds**, after about **2.70 seconds** of preparation. Sampled peak GPU use was **15,838 MiB** out of 16,303 MiB. Checkpoint saving took **14.93 seconds**, a complete Diffusers output was produced, and a UNet weight changed. The initial run sampled about **531 MiB** worker swap during final saving. The worker was then changed to release disposable frozen-cache RAM copies before checkpoint serialization; a repeated two-step run also completed with the same full conditioning lengths and **zero observed worker swap**. This repeat does not isolate the cache-release effect from filesystem and system-state variation.

The runs include only two images and two optimizer updates. They do not establish long-run convergence, quality equivalence, sustained throughput, or memory fit for every image in the 2,300-image dataset. GPU sampling can miss brief peaks; the full run remains close to the card's capacity. Process I/O remains substantial when writing full model and optimizer checkpoints, even when optimizer-step I/O is low. Packaging work overlapped some preparation/saving, so these are practical smoke-test timings, not controlled optimizer benchmarks. Logs and detailed reports are in ignored local `build/benchmark/` files; temporary model outputs and dataset copies were removed after verification.

The user's editable project was renamed from `Modeling` to `Photo-Realistic` in the home-folder application's `projects` directory. All **9,218** project files were hashed before and after: every draft/finalized image and caption, `project.json`, the finalized manifest, and `caption-prompts.json` remained byte-identical. Only 15 historical launch records had project path prefixes updated. Global captioning settings, experiment learning rates, duration, and seed were preserved while selecting the new training speed controls.

## Automated coverage

- Pixel preparation, original preservation, metadata stripping, ICC/EXIF behavior, crop/pad bucketing, stable naming, failed-import rollback, export safety, and tamper detection.
- Exact dual-tokenizer counts include the start and end markers. Drafts can hold long text. Finalization requires both the Description and Tags to fit 77 tokens each on both tokenizers. Both mode encodes the two sections in separate native CLIP windows.
- BF16 and FP16 weight loading, dynamic FP16 loss scaling and retry, fp32 optimizer masters, checkpoint resume and component updates, including staged all-component tiny CUDA runs.
- Draft image removal preserves source images and sealed snapshots; per-project caption prompts persist independently and can be reset.
- Managed authenticated loopback caption protocol with exact image bytes, generation settings, cancellation, automatic continuation, and explicit partial-output warnings. Synthetic-server tests cover boundary preservation; the local Qwen vision model is also exercised separately.
- Explicit-network-only downloader, revision pinning, content verification, resume, safe redirects, no-clobber completion, and canonical SDXL file selection.
- Native Qt UI workflow: all pages, import/edit/switch/reopen, caption recovery, actual finalization, tokenizer subprocess communication, and dictionary-unavailable behavior.
- Named-project defaults, saved workspace preferences, and matching dark file browsers.
- Expandable drafts with sealed in-project dataset revisions, project-contained launch records, confirmed purge boundaries, and resume after moving a project outside the application.
- Disk AdamW numerical comparison against ordinary torch AdamW, configuration checks, SDXL checkpoint key conversion, and actual tiny SDXL LoRA/full training.
- Disk AdamW fp32 accumulation, clipping and checkpoint resume compared against the baseline; CPU and GPU optimizer updates can differ slightly in rounding. Frozen-VAE posterior cache checks include fresh stochastic samples and trainable-VAE bypass.
- Phase-timing and device-UUID GPU-monitor tests, including unavailable-monitor behavior and parsing available RAM, system swap, and worker swap. A small GPU operation exercised CUDA event timing and local NVIDIA sampling; this does not establish peak memory or throughput for full SDXL.
- Tiny all-component training with checkpointing/accumulation, stopped and resumed execution, merged Diffusers reload, and bitwise equality of resumed versus uninterrupted resulting weights.
- Package runtime hashes, archive traversal/link rejection, pinned release enforcement, extracted Qt imports, SVG rendering, and bundled llama-server version check.
- Real Debian archive permission checks: every installed directory is traversable and the bundled caption server is executable by regular users.

## Tested local ML environment

The existing local runtime was read without modification. Versions observed:

| Library | Version |
| --- | --- |
| Python | 3.14 |
| torch | 2.14.0.dev20260729+cu132 |
| Diffusers | 0.39.0 |
| Transformers | 5.14.1 |
| PEFT | 0.19.1 |
| Accelerate | 1.14.0 |
| safetensors | 0.8.0 |
| NumPy | 2.4.6 |
| Pillow | 12.3.0 |

This is an observation of the test environment, not a recommendation to install a nightly torch build. Use an official release compatible with your Python version and Blackwell GPU, then run the included checks.

## Reduced-precision and long-caption validation

- The real SDXL tokenizers and small CLIP/SDXL models have tests for 256, 512, and 1,024 content tokens. A 1,024-content-token test exercised 14 windows and sent all 1,078 positions to the tiny UNet; both encoders received gradients from the tail. Short-caption encoding matches the original single-window behavior. This is not a full-size 1,024-token hardware run.
- On the RTX 5080 Laptop GPU, a full BF16-weight/BF16-VAE staged run used two different Set-01 images (1216×832 and 832×1216), one with a 306-token caption. With a 0.5 PyTorch allocation fraction (approximately 8 GiB), batch 1, fp32 optimizer masters and disk AdamW, two optimizer steps completed in 203 and 464 seconds. The checkpoint saved in 100 seconds; all four components had changed weights and the Diffusers output completed. The highest app-telemetry sample was 7,898 MiB; sampled worker swap was zero. A late process I/O sample showed about 191 GiB read and 213 GiB written, not direct SSD wear. The preceding test with an fp32 VAE exceeded that allocation cap before the first update.
- With an uncapped GPU, fp16 model weights and forward with the default fp32 VAE completed two full all-component steps on distinct 832×1216 Set-01 images using CPU text encoders and CPU AdamW updates. Step times were 235.6 and 241.4 seconds; saving took 68.0 seconds. Sampled peak GPU use was 15,074 MiB; all four components changed and the Diffusers output completed. The fp32 VAE was loaded from an fp16 source variant, so converting it to fp32 did not restore the source precision.
- A separate uncapped bf16 model/forward test with the fp32 VAE and GPU text encoders completed the same two image steps in 180.7 and 185.3 seconds with CPU AdamW updates; saving took 64.4 seconds and all four components changed. Sampled GPU peak was 15,018 MiB, sampled worker swap was zero, and a late process I/O sample showed about 189 GiB read and 213 GiB written. Source VAE weights in this test were bf16. The placements differ, so these numbers cannot isolate the effect of model precision.
- Using the same two short-caption 832×1216 images and GPU-text placement, a bf16 full run with CUDA fp32-master updates completed its two steps in 155.1 and 160.1 seconds; checkpoint save took 87.2 seconds. All four components changed and the Diffusers output completed. Peak GPU memory was 15,134 MiB in independent sampling, and sampled worker swap was zero. A late process sample recorded about 195 GiB read and 187 GiB written. The otherwise similar CPU-update run took 180.7 and 185.3 seconds per step, so CUDA updates were about 14% faster in this short run; this is not a general speed guarantee.
- The matching uncapped fp16 GPU-text and CUDA-update run completed two steps in 169.8 and 198.7 seconds, with a 124.2-second checkpoint. All four components changed and the Diffusers output completed; independent peak GPU use was 15,134 MiB, sampled worker swap was zero, and a late process sample showed about 195 GiB read and 187 GiB written. The two-step bf16 run was faster in this comparison, but disk timing fluctuates and these measurements do not establish visual quality. Both used fp32 VAE computation loaded from their respective already-rounded source variants.
- After reusing unchanged staged UNet snapshots, the same bf16 GPU-text/CUDA-update configuration completed two full all-component steps in 132.6 and 148.8 seconds and saved its checkpoint in 68.0 seconds; all four components changed and Diffusers output completed. Instrumented process I/O showed the first bf16 UNet park wrote about 4.8 GiB, while its second park in the same step wrote zero additional bytes. Process-wide counters still included approximately 39 GiB of writes during each optimizer update, and I/O varies with page cache and workload. During final Diffusers export this run sampled up to 2,148 MiB worker swap, despite completing; do not treat these figures as a no-swap guarantee.
- An uncapped UNet-only bf16 full run with GPU-resident saved activations and fp32 gradients in RAM reached two different images in 73.5 and 73.8 seconds, with a sampled GPU peak of 6,882 MiB. However, it did not complete: the safety watchdog killed the worker during checkpointing when worker swap exceeded 3 GiB. This is a failed memory-fit test, not a successful training output. RAM gradients are now admitted more conservatively for reduced-precision full training, and unused RAM gradients are released before checkpoint serialization; those changes require their own measurements.
- A fully fp32-weight/fp32-compute, all-component run on the 16 GiB GPU with both text encoders on GPU, staged UNet, disk gradients and CUDA optimizer updates reached UNet forward/backward but ran out of VRAM during the first VAE backward, before an optimizer step. A 494 MiB allocation was requested with approximately 38 MiB free. This is not a speed result; another placement may fit.
- The fully fp32-weight/fp32-compute all-component run with CPU text encoders completed two optimizer steps in 146.8 and 148.8 seconds, but the watchdog stopped it during checkpointing when worker swap reached approximately 2.3 GiB and free system swap fell below 2 GiB. This is a failed complete-run test, not a finished output. A later retry used the bounded-memory checkpoint writer.
- With the bounded-memory Safetensors checkpoint writer and 512 MiB final Diffusers shard target, the same fully fp32-weight/fp32-compute, CPU-text all-component setup completed two steps in 135.4 and 170.2 seconds, saved a resumable checkpoint in 56.6 seconds, and produced Diffusers output with all four components changed. Sampled peak GPU use was 15,422 MiB and observed worker swap was zero; the last process sample recorded approximately 173 GiB read and 174 GiB written. Sampling can miss brief peaks. These timings are not a precision-only comparison with the GPU-text bf16 run.
- With the updated staging and checkpoint writers, a 0.5 allocator-cap BF16 UNet/text/VAE run completed two distinct 832×1216 images in 244.1 and 225.2 seconds; checkpoint save took 101.0 seconds, all four components changed, and Diffusers output completed. A matched run with the new fp32 CPU text-encoder option completed in 150.7 and 181.9 seconds, saved in 87.5 seconds, and also changed all four components. The latter averaged about 29% faster over these two steps, but uses different text-weight and conditioning precision. Both runs used bf16 VAE computation and a locally converted bf16 source, sampled peak GPU use of 7,866 MiB and no worker swap; sampled process I/O for the latter was approximately 179 GiB read and 206 GiB written near completion. This does not validate image quality or an actual 8 GiB GPU.
- With fp16 UNet/forward, fp32 CPU text, fp16 VAE, and the same 0.5 allocation cap, the full run stopped before its first update due to a non-finite diffusion loss. An isolated fp16 VAE encode on both test images produced non-finite posterior mean, log-variance, and sampled latents. This specific source VAE is unsuitable for fp16 computation on these images; use fp32/bf16 VAE computation or validate an appropriate fp16-safe VAE. No checkpoint was overwritten.
- An additional 0.5-cap run with fp16 UNet/forward, bf16 VAE, fp32 CPU text encoders and fp32-master Disk AdamW completed the same two images in 188.6 and 191.5 seconds, saved its checkpoint in 152.0 seconds, and produced Diffusers output with all four components changed. Peak sampled GPU use was 7,866 MiB with no worker swap observed; last sampled I/O was about 179 GiB read and 206 GiB written. Its source variant was fp16, including already-rounded source VAE and text weights.
- An explicit paged 8-bit AdamW UNet-only full run used the BF16 local source variant, fp32 VAE compute, CUDA 13.0 bitsandbytes 0.49.2 binary override with PyTorch CUDA 13.2, and the same two 832×1216 images. Two steps took 16.0 and 16.4 seconds, checkpoint save 19.7 seconds, and a Diffusers output completed. GPU use sampled up to 15,832 MiB; one repeat sampled up to about 2.2 GiB worker swap at save, showing tight memory headroom. Its direct BF16-weight updates and quantized moments are a different numerical method from fp32-master Disk AdamW; no claim of equal quality or long-run stability follows.
- The 8-bit mode was also stopped after step 1 and resumed for step 2 at full SDXL size; 792 large parameter tensors retained paged uint8 moment allocations after restoration, the second checkpoint and Diffusers output completed, and a UNet weight changed between checkpoints. Sampled peak GPU use was 15,832 MiB; worker swap reached about 163 MiB in the stopped phase and zero was observed in the resumed phase. On the matched 2-step `1e-6` test, an exhaustive scan found 34,058,429 / 2,567,463,684 BF16 UNet values changed with 8-bit direct-weight AdamW (1.3265%) versus 43,829,230 / 2,567,463,684 with Disk AdamW fp32 masters (1.7071%); all values were finite. These are different optimizers, not an isolation of one factor or an image-quality assessment. The paired disk run took 72.1 and 87.1 seconds per step, used a sampled 6,320 MiB GPU, and had no observed worker swap.
- The cap limits this process's PyTorch allocator on a 16 GiB RTX 5080; it does not reproduce all hardware, driver, allocator or workload differences of an actual 8 GiB card. BF16 VAE and full fine-tuning remain experimental. Quality, very long runs, and other sizes/configurations remain unvalidated.

## RTX 5080 Laptop GPU: staged all-component smoke test

A 20-image local test set was cropped to SDXL buckets, captioned with the local Qwen model, and finalized; original files remained unchanged. On November 2, 2026, both full and rank-16 LoRA runs each processed two **distinct** 832×1216 images using micro batch 1, two optimizer steps, bf16 GPU forward, fp32 trainable weights and VAE, gradient checkpointing, saved-activation offload, CPU text encoders, disk-backed UNet staging, and Disk AdamW with CPU updates. Both saved a resumable checkpoint and completed Diffusers output. The full checkpoint had changed tensors in UNet, both text encoders, and VAE; LoRA checkpoints had nonzero adapters in all four components. Captions and images are private and are not in the repository.

- Full: 143.0 s and 178.1 s per step; checkpoint save 105.2 s. Sampled peak GPU memory was 15,046 / 16,303 MiB and minimum available RAM was 10,969 MiB. A one-second process monitor sampled 0 MiB worker swap; brief spikes could be missed.
- LoRA: 59.5 s and 53.2 s per step; checkpoint save 0.49 s. Sampled peak GPU memory was 15,590 / 16,303 MiB and minimum available RAM was 21,161 MiB; sampled worker swap was 0 MiB.
- For the full test, a late `/proc` process-I/O sample recorded approximately 195 GiB read and 193 GiB written, including training and checkpoint/output work up to that sample. These counters are process-level I/O, not a measurement of SSD wear; actual device writes and other configurations vary. This is a substantial cost for longer runs.

These are brief hardware smoke tests, not image-quality, reconstruction, long-run stability, or universal memory-fit validation. Other resolutions, datasets, batch/accumulation settings, software versions, and concurrent applications may behave differently. CPU/GPU arithmetic and random streams may differ across placements. VAE adaptation remains experimental.

## Target-machine results and remaining checks

- The HauhauCS Q8_0 variant has recorded CPU and RTX 5080 captioning smoke tests. The LM Studio Community Q8_0 variant still needs a comparable live captioning test.
- A limited real SDXL Base UNet full fine-tune on the RTX 5080 used the user's original settings with RAM gradients, CUDA fp32 optimizer updates, and frozen-VAE caching. Its first two optimizer steps took **77.77 s and 52.15 s**, compared with **160.93 s and 156.57 s** in the earlier run. The first loss matched; the second differed slightly, consistent with possible CPU-versus-GPU fp32 rounding differences. Sampled peak device VRAM was **11,346 / 16,303 MiB**, and training-worker swap was 0 during both steps. The temporary checkpoint saved successfully in 37.9 s. These two steps do not establish output quality or prove that all-component training fits; memory and speed depend on configuration and system activity.
- An initial auto/disk-gradient trial was stopped by the watchdog during step 2 at **526 MiB of training-worker swap**. A revised disk-mode trial was also stopped before completing step 1, at **1,343 MiB of training-worker swap**. The successful RAM-mode result above does not guarantee that automatic selection will prevent swap or fit other workloads; monitor actual memory use.
- On November 2, 2026, full-size SDXL Base all-component tests on the RTX 5080 Laptop GPU (16,303 MiB reported VRAM) used a synthetic 1024×1024 dataset, micro batch 1, bf16 forward, fp32 trainable weights, gradient checkpointing, activation offload, and disk AdamW. Both full fine-tuning and rank-16 LoRA failed with CUDA out of memory during the first fp32 VAE encode, before an optimizer step. At failure, the allocation requested 512 MiB with approximately 170 MiB free for full training and 116 MiB free for LoRA. These tests do not rule out other configurations or establish image quality.
- Reconstruction and fixed-prompt sample comparisons for VAE adaptation.
- Real checkpoint conversion and loading in the intended external SDXL application.
- Clean installation and first launch of the current release on a fresh Ubuntu 26.04.1 system.

GPU access depends on the execution environment and can be unavailable inside a restricted sandbox even when the host driver works. Model weights and training outputs remain outside the installer and source repository.
