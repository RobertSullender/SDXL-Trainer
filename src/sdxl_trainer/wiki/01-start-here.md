# Start here

SDXL-Trainer keeps your dataset preparation, captions, training, and model outputs on your computer. It does not require an account. This wiki is bundled inside the application and works offline.

## Your first project

1. Open **Models & runtime**. Either select existing local model files or use the explicit download controls. Set your local training Python runtime and inspect it.
2. In **Models & runtime → Local runtime**, select the shared Diffusers SDXL base model and its file variant, then click **Save settings**. The model's two tokenizers provide the exact counts used by the caption editor and finalization. You can choose a different model for the open project under **Training → Files**.
3. In **Models & runtime → Shared caption paths**, select the Qwen GGUF and its matching vision projector (mmproj). The installed application includes a llama.cpp server. Click **Save shared caption paths** to use these selections for new projects.
4. In **Dataset**, create a project and import files or a folder. To bring in a caption, give the image a matching UTF-8 TXT with `**Description**` and `**Tags**` on their own lines. The app loads the selected SDXL model’s tokenizers even for an empty project. You can start importing while they load. Approve the crops or turn off **Review crops before import** for automatic bucket fitting. Use **Resume crops…** to continue a saved review.
5. Select **Description** or **Tags** to type in that field. **Gen-Both** generates a fresh pair for the selected images. To preserve imported wording and complete just the gaps throughout the draft, choose **Fill empty sections**. **Manual:Description/Tags** offers inline bulk edits for the visible section. [Captioning and token limits](04-captioning.md)
6. Click **Finalize dataset**. The app creates a dataset folder for each occupied resolution bucket under `finalized/Dataset-1`, such as `Photo-Realistic:1024X1024`. Finalizing again creates the next numbered revision.
7. The first bucket is selected automatically. Open **Training → Files → Choose project dataset…** to select another bucket or **Dataset-N / All aspect ratios** for all the buckets in that revision. Review the run folder and training settings, check the configuration, and start a short first run. Use **Save training settings** to store the Training form with the open project.
8. After a LoRA run completes, use `adapters/lora_comfyui.safetensors` in Artificial-It or ComfyUI, or `adapters/lora_diffusers.safetensors` in Diffusers. To use the complete model, load the Diffusers pipeline or create a combined checkpoint from **Checkpoint export**. [Checkpoints and export](07-checkpoints-and-export.md)

After both fields contain text, **Lock Editing** protects the pair from typing, generation and bulk edits. If a section exceeds 77 tokens, you can approve shortening that section or cancel to keep editing. Unlock the pair before editing or re-cropping.

Use **Re-crop Image** in the upper-right corner of the image preview to correct the pixels. The numbered draft caption keeps your Description and Tags, even if the source TXT has changed. Review the wording against the new crop.

To remove a project completely, open it and choose **Fully purge project…**. The confirmation shows what will be deleted and asks you to type the project name. This permanently removes the project folder, including datasets, project-contained runs, and logs. Original images and model downloads stored outside the project are preserved. See [Dataset preparation](03-dataset-preparation.md) for details.

## What is tested

See the release validation record for the checks run with local Qt, tokenizers, datasets and training workers.

Joint VAE adaptation is experimental. Full fine-tuning may exceed your 16 GB GPU or 32 GB system RAM. A memory estimate is not a measured guarantee.

Continue with [Models and runtime](02-models-and-runtime.md), [Dataset preparation](03-dataset-preparation.md), or [Training](05-training.md).
