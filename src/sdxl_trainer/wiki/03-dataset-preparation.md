# Dataset preparation

## A working copy, never your originals

Click **New Project** and enter a readable name, such as `Portrait study`. The app creates `~/SDXL-Trainer/projects/Portrait study` by default. The suggested name is `New project`, with a short number only if needed; project names never receive a generated hash. You can change the parent folder under **Models & runtime → Local runtime → Projects folder**.

Use **Open Project** to choose an existing project. Import individual files or an entire folder using the app's matching dark file browser. The file picker opens in icon view with image thumbnails. Changing folders clears the previous file selection. Use the details view when you need file sizes or dates.

The folder picker's **Folder thumbnails** panel lets you scroll through all supported images directly inside the current folder or the highlighted subfolder. Thumbnails load locally as you scroll. Select the folder in the directory list to import it. Enable **Include Sub-Folders** for recursive imports.

Import applies EXIF orientation and converts valid embedded color profiles to sRGB. Transparent areas in a new import use black with **Crop** and the chosen **Pad Color** with **Pad**. The app writes a fresh RGB PNG and strips source metadata, including GPS and text fields.

The original file remains untouched. A damaged image or invalid color profile causes an error rather than a silently changed color conversion. Keep your originals as your archival source.

Working files are named `Img-1.png`, `Img-2.png`, and so on. Captions use matching names such as `Img-1.txt`. Further imports continue the numbering.

For an image named `photo.jpg`, put its caption in a regular UTF-8 file named `photo.txt` in the same folder. Use the literal headings `**Description**` and `**Tags**`, each once on its own line, followed by its text. Both headings can be present even when one field still needs writing. [Example TXT](04-captioning.md)

With a local SDXL model selected, both file and folder import wait for its tokenizers before copying paired captions. Long sections retain their full wording in the draft. Edit them or approve shortening when locking before you finalize. A missing, unreadable or malformed TXT gives that image two blank fields. With no model selected, all images import with blank fields. Once you select a model, you can type into the draft or choose **Fill Empty Sections**.

If the selected model’s tokenizers fail to load during a paired import, the batch stops. Check the base model and training Python, then retry the import. For an approved crop batch, choose **Resume Crops** and **Import Approved Images** to reuse the saved crop decisions. [Troubleshooting](08-troubleshooting.md)

To remove images from the draft, select one or more entries and choose **Remove Image(s)**, then confirm. Their prepared PNGs, draft captions, and project entries are removed together. The app renumbers the remaining pairs in their existing order, beginning at `Img-1`, and the next import takes the next consecutive number. In a consecutively numbered draft, removing `Img-515.png` makes the next pair `Img-515.png` and `Img-515.txt`. Gaps from earlier versions close the next time you remove a draft image. Originals and finalized exports keep their existing filenames. Finalize again to create a new snapshot reflecting the current draft.

## Resolution buckets

The closest supported aspect ratio is selected using the distance between aspect ratios on a logarithmic scale. This treats portrait and landscape symmetrically. The buckets have dimensions divisible by 64 and stay near SDXL's native one-megapixel area, from 512×2048 through 1024×1024 to 2048×512.

Choose a **Method** in the import row. **Crop**, the default, scales the image and center-crops excess pixels. **Pad** fits the whole image or retained crop inside the bucket. Set **Pad Color** to fill any remaining space. The color field starts at `#000000`, dims in Crop mode, and restores your entered color when you switch back to Pad.

**Allow Up-Scaling** is checked by default. Clear it before importing files or folders to exclude images that need pixel enlargement for the selected fit. Use the oriented image dimensions for automatic imports or the retained crop dimensions in the reviewer. **Crop** needs enlargement if either dimension is smaller than the bucket. **Pad** needs enlargement if both dimensions are smaller. The automatic import summary reports the skipped count.

Captioning and training use the processed image shown in the draft preview. The **Method** and **Pad Color** settings apply to new imports. To correct an existing draft crop, use **Re-Crop Image(s)** as described below.

Select an image, then click its preview to open the larger viewer. The preview's border turns purple on hover. Press **Left** or **Right**, or click **Previous** or **Next**, to browse the imported images in draft order. The position indicator shows where you are, and navigation stops at the first and last images. Press **Esc** or click **Close** to select the last image you viewed. The cursor moves to the end of its caption; locked captions remain read-only until you uncheck **Lock Editing**. If the current image could not be opened, the last readable image is selected.

The viewer fits the image to the window when it opens. Select **Actual Size (100%)** to view it at 100%. Use the scrollbars, **Up** and **Down**, or **Shift+Left** and **Shift+Right** to pan around an image.

Finished captions can be protected with **Lock Editing** above the editor. Locks are saved per image, survive draft renumbering, and keep captioning or bulk edits from replacing the text. See [Captioning and token counts](04-captioning.md) for lock behavior.

## Review crops before import

**Review Crops** is on by default. Choose **Import Files** or **Import Folder**. Clear the checkbox for automatic imports. In the review window, drag the crop rectangle. The retained area stays in full color and the discarded area is dimmed. Use the **Width** and **Height** arrows for one-pixel adjustments. **Reset Crop** restores the whole source image.

The final training preview shows the effect of your crop and the selected **Crop** or **Pad** method. The app suggests the nearest supported bucket for the cropped shape. Choose another bucket in the dropdown when you want a particular training resolution. The crop can use individual source pixels. The final bucket follows the 64-pixel grid. If **Allow Up-Scaling** is off, the reviewer flags crops that would need enlargement.

- Click **Approve Image** after reviewing one image.
- Ctrl-click or Shift-click a subset with matching dimensions, then click **Apply Crop and Approve Selected** to use the current crop and bucket choice for that subset. **Select Matching Size** selects the remaining pending images with the current size. Dimensions are measured after orientation, so `1920 × 1080` and `1080 × 1920` are separate groups. For sets with the same dimensions and different watermark positions, select and approve each subset separately.
- Skip images you want to leave out. Editing an approved image returns it to **Pending**. Click **Import Approved Images** whenever at least one image is approved; the rest can remain pending. Finished images are added to the draft and removed from the remaining review list.

Matching captions are imported with the approved images. Generate captions for blank entries or refine imported text based on the finished crop.

### Save, close, and resume

Use **Save Progress** while working or **Save and Close** when taking a break. Review edits and decisions also autosave inside the project in `crop-review.json`. **Esc** or the window’s close control saves the current review before leaving. A save failure keeps the reviewer open so you can retry. Reopen the same project and choose **Resume Crops** to continue after an application restart. Saved progress refers to the original files; it does not make another image collection.

You can finish one set, import its approved images, and resume the remaining sets later. Importing does not require approving or skipping every image first. Imported entries stay out of the remaining list, and saved import markers prevent importing the same completed review item twice after an interruption.

If a source is missing or has changed since review, the app identifies it for another review rather than silently reusing its old approval. Keep originals available at their saved locations. After resolving a source problem, select that image and use **Reload Source** to read it again. Reloading resets only that image to its full-source crop, automatic bucket, and **Pending** status; other images retain their crop decisions.

### Inspect details and adjust the viewing background

Choose **Enlarge Crop** to open a larger interactive editor for the current image. Crop changes take effect in the same review immediately; there is no separate Apply step. **Show Final Preview** adds the final training preview beside the source when needed. Leave it off to give the source crop more room. **Esc** or **Close** leaves the enlarged editor and returns to the reviewer.

Use **Zoom** in the reviewer or enlarged editor to choose **Fit**, **150%**, **200%**, **400%**, or **Source pixels**. Fit shows the whole image. Source pixels uses the original image dimensions instead of fitting it to the available view. Detail views use the full-resolution original; use the scrollbars to pan. Zooming does not change the crop's source-pixel coordinates or the exported image.

The **Display backdrop** slider runs from black to white so light and dark image edges are easier to see. **Reset Backdrop** restores the default dark gray. The slider affects only the review window. To choose the color of the padding in the saved PNG, set **Pad Color** in the Dataset import row.

### Correct a crop already in the draft

Select one or more images in **Dataset** and click **Re-Crop Image(s)** in the upper-right corner of the preview. The reviewer lists the selected unlocked images by their draft filenames. Each opens with its own original image, saved crop, bucket, fit method and padding color. Adjust and approve the crops you want. For a batch, choose **Replace Approved Crops** and confirm the count. For one image, choose **Replace Draft Crop**. Pending and skipped images keep their previous crops. Cancel the review or the confirmation to discard the proposed replacements. The numbered draft keeps its current Description, Tags and any unfinished-generation warning, even if the source TXT was edited or removed. Review both sections against the new crop before finalizing.

If the original has moved or is missing, the app opens a file browser so you can locate it. If a recorded original has changed, confirm opening its current version for a new review. A located or changed source starts with the full image for review; the draft image is kept until you approve and confirm its replacement.

## Vision crop suggestions

In the crop reviewer, select source images and click **Suggest Watermark Crops** to ask the project’s Qwen vision model to propose trims. New projects use **Models & runtime → Shared caption paths**. Use **Caption settings** to select a different model for the open project. Ctrl-click or Shift-click a subset, or press Ctrl+A while the source list has focus to include the whole import. The model and projector load locally once for the batch and unload when it finishes or is cancelled. Each source image receives its own proposal, including when the selection contains different dimensions or orientations.

The model can adjust the left, top, right, or bottom edge. It is asked for the smallest necessary trim that excludes visible border watermarks or banners while preserving the intended subjects, composition and important details. If no clear trim is available, it can suggest keeping the whole image.

**Auto-Approve Suggestions** starts off. With it off, valid suggestions become **Pending** crops for you to inspect and approve. Enable it when you want valid proposals that satisfy **Allow Up-Scaling** to become **Approved** automatically. Errors and crops that need forbidden upscaling require review. Choose **Import Approved Images** whenever you want to add the currently approved sources; other sources can remain pending.

This feature is experimental. The model can miss a watermark or cut useful content, so inspect the source overlay and final training preview. Adjust a proposal with the crop controls and approve it, or select matching-size images and use **Apply Crop and Approve Selected** after reviewing the shared crop. **Cancel Suggestions** stops the running batch. A cancelled or failed batch keeps the crops and approvals from before that batch. **Esc** closes the reviewer after the model unloads.

The local tool accepts only crop coordinates for the image being processed. The application validates the rectangle and handles crop approval and import. Caption imports and vision requests use local files.

## Study Dataset

Open **Study Dataset** beside **Finalize Dataset** to inspect the current draft, including locked captions. The report is read-only and runs offline. Select **Show in Dataset** on a matching entry to return to its image in the editor. Press **Esc** instead to return to your previous selection.

### Resolution Buckets

The opening tab shows each occupied training resolution. The entry count and percentage tell you how often that resolution occurs in one full pass through all aspect ratios. The distinct image count tells you how many different prepared PNGs contribute those entries. For example, 400 entries from 100 distinct images account for 400 image presentations per full pass. Click a resolution to study its captions and copies, or choose **All buckets** to study the full draft.

**Micro-batches per full pass** uses the micro-batch size selected in Training. Each resolution forms its own batches, including its last partial batch. With nine square entries, three portrait entries and a micro-batch of four, the square bucket contributes three batches (4 + 4 + 1), and the portrait bucket contributes one (3). Gradient accumulation determines how many micro-batches go into an optimizer update.

### Caption Frequency

Look up an exact tag such as `warm lighting`, search for a whole-word phrase in Description, or browse recurring two- and three-word phrases. Matching ignores capitalization and extra whitespace. Choose a result to see the original wording highlighted alongside the corresponding images.

| Count | How to read it |
| --- | --- |
| Occurrences | Every match in the selected text. A phrase used twice in one description counts twice. |
| Matching entries | Each numbered image whose caption matches counts once. The percentage uses all entries in the selected scope, including incomplete entries. |
| Distinct prepared images | Several matching entries with the same prepared PNG count as one image here. |

Use the caption mode preview to see which text contributes. **Description Only** and **Tags Only** each use their own section. **Alternate** lets you inspect the Description and Tags passes individually. **Both** shows matches in each section and combined coverage. An entry that says `warm lighting` in its description and also uses that tag contributes one entry to combined coverage. Section headings are excluded. Missing required text and unreadable captions are flagged for review. These images still count toward the bucket totals.

### Image Copies

Set **Expected copies per image** to `4` if you intend to present each prepared image four times with different wording. A group of three is one copy short. A group of four with only three distinct descriptions has enough copies, but **Description Only** will repeat some wording. Compare the descriptions and tag lists side by side to decide whether the repetition serves your goal. In **Both**, the variant count uses complete Description and Tags pairs. In **Alternate**, it shows the smaller of the distinct Description and Tags counts, so a repeat in either pass is visible.

Groups use the fingerprint recorded for the prepared PNG. A different crop or a mirrored version produces a separate group when its prepared PNG differs. Singletons can appear in the count filters. A source image that was never imported has no draft entry to count.

## Finalizing

Review each caption, then click **Finalize Dataset**. The app groups the prepared images by their existing resolution and writes each occupied bucket as a separate dataset in the next numbered revision under `finalized`. A project called `Mountain-Posters` with portrait and square buckets would export these folders on its first finalization.

```text
finalized/Dataset-1/Mountain-Posters:832X1216/
finalized/Dataset-1/Mountain-Posters:1024X1024/
```

If the combined name exceeds the filesystem's filename limit, the app shortens the project portion and keeps the full resolution suffix.

Each bucket folder contains its PNGs, full TXT captions, and a `manifest.json`. Finalization checks the prepared image hashes and requires a nonempty Description and Tags for every image, each within 77 tokens on both SDXL tokenizers. Resolve unfinished-generation warnings first. You can leave finished captions unlocked. The manifest seals the files with hashes and records dimensions, crop conditioning, token counts, and tokenizer identity. Original source paths stay in the working project.

The first bucket is selected automatically. Under **Training → Files → Choose Project Dataset**, select a specific bucket or **Dataset-N / All aspect ratios**. The all-aspect-ratios option reads every bucket's existing images, captions, and manifest from that revision, including earlier exports. To select it with **Browse…**, choose the revision folder, such as `finalized/Dataset-1`. For a single bucket, browse to its folder containing `manifest.json`. Earlier exports remain on disk, but must pass the current strict format and tokenizer checks before training. To use an older Standard export, complete both sections in its working project and finalize a new revision.

Training verifies the selected dataset again. Editing an exported image or caption invalidates its hash. Make edits in the working project and finalize again to create `finalized/Dataset-2`, `Dataset-3`, and so on. The bucket folders in each revision together capture the working dataset at the time of export. To resume a run, select the same revision and the same scope, either its individual bucket or all its aspect ratios.

## Fully purge a project

Open the project, then choose **Fully Purge Project**. The app shows the exact project folder and asks you to type its name before permanently removing it. The project folder includes working images and captions, all its finalized dataset versions, project-contained training runs and checkpoints, and project logs. The displayed training log is cleared too. This deletion cannot be undone.

Files outside the project folder, including original images and shared model downloads in their usual locations, are preserved. Anything you put *inside* the project folder is deleted with it. Older training outputs, snapshots, or exports saved outside the project are not tracked or removed; manage those separately. Move or back up any project contents you want to keep before purging.

See [Captioning](04-captioning.md) and [Training](05-training.md).

## References

- [Qwen3.5-9B image and tool capabilities](https://huggingface.co/Qwen/Qwen3.5-9B)
- [Bundled llama.cpp function-calling documentation](https://github.com/ggml-org/llama.cpp/blob/8642541b255bfb5dc39cd351a178be09013a55d6/docs/function-calling.md)
