# Dataset preparation

## A working copy, never your originals

Click **New project** and enter a readable name, such as `Portrait study`. The app creates `~/SDXL-Trainer/projects/Portrait study` by default. The suggested name is `New project`, with a short number only if needed; project names never receive a generated hash. You can change the parent folder under **Models & runtime → Local runtime → Projects folder**.

Use **Open project** to choose an existing project. Import individual files or an entire folder using the app's matching dark file browser. The file picker opens in icon view with image thumbnails. Changing folders clears the previous file selection. Use the details view when you need file sizes or dates.

The folder picker's **Folder thumbnails** panel lets you scroll through all supported images directly inside the current folder or the highlighted subfolder. Thumbnails load locally as you scroll. Select the folder in the directory list to import it. Enable **Include subfolders** for recursive imports.

Every imported image is copied through a processing pipeline. EXIF orientation is applied. A valid embedded color profile is converted to sRGB before it is removed. Transparency is composited against the chosen fill color. A new RGB PNG is written from pixels alone: EXIF, GPS, text fields, and other source metadata are not carried over.

The original file remains untouched. A damaged image or invalid color profile causes an error rather than a silently changed color conversion. Keep your originals as your archival source.

Working files are named `Img-1.png`, `Img-2.png`, and so on. Captions use matching names such as `Img-1.txt`. Further imports continue the numbering.

For an image named `photo.jpg`, put its caption in a regular UTF-8 file named `photo.txt` in the same folder. Use the literal headings `**Description**` and `**Tags**`, each once on its own line, followed by its text. Both headings can be present even when one field still needs writing. [Example TXT](04-captioning.md)

With a local SDXL model selected, both file and folder import wait for its tokenizers before copying paired captions. Long sections retain their full wording in the draft. Edit them or approve shortening when locking before you finalize. A missing, unreadable or malformed TXT gives that image two blank fields. With no model selected, all images import with blank fields. Once you select a model, you can type into the draft or choose **Fill empty sections**.

If the selected model’s tokenizers fail to load during a paired import, the batch stops. Check the base model and training Python, then retry the import. For an approved crop batch, choose **Resume crops…** and **Import approved images** to reuse the saved crop decisions. [Troubleshooting](08-troubleshooting.md)

To remove images from the draft, select one or more entries and choose **Remove Image**, then confirm. Their prepared PNGs, draft captions, and project entries are removed together. The app renumbers the remaining pairs in their existing order, beginning at `Img-1`, and the next import takes the next consecutive number. In a consecutively numbered draft, removing `Img-515.png` makes the next pair `Img-515.png` and `Img-515.txt`. Gaps from earlier versions close the next time you remove a draft image. Originals and finalized exports keep their existing filenames. Finalize again to create a new snapshot reflecting the current draft.

## Resolution buckets

The closest supported aspect ratio is selected using the distance between aspect ratios on a logarithmic scale. This treats portrait and landscape symmetrically. The buckets have dimensions divisible by 64 and stay near SDXL's native one-megapixel area, from 512×2048 through 1024×1024 to 2048×512.

**Crop to fill** scales the image and center-crops excess pixels. It is the default. **Pad to fit** keeps the whole input to the bucket fit, including the entire retained crop if you set one, and fills the remaining space with your chosen color. There is no AI-generated fill. Upscaling a small image cannot recover missing detail.

**Allow upscaling** is checked by default. Clear it before importing files or folders to exclude images that need pixel enlargement for the selected fit. Use the oriented image dimensions for automatic imports or the retained crop dimensions in the reviewer. **Crop to fill** needs enlargement if either dimension is smaller than the bucket. **Pad to fit** needs enlargement if both dimensions are smaller. The automatic import summary reports the skipped count.

Captioning and training use the processed image shown in the draft preview. Fit and fill-color changes apply to new imports. To correct an existing draft crop, use **Re-crop Image** as described below.

Select an image, then click its preview to open the larger viewer. The preview's border turns purple on hover. Press **Left** or **Right**, or click **Previous** or **Next**, to browse the imported images in draft order. The position indicator shows where you are, and navigation stops at the first and last images. Press **Esc** or click **Close** to select the last image you viewed. The cursor moves to the end of its caption; locked captions remain read-only until you uncheck **Lock Editing**. If the current image could not be opened, the last readable image is selected.

The viewer fits the image to the window when it opens. Select **Actual size** to view it at 100%. Use the scrollbars, **Up** and **Down**, or **Shift+Left** and **Shift+Right** to pan around an image.

Finished captions can be protected with **Lock Editing** beside the editor. Locks are saved per image, survive draft renumbering, and keep captioning or bulk edits from replacing the text. See [Captioning and token counts](04-captioning.md) for lock behavior.

## Review crops before import

**Review crops before import** is on by default. Choose **Import files…** or **Import folder…**. Clear the checkbox for automatic imports. In the review window, drag the crop rectangle. The retained area stays in full color and the discarded area is dimmed. Use the **Width** and **Height** arrows for one-pixel adjustments. **Reset crop** restores the whole source image.

The final training preview shows the effect of your crop and the selected **Crop to fill** or **Pad to fit** setting. The app suggests the nearest supported bucket for the cropped shape. Choose another bucket in the dropdown when you want a particular training resolution. The crop can use individual source pixels. The final bucket follows the 64-pixel grid. If **Allow upscaling** is off, the reviewer flags crops that would need enlargement.

- Click **Approve image** after reviewing one image.
- Ctrl-click or Shift-click a subset with matching dimensions, then click **Apply crop and approve selected** to use the current crop and bucket choice for that subset. **Select matching size** selects the remaining pending images with the current size. Dimensions are measured after orientation, so `1920 × 1080` and `1080 × 1920` are separate groups. For sets with the same dimensions and different watermark positions, select and approve each subset separately.
- Skip images you want to leave out. Editing an approved image returns it to **Pending**. Click **Import approved images** whenever at least one image is approved; the rest can remain pending. Finished images are added to the draft and removed from the remaining review list.

Matching captions are imported with the approved images. Generate captions for blank entries or refine imported text based on the finished crop.

### Save, close, and resume

Use **Save progress** while working or **Save and close** when taking a break. Review edits and decisions also autosave inside the project in `crop-review.json`. **Esc** or the window’s close control saves the current review before leaving. A save failure keeps the reviewer open so you can retry. Reopen the same project and choose **Resume crops…** to continue after an application restart. Saved progress refers to the original files; it does not make another image collection.

You can finish one set, import its approved images, and resume the remaining sets later. Importing does not require approving or skipping every image first. Imported entries stay out of the remaining list, and saved import markers prevent importing the same completed review item twice after an interruption.

If a source is missing or has changed since review, the app identifies it for another review rather than silently reusing its old approval. Keep originals available at their saved locations. After resolving a source problem, select that image and use **Reload source** to read it again. Reloading resets only that image to its full-source crop, automatic bucket, and **Pending** status; other images retain their crop decisions.

### Inspect details and adjust the viewing background

Choose **Enlarge crop…** to open a larger interactive editor for the current image. Crop changes take effect in the same review immediately; there is no separate Apply step. **Show final preview** adds the final training preview beside the source when needed. Leave it off to give the source crop more room. **Esc** or **Close** leaves the enlarged editor and returns to the reviewer.

Use **Zoom** in the reviewer or enlarged editor to choose **Fit**, **150%**, **200%**, **400%**, or **Source pixels**. Fit shows the whole image. Source pixels uses the original image dimensions instead of fitting it to the available view. Detail views use the full-resolution original; use the scrollbars to pan. Zooming does not change the crop's source-pixel coordinates or the exported image.

The **Display backdrop** slider runs from black to white so light and dark image edges are easier to see. **Reset backdrop** restores the default dark gray. This is a display setting: it does not recolor the image or change the **Fill color** used by **Pad to fit**.

### Correct a crop already in the draft

Select one image in **Dataset**, unlock it if needed, and click **Re-crop Image** in the upper-right corner of the preview. The app opens the original with its saved crop geometry when available. Adjust the crop and bucket, approve the image, choose **Replace draft crop**, and confirm. The numbered draft keeps its current Description, Tags and any unfinished-generation warning, even if the source TXT was edited or removed. Review both sections against the new crop before finalizing.

If the original has moved or is missing, the app opens a file browser so you can locate it. If a recorded original has changed, confirm opening its current version for a new review. A located or changed source starts with the full image for review; the draft image is kept until you approve and confirm its replacement.

## Vision crop suggestions

In the crop reviewer, select source images and click **Suggest watermark crops** to ask the Qwen vision model selected in **Caption settings** to propose trims. Ctrl-click or Shift-click a subset, or press Ctrl+A while the source list has focus to include the whole import. The model and projector load locally once for the batch and unload when it finishes or is cancelled. Each source image receives its own proposal, including when the selection contains different dimensions or orientations.

The model can adjust the left, top, right, or bottom edge. It is asked for the smallest necessary trim that excludes visible border watermarks or banners while preserving the intended subjects, composition and important details. If no clear trim is available, it can suggest keeping the whole image.

**Auto-approve suggestions** starts off. With it off, valid suggestions become **Pending** crops for you to inspect and approve. Enable it when you want valid proposals that satisfy **Allow upscaling** to become **Approved** automatically. Errors and crops that need forbidden upscaling require review. Choose **Import approved images** whenever you want to add the currently approved sources; other sources can remain pending.

This feature is experimental. The model can miss a watermark or cut useful content, so inspect the source overlay and final training preview. Adjust a proposal with the crop controls and approve it, or select matching-size images and use **Apply crop and approve selected** after reviewing the shared crop. **Cancel suggestions** stops the running batch. A cancelled or failed batch keeps the crops and approvals from before that batch. **Esc** closes the reviewer after the model unloads.

The local tool accepts only crop coordinates for the image being processed. The application validates the rectangle and handles crop approval and import. Caption imports and vision requests use local files.

## Finalizing

Review each caption, then click **Finalize dataset**. The app groups the prepared images by their existing resolution and writes each occupied bucket as a separate dataset in the next numbered revision under `finalized`. A project called `Photo-Realistic` with portrait and square buckets would export these folders on its first finalization.

```text
finalized/Dataset-1/Photo-Realistic:832X1216/
finalized/Dataset-1/Photo-Realistic:1024X1024/
```

If the combined name exceeds the filesystem's filename limit, the app shortens the project portion and keeps the full resolution suffix.

Each bucket folder contains its PNGs, full TXT captions, and a `manifest.json`. Finalization checks the prepared image hashes and requires a nonempty Description and Tags for every image, each within 77 tokens on both SDXL tokenizers. Resolve unfinished-generation warnings first. You can leave finished captions unlocked. The manifest seals the files with hashes and records dimensions, crop conditioning, token counts, and tokenizer identity. Original source paths stay in the working project.

The first bucket is selected automatically. Under **Training → Files → Choose project dataset…**, select a specific bucket or **Dataset-N / All aspect ratios**. The all-aspect-ratios option reads every bucket's existing images, captions, and manifest from that revision, including earlier exports. To select it with **Browse…**, choose the revision folder, such as `finalized/Dataset-1`. For a single bucket, browse to its folder containing `manifest.json`. Earlier exports remain on disk, but must pass the current strict format and tokenizer checks before training. To use an older Standard export, complete both sections in its working project and finalize a new revision.

Training verifies the selected dataset again. Editing an exported image or caption invalidates its hash. Make edits in the working project and finalize again to create `finalized/Dataset-2`, `Dataset-3`, and so on. The bucket folders in each revision together capture the working dataset at the time of export. To resume a run, select the same revision and the same scope, either its individual bucket or all its aspect ratios.

## Fully purge a project

Open the project, then choose **Fully purge project…**. The app shows the exact project folder and asks you to type its name before permanently removing it. The project folder includes working images and captions, all its finalized dataset versions, project-contained training runs and checkpoints, and project logs. The displayed training log is cleared too. This deletion cannot be undone.

Files outside the project folder, including original images and shared model downloads in their usual locations, are preserved. Anything you put *inside* the project folder is deleted with it. Older training outputs, snapshots, or exports saved outside the project are not tracked or removed; manage those separately. Move or back up any project contents you want to keep before purging.

See [Captioning](04-captioning.md) and [Training](05-training.md).

## References

- [Qwen3.5-9B image and tool capabilities](https://huggingface.co/Qwen/Qwen3.5-9B)
- [Bundled llama.cpp function-calling documentation](https://github.com/ggml-org/llama.cpp/blob/8642541b255bfb5dc39cd351a178be09013a55d6/docs/function-calling.md)
