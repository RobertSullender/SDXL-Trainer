# Dataset preparation

## A working copy, never your originals

Click **New project** and enter a readable name, such as `Portrait study`. The app creates `~/SDXL-Trainer/projects/Portrait study` by default. The suggested name is `New project`, with a short number only if needed; project names never receive a generated hash. You can change the parent folder under **Models & runtime → Local runtime → Projects folder**.

Use **Open project** to choose an existing project. Import individual files or an entire folder using the app's matching dark file browser. The file picker opens in icon view with image thumbnails. Changing folders clears the previous file selection. Use the details view when you need file sizes or dates.

The folder picker's **Folder thumbnails** panel lets you scroll through all supported images directly inside the current folder or the highlighted subfolder. Thumbnails load locally as you scroll. Select the folder in the directory list to import it. Enable **Include subfolders** for recursive imports.

Every imported image is copied through a processing pipeline. EXIF orientation is applied. A valid embedded color profile is converted to sRGB before it is removed. Transparency is composited against the chosen fill color. A new RGB PNG is written from pixels alone: EXIF, GPS, text fields, and other source metadata are not carried over.

The original file remains untouched. A damaged image or invalid color profile causes an error rather than a silently changed color conversion. Keep your originals as your archival source.

Working files are named `Img-1.png`, `Img-2.png`, and so on. Captions use matching names such as `Img-1.txt`. Further imports continue the numbering.

To remove images from the draft, select one or more entries and choose **Remove selected…**, then confirm. Their prepared PNGs, draft captions, and project entries are removed together. The app renumbers the remaining pairs in their existing order, beginning at `Img-1`, and the next import takes the next consecutive number. In a consecutively numbered draft, removing `Img-515.png` makes the next pair `Img-515.png` and `Img-515.txt`. Gaps from earlier versions close the next time you remove a draft image. Originals and finalized exports keep their existing filenames. Finalize again to create a new snapshot reflecting the current draft.

## Resolution buckets

The closest supported aspect ratio is selected using the distance between aspect ratios on a logarithmic scale. This treats portrait and landscape symmetrically. The buckets have dimensions divisible by 64 and stay near SDXL's native one-megapixel area, from 512×2048 through 1024×1024 to 2048×512.

**Crop to fill** scales the image and center-crops excess pixels. It is the default. **Pad to fit** keeps the whole input to the bucket fit, including the entire retained crop if you set one, and fills the remaining space with your chosen color. There is no AI-generated fill. Upscaling a small image cannot recover missing detail.

**Allow upscaling** is checked by default. Clear it before importing files or folders to exclude images that need pixel enlargement for the selected fit. Use the oriented image dimensions for automatic imports or the retained crop dimensions in the reviewer. **Crop to fill** needs enlargement if either dimension is smaller than the bucket. **Pad to fit** needs enlargement if both dimensions are smaller. The automatic import summary reports the skipped count.

Captioning and training use the processed image shown in the draft preview, with its crop and orientation fixed at import. Fit and color changes apply to new imports. To use a different crop for an existing draft item, remove that item and import its original again.

Select an image, then click its preview to open the larger viewer. The preview's border turns purple on hover. Press **Left** or **Right**, or click **Previous** or **Next**, to browse the imported images in draft order. The position indicator shows where you are, and navigation stops at the first and last images. Press **Esc** or click **Close** to select the last image you viewed. The cursor moves to the end of its caption, ready for typing. If the current image could not be opened, the last readable image is selected.

The viewer fits the image to the window when it opens. Select **Actual size** to view it at 100%. Use the scrollbars, **Up** and **Down**, or **Shift+Left** and **Shift+Right** to pan around an image.

## Review crops before import

Enable **Review crops before import** on the **Dataset** page, then choose **Import files…** or **Import folder…**. Leave the checkbox off for automatic imports. In the review window, drag the crop rectangle. The retained area stays in full color and the discarded area is dimmed. Use the **Width** and **Height** arrows for one-pixel adjustments. **Reset crop** restores the whole source image.

The final training preview shows the effect of your crop and the selected **Crop to fill** or **Pad to fit** setting. The app suggests the nearest supported bucket for the cropped shape. Choose another bucket in the dropdown when you want a particular training resolution. The crop can use individual source pixels. The final bucket follows the 64-pixel grid. If **Allow upscaling** is off, the reviewer flags crops that would need enlargement.

- Click **Approve image** after reviewing one image.
- Ctrl-click or Shift-click a subset with matching dimensions, then click **Apply crop and approve selected** to use the current crop and bucket choice for that subset. **Select matching size** selects the remaining pending images with the current size. Dimensions are measured after orientation, so `1920 × 1080` and `1080 × 1920` are separate groups. For sets with the same dimensions and different watermark positions, select and approve each subset separately.
- Skip images you want to leave out. Editing an approved image returns it to **Pending**. Once every image is approved or skipped and at least one is approved, click **Import approved images** to add the approved images to the draft. **Cancel** or **Esc** discards the review without adding images.

Crop and bucket choices apply to that import. If an approved source changes before import, review the file again before retrying. Imported images start with blank captions, which you can generate or edit based on the finished crop.

## Finalizing

Review each caption, then click **Finalize dataset**. The app groups the prepared images by their existing resolution and writes each occupied bucket as a separate dataset in the next numbered revision under `finalized`. A project called `Photo-Realistic` with portrait and square buckets would export these folders on its first finalization.

```text
finalized/Dataset-1/Photo-Realistic:832X1216/
finalized/Dataset-1/Photo-Realistic:1024X1024/
```

If the combined name exceeds the filesystem's filename limit, the app shortens the project portion and keeps the full resolution suffix.

Each bucket folder contains its PNGs, full TXT captions, and a `manifest.json`. Finalization verifies the prepared image hashes, checks that captions are filled and reviewed, and records exact counts and fingerprints from both local tokenizers. The manifest seals the files with hashes and records dimensions, crop conditioning, token counts, and tokenizer identity. Original source paths stay in the working project.

The first bucket is selected automatically. Under **Training → Files → Choose project dataset…**, select a specific bucket or **Dataset-N / All aspect ratios**. The all-aspect-ratios option reads every bucket's existing images, captions, and manifest from that revision, including earlier exports. To select it with **Browse…**, choose the revision folder, such as `finalized/Dataset-1`. For a single bucket, browse to its folder containing `manifest.json`. Older mixed-resolution exports are also valid training datasets.

Training verifies the selected dataset again. Editing an exported image or caption invalidates its hash. Make edits in the working project and finalize again to create `finalized/Dataset-2`, `Dataset-3`, and so on. The bucket folders in each revision together capture the working dataset at the time of export. To resume a run, select the same revision and the same scope, either its individual bucket or all its aspect ratios.

## Fully purge a project

Open the project, then choose **Fully purge project…**. The app shows the exact project folder and asks you to type its name before permanently removing it. The project folder includes working images and captions, all its finalized dataset versions, project-contained training runs and checkpoints, and project logs. The displayed training log is cleared too. This deletion cannot be undone.

Files outside the project folder, including original images and shared model downloads in their usual locations, are preserved. Anything you put *inside* the project folder is deleted with it. Older training outputs, snapshots, or exports saved outside the project are not tracked or removed; manage those separately. Move or back up any project contents you want to keep before purging.

See [Captioning](04-captioning.md) and [Training](05-training.md).
