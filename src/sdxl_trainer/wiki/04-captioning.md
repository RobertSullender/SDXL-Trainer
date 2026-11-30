# Captioning and token limits

Every draft image has one TXT file containing its Description and Tags. Both sections must contain text before finalization. You can choose how to use them for each training run.

```text
**Description**
A blue shirt photographed in a studio.

**Tags**
Blue Shirt, Studio, Soft Lighting
```

## Write or generate a pair

Select an image and click **Description** or **Tags** to edit that section. You can type in either workflow. The header is written for you. Use Ctrl-click or Shift-click to select several images.

In **Generate:Description/Tags**, **Gen-Description** replaces Description, **Gen-Tags** replaces Tags, and **Gen-Both** requests each in turn. The pair is saved together when both requests succeed. Each request uses its own project prompt and the processed PNG. A failed or cancelled second request preserves that image's previous pair.

**Gen-Append** adds generated words to the visible section of each selected, unlocked image. It preserves the existing wording and appends as many whole words as fit, separated from the old text by a comma and space. An empty field receives the generated text directly. If no addition fits, the field keeps its current wording.

**Refine Description** or **Refine Tags** revises existing wording in the visible section using the finished crop. **Fill empty sections** generates whichever fields are missing across the entire unlocked draft. Under **Caption settings → Prompt preset**, choose Description or Tags to edit the corresponding generation and Refine prompts for that project.

Choose **Manual:Description/Tags** to edit several captions directly on the Dataset page. Select the Description or Tags tab, pick **Set caption**, **Prepend**, **Append**, **Fill empty** or **Clear**, then choose **Selected images** or **All draft images**. Enter the text to apply if the operation needs it, then click the button showing the action, section and image count. The operation skips locked images and applies only to the visible section.

After reviewing both fields, select **Lock Editing**. Each field needs some text. A few words are enough. Unlock the pair to make further edits.

## Why 77 tokens?

A native SDXL text window holds 75 content tokens and two model markers (beginning and end). Each body must fit both CLIP-L and CLIP-G. The section headings are file structure and use no training tokens. With the local Diffusers tokenizer pair ready, the editors show exact counts. They guard typing at the limit and shorten long pastes, imported bodies and generated text automatically. Prompt instructions sent to Qwen have their own context budget.

For imported TXT files, copy the exact heading lines from the example above, including the asterisks. Both headings are required even if one body is still empty. Wait for the CLIP counts before importing. A missing tokenizer pair or unusable TXT leaves both fields blank. You can still prepare the images.

Automatic shortening to 77 tokens needs no confirmation. A warning that Qwen stopped before finishing has a different cause. Check the image and edit or regenerate the affected section before finalizing. **Gen-Append** keeps existing unfinished-generation warnings.

## Choose sections for training

Open **Training → Training → Caption mode**. New projects start with **Description Only**.

| Training caption mode | Text supplied on an image visit |
| --- | --- |
| Description Only | One window containing the Description |
| Tags Only | One window containing the Tags |
| Alternate Description & Tags | Description on the first visit, Tags on the second, then repeat |
| Both Description & Tags (Separate Windows) | Two separate windows together, Description first |

All four choices use the same completed image and TXT pair. Alternate follows the image visit across epoch boundaries, accumulation and checkpoint resume. Both supplies 154 conditioning positions, one image loss and the Description's pooled CLIP-G summary. To compare modes, select the same finalized dataset for separate runs. [Training](05-training.md)
