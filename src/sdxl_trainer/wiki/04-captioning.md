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

**Gen-Append** adds generated words to the visible section of each selected, unlocked image. A comma and space separate the existing wording from the full addition. An empty field receives the generated text directly.

**Refine Description** or **Refine Tags** revises existing wording in the visible section using the finished crop. **Fill empty sections** generates whichever fields are missing across the entire unlocked draft. Under **Caption settings → Prompt preset**, choose Description or Tags to edit the corresponding generation and Refine prompts for that project.

## Manual edits and suggestions

Click the main Description or Tags field to edit the current image. Suggestions come from saved tags, sentences and clauses in this project. For example, type “soft l” to reuse “Soft lighting” from another image. The main editors and the Manual bulk field share these suggestions. Use the arrow keys to choose a suggestion and **Tab** to insert it. Press **Esc** to dismiss the list. Accepted wording stays editable.

To edit several images, Ctrl-click or Shift-click them in the draft and switch to **Manual:Description/Tags**. Choose the Description or Tags tab. The lower text box applies to that section of the selected, unlocked images. **Append** is the default. **Prepend** inserts at the beginning. **Fill empty** writes only to blank fields. **Clear** asks for confirmation every time. The Apply button shows the action, section and eligible count. After a successful application, the lower text box clears.

## Editing beyond 77 tokens

The counter shows the current section’s exact length on CLIP-L and CLIP-G. It turns red when either count exceeds 77. You can keep typing, pasting, deleting, switching images and saving the draft while over the limit. Imported and generated text also retain their full wording.

When both fields contain text, choose **Lock Editing** to protect the pair. A pair that fits locks immediately. If either section is too long, approve shortening to keep the fitting prefix and lock the pair, or cancel to keep editing the full text. Only overlong sections are shortened. The limit for each training section is 75 content tokens plus the beginning and end markers. Headings do not count. Finalization checks both fields and requires them to fit, whether locked or unlocked.

For a paired TXT import, use the exact heading lines in the example above, including the asterisks. Select a local SDXL model to import the text with its tokenizers. A missing or malformed TXT, or importing without a model selected, leaves the draft fields blank.

If Qwen stops before finishing a response, review the available wording and edit or regenerate the affected section before finalizing. **Gen-Append** preserves existing unfinished-generation warnings.

## Choose sections for training

Open **Training → Training → Caption mode**. New projects start with **Description Only**.

| Training caption mode | Text supplied on an image visit |
| --- | --- |
| Description Only | One window containing the Description |
| Tags Only | One window containing the Tags |
| Alternate Description & Tags | Description on the first visit, Tags on the second, then repeat |
| Both Description & Tags (Separate Windows) | Two separate windows together, Description first |

All four choices use the same completed image and TXT pair. Alternate follows the image visit across epoch boundaries, accumulation and checkpoint resume. Both supplies 154 conditioning positions, one image loss and the Description's pooled CLIP-G summary. To compare modes, select the same finalized dataset for separate runs. [Training](05-training.md)
