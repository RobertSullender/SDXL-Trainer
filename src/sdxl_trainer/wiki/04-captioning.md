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

**Gen-Append** adds generated words to the visible section of each selected, unlocked image. A comma and space separate the existing wording from the addition. An empty field receives the generated text directly.

**Refine Description** or **Refine Tags** revises existing wording in the visible section using the finished crop. **Fill Empty Sections** generates whichever fields are missing across the entire unlocked draft. Under **Caption settings → Prompt preset**, choose Description or Tags to edit the corresponding generation and Refine prompts for that project.

The Description preset asks for concise visible details in sentences. The Tags preset asks for comma-separated terms. For example, the same studio photo could use “A blue ceramic mug sits on a wooden table in soft window light.” for Description and “Blue Mug, Ceramic, Wooden Table, Soft Window Light” for Tags. Refine starts from the existing section text and the prepared image. Review its output before locking the caption.

Open a project to edit these presets. **Reset System Prompt** and **Reset User Prompt** restore the selected preset’s generation instructions. The Refine reset buttons restore its refinement instructions. **Reset All Caption Settings** restores both presets and the generation controls, including 77-token trimming, while retaining the selected model, projector and server paths. **Save Caption Settings** saves the form to the open project.

## Manual edits and suggestions

Click the main Description or Tags field to edit the current image. **Typing Suggestions** offers saved tags and phrases from this project in the main editors and the Manual bulk field. Type “soft l” to reuse “Soft lighting” from another image. Use **Alt+Up** or **Alt+Down** to choose a suggestion, **Tab** to insert it and **Esc** to dismiss the list. Up and Down move the caret through the caption’s lines. You can turn suggestions off on the Dataset page.

To edit several images, Ctrl-click or Shift-click them in the draft and switch to **Manual:Description/Tags**. Each tab has its own lower text box, so you can switch tabs and come back to an unfinished bulk edit. **Append** is the default. **Prepend** inserts at the beginning. **Fill empty** writes only to blank fields. **Clear** asks for confirmation every time. The Apply button shows the action, section and eligible count. After a successful application, the active lower text box clears.

## Editing beyond 77 tokens

The counter shows the current section’s exact length on CLIP-L and CLIP-G. It turns red when either count exceeds 77. You can keep typing, pasting, deleting, switching images and saving the draft while over the limit. Paired captions are imported in full.

Choose **Trim:Description/Tags** to shorten overlong sections on the selected unlocked images. Each section has room for 75 content tokens plus its beginning and end markers. Headings are excluded from the count. **Lock Editing** requires both fields to contain text. If a selected caption is too long, you can approve shortening before locking, or cancel and keep editing. Finalization checks both fields on every image.

**Caption settings → Trim generated captions to 77 tokens** applies to generation, Refine and Fill Empty Sections. With this option on, Gen-Append adds only wording that fits alongside the existing text. If no words fit, it keeps the original field. New projects enable automatic trimming. Existing projects retain their saved choice, and projects from 0.1.57 without a saved choice keep full generated text until you enable it.

| Dataset shortcut | Action |
| --- | --- |
| Ctrl+T | Trim Description and Tags for the selected unlocked images |
| Ctrl+L | Lock editing for the selection |
| Ctrl+U | Unlock editing for the selection |
| Alt+D | Focus Description |
| Alt+T | Focus Tags |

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
