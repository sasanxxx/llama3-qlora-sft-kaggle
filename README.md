# TuluTalk SFT with QLoRA — Kaggle Guide

## Project objective

This project demonstrates how supervised fine-tuning (SFT) can adapt a pretrained language model to respond more like an assistant. The notebook trains LoRA adapters on instruction–response examples from TuluTalk while keeping the base model weights frozen. QLoRA stores the base model weights in 4-bit form to reduce GPU memory requirements.

Students can configure the number of training examples, training steps, and checkpoint intervals; save checkpoints to Google Drive; resume after an interrupted session; and compare a simple response from the base model with one from the trained adapter. This notebook demonstrates SFT, not DPO.

## Requirements

- A Kaggle account with access to **GPU T4 x2**, Internet enabled, sufficient GPU quota, and enough storage in both Kaggle and Google Drive. Runtime depends on the hardware, model loading, dataset, network, and checkpoint frequency. Multiple checkpoints consume storage.
- Access to Hugging Face to download the model and dataset. Some model access or license requirements may require accepting a license and authenticating separately with Hugging Face. Users are responsible for complying with the model and dataset licenses.
- A Google Cloud project with the **Google Drive API** enabled and an OAuth client of type **TVs and Limited Input devices**. Configure the consent screen and audience in Google Auth Platform. If the app is in Testing mode, add each user's Google account as a test user. Organizational policies or Google restrictions may prevent access.
- Two Kaggle Secrets named `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`, enabled for the notebook. The Kaggle menu is generally **Add-ons → Secrets**, though its name may change. Do not paste these values, tokens, or verification codes into published code or chat. Clear notebook output containing an authorization code before sharing it.
- Import the notebook into Kaggle. All executable code is embedded in the notebook; uploading `train.py` and `helpers.py` separately is unnecessary. Google Drive access granted elsewhere is not automatically transferred to Kaggle: each user must authorize their own account in the notebook.

Google's official device authorization documentation: https://developers.google.com/identity/protocols/oauth2/limited-input-device

## Google Drive setup: create and add the Kaggle Secrets

This is a one-time setup for each student. You will create a Google Cloud OAuth client, then save its **Client ID** and **Client secret** as two Kaggle Secrets. These are not your Google password and are not the temporary verification code shown by the notebook. Use your own Google Cloud project, Google account, and Kaggle account; do not share credentials with classmates.

### 1. Create or select a Google Cloud project

1. Sign in at [Google Cloud Console](https://console.cloud.google.com/) with the Google account you will use for Drive.
2. At the top of the page, open the **project selector**. Choose an existing project, or click **New Project**, give it a name such as `TuluTalk-Student`, and click **Create**.
3. Make sure that the new project is selected at the top of the console. All following Google Cloud steps must use this same project.

### 2. Enable the Google Drive API

1. With your project selected, open the [Google Drive API page](https://console.cloud.google.com/apis/library/drive.googleapis.com).
2. Click **Enable**. If the page says **Manage**, the API is already enabled.
3. If the console asks you to select a project, choose the one from step 1. Account or organization policies may restrict these actions.

### 3. Configure the OAuth consent screen and test user

1. Open [Google Auth Platform](https://console.cloud.google.com/auth/overview) for the same project. If prompted, click **Get Started**.
2. Under **App information**, enter an app name such as `TuluTalk Student` and choose a user support email. Click **Next**.
3. Under **Audience**, choose **External** for a personal Google account; an organization may offer **Internal** subject to its policies. Click **Next**.
4. Enter a contact email, review the policy, agree if appropriate, and finish with **Create**. If the app is already configured, review its **Branding** and **Audience** pages instead.
5. For an External app in **Testing**, open **Audience** → **Test users** → **Add users**. Enter the email address of the Google account whose Drive you will authorize, then **Save**. This can be the same account that created the project. Do not publish the app merely to run this exercise.
6. Open **Data Access** → **Add or Remove Scopes**. Add and save the following Drive scope, using the filter/search or manual entry if available:

   ```text
   https://www.googleapis.com/auth/drive.file
   ```

   This permission applies to files created by or explicitly made available to the app, not the entire Google Drive. The notebook accesses Drive through the API; it does not mount the full Drive as a folder.

### 4. Create the OAuth client

1. Open [Google Auth Platform → Clients](https://console.cloud.google.com/auth/clients) in the same project.
2. Click **Create Client** (or **Create OAuth client**).
3. For **Application type**, select **TVs and Limited Input devices**. Do **not** choose Web application or Desktop app for this notebook's device authorization flow.
4. Enter a name such as `TuluTalk Kaggle Device Client` and click **Create**.
5. Copy the resulting **Client ID** and **Client secret**. If the dialog is closed, open the client details from the Clients list; a downloaded client JSON may also contain these values. Keep them private and do not upload the JSON or paste these values into a notebook cell.

### 5. Store and attach the two secrets in Kaggle

1. Go to [Kaggle](https://www.kaggle.com/), sign in, and open the imported `TuluTalk_Kaggle_SFT.ipynb` in the notebook editor.
2. Open **Add-ons → Secrets**. Create two entries using the exact labels below; paste each corresponding value from step 4:

   | Kaggle secret label | Value to paste |
   | --- | --- |
   | `GOOGLE_CLIENT_ID` | Google OAuth **Client ID** |
   | `GOOGLE_CLIENT_SECRET` | Google OAuth **Client secret** |

3. Save the entries, then enable/attach **both** secrets to the current notebook using the switches or checkboxes in the Secrets dialog. Creating a secret in your account is not necessarily the same as attaching it to this notebook.
4. Close the dialog. The notebook reads the secrets itself; no additional code is needed. Do not print secrets or paste them into chat, screenshots, shared files, or code cells.

### 6. Authorize Drive in the notebook

1. In Kaggle notebook settings, enable **Internet** and select **GPU T4 x2**. Run the notebook cells in order, including installation and settings.
2. Run **Connect to Google Drive**. Its output displays a Google verification URL and a short, temporary user code. These are generated at runtime; they are not the Client ID or Client secret.
3. Open the displayed URL in your browser, enter the displayed code exactly, and sign in with the same Google account you added under **Test users**. Check the app name and requested permission, and approve only if you recognize and trust them.
4. Return to Kaggle and wait for `Google Drive connected for this session.` If the code expires, rerun the connection cell for a new one. Repeat authorization in a new session. Clear authorization output before sharing the notebook.
5. Continue to the project-preparation and training cells. A successful connection alone does not confirm a backup: look for `DRIVE BACKUP VERIFIED` after a checkpoint upload.

### Troubleshooting and security

- **Secret not found:** check both labels for spelling and uppercase letters, and ensure both entries are attached to the current notebook. Restart the session if needed.
- **Access blocked / user not allowed:** verify that the correct Google Cloud project and account were used, the app is in Testing, and that account is listed under **Test users**. Organization policies can also block access.
- **API disabled / permission error:** enable Google Drive API in the same project as the OAuth client; confirm `drive.file` under Data Access and review the permission requested by the notebook. Console labels may change.
- **Invalid client:** verify that the ID and secret come from the same OAuth client and that its application type is **TVs and Limited Input devices**. Do not replace or reveal them while troubleshooting.
- **App is not verified:** a personal testing app may show a warning. Confirm the project, app name, and requested permission; do not approve an unfamiliar app. Testing limits and organizational restrictions can apply.
- **Resume:** reuse the same Google account and OAuth client, the original `RUN_ID`, and fixed run settings. A different account or client may be unable to access the backup. A fresh session requires authorization again.

References: [Google: enable APIs](https://developers.google.com/workspace/guides/enable-apis), [Google: configure OAuth consent](https://developers.google.com/workspace/guides/configure-oauth-consent), [Google: device authorization](https://developers.google.com/identity/protocols/oauth2/limited-input-device), [Kaggle: User Secrets](https://www.kaggle.com/discussions/product-feedback/114053).

## Start a new run

1. Import `TuluTalk_Kaggle_SFT.ipynb` into Kaggle. Enable **GPU T4 x2** and **Internet** in the notebook settings.
2. Run the installation cell. In a fresh session the packages must be installed again. If the environment requires a restart, restart and run the cells from the beginning.
3. In the settings cell, set `MODE = "new"` and choose a unique `RUN_ID`. For example:

   ```python
   TRAIN_SAMPLES = 256
   SCHEDULE_STEPS = 100
   STOP_AT_STEP = 10
   SAVE_EVERY = 10
   ```

   To use 4,096 training examples, set `TRAIN_SAMPLES = 4096` at the beginning of a new run.
4. Open the displayed Google verification URL in your own browser, enter the displayed code, and approve the requested `drive.file` permission. This scope is limited to files created or made available to the app; it is not a full Drive mount.
5. Run the remaining cells in order. Before training begins, `project.zip` is uploaded to a Drive folder named after the run and its checksum is verified. After each training segment, check for `DRIVE BACKUP VERIFIED`. A local checkpoint alone does not confirm a successful upload.
6. The final cell compares a base-model answer with the adapter's answer to one question. Validation examples are saved, but this notebook does not calculate validation loss or perform a comprehensive evaluation.

## Stop and resume

- After a run reaches step 10, set `MODE = "resume"` and, for example, `STOP_AT_STEP = 20`. Rerun the settings, code setup, project preparation, and training cells. After a session restart, rerun the installation and Google connection cells too.
- Keep the original fixed settings, `RUN_ID`, two-GPU setup, package versions, Google account, and OAuth client. The notebook stops if fixed settings or versions do not match. Do not run two sessions with the same `RUN_ID` concurrently.
- The stopping step does not have to be a multiple of the save interval: a checkpoint is also saved at the requested stopping point. For example, with `SAVE_EVERY = 10`, a run can go `0 → 10 → 15`, then resume `15 → 20 → 30`.
- `SCHEDULE_STEPS` is the planned maximum for the run. Set it when creating the run; increase only `STOP_AT_STEP` when resuming, without exceeding that maximum. Changing the schedule or sample count for an existing resume is not supported. Use a new `RUN_ID` for a new configuration. The scheduler is constant after warm-up.
- If the session is interrupted during training or upload, the latest **verified Drive backup** is the recovery point; work since that backup may be lost. If incomplete local files block recovery, restart the Kaggle session, reconnect Drive, and resume. If the failure occurs before `project.zip` is verified in Drive, choose a new `RUN_ID`.
- Checkpoints include the adapter and the optimizer, scheduler, scaler, and RNG states. File checks and checksums reduce the risk of unnoticed corruption, but do not guarantee exact continuation, hardware compatibility, or model quality. Load checkpoints only from trusted sources: some checkpoint files use Python/PyTorch serialization formats.

## Training notes

- `TRAIN_SAMPLES` is the number of selected training examples, not necessarily the number of unique examples the model will see. With an effective batch size of 8, 100 steps correspond to approximately 800 example presentations. A 4,096-example dataset will not be fully traversed in that budget.
- From each conversation, the notebook uses the first user message and first assistant response, plus an initial system message when present. Examples that are too long or have an incompatible token boundary are excluded rather than truncated. Duplicate user prompts are checked by normalized exact matching, not semantic similarity.
- Training loss is applied only to the assistant response and EOS token. Automatic selection does not guarantee high-quality examples or eliminate semantic overlap between training and validation data.
- Each training segment starts a fresh process and reloads the model. Very frequent backups increase loading and upload overhead. Recovery remains dependent on the session and external services.
- QLoRA does not make every calculation 4-bit: base weights use NF4; quantized-layer computation uses FP16; trainable LoRA parameters use FP32.

## Files in the package

- `TuluTalk_Kaggle_SFT.ipynb` — the main notebook to import into Kaggle; it contains the executable code.
- `train.py` — a readable copy of the training code for study and classroom discussion.
- `helpers.py` — a readable copy of the backup and integrity-checking helpers.
- `README.md` — this guide.

Editing the separate `train.py` or `helpers.py` files does **not** automatically modify the notebook. The notebook runs its own embedded copies.
