# TuluTalk SFT with QLoRA — Kaggle Guide

## Project objective

This project demonstrates how supervised fine-tuning (SFT) can adapt a pretrained language model to respond more like an assistant.

The notebook trains LoRA adapters on instruction–response examples from TuluTalk while keeping the base model weights frozen. QLoRA loads the base model weights in 4-bit form to reduce GPU memory requirements.

You can configure the number of training examples, training steps, and checkpoint intervals; save checkpoints to Google Drive; resume after an interrupted session; and compare a response from the base model with a response from the trained adapter.

This notebook demonstrates **SFT**, not DPO.

## Requirements

- A Kaggle account with access to **GPU T4 x2**, Internet enabled, sufficient GPU quota, and enough storage in Kaggle and Google Drive.
- Access to Hugging Face to download the model and dataset. Check and comply with their respective access requirements and licenses.
- A Google Cloud project with the **Google Drive API** enabled.
- A Google OAuth client of type **TVs and Limited Input devices**.
- Two Kaggle Secrets named `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`, attached to the notebook.

The notebook contains all executable training and backup code. You do **not** need to upload separate `train.py` or `helpers.py` files.

## Google Drive setup

Each user should create their own Google Cloud project and credentials. Google Drive access granted elsewhere is not automatically transferred to Kaggle.

### 1. Create or select a Google Cloud project

1. Sign in to [Google Cloud Console](https://console.cloud.google.com/).
2. Open the project selector at the top of the page.
3. Select an existing project or click **New Project** and create one.
4. Make sure the same project is selected for all following Google Cloud steps.

### 2. Enable the Google Drive API

1. Open the [Google Drive API page](https://console.cloud.google.com/apis/library/drive.googleapis.com).
2. Select your project if prompted.
3. Click **Enable**. If the page says **Manage**, the API is already enabled.

### 3. Configure the consent screen

1. Open [Google Auth Platform](https://console.cloud.google.com/auth/overview).
2. If prompted, click **Get Started** and complete the app information and contact details.
3. For a personal Google account, select **External** as the audience.
4. If the app is in **Testing** mode, open **Audience → Test users → Add users** and add the Google account you will use for Drive.
5. Under **Data Access**, add the following scope if required:

   ```text
   https://www.googleapis.com/auth/drive.file
   ```

This scope is limited to files created by or explicitly made available to the app. The notebook accesses Drive through the API; it does not mount the entire Drive as a folder.

### 4. Create the OAuth client

1. Open [Google Auth Platform → Clients](https://console.cloud.google.com/auth/clients).
2. Click **Create Client**.
3. Select **TVs and Limited Input devices** as the application type.
4. Name the client and click **Create**.
5. Copy the resulting **Client ID** and **Client secret**.

Keep these values private. Do not paste them into notebook cells or publish them.

### 5. Add the credentials to Kaggle

1. Open `TuluTalk_Kaggle_SFT.ipynb` in the Kaggle notebook editor.
2. Open **Add-ons → Secrets**.
3. Create and attach these two secrets:

   | Kaggle Secret label | Value |
   | --- | --- |
   | `GOOGLE_CLIENT_ID` | Your Google OAuth Client ID |
   | `GOOGLE_CLIENT_SECRET` | Your Google OAuth Client secret |

4. Make sure both secrets are enabled for the current notebook.

### 6. Connect to Drive

1. Enable **Internet** and select **GPU T4 x2** in the Kaggle notebook settings.
2. Run the notebook cells in order.
3. When the Google Drive connection cell displays a URL and a temporary code, open the URL in your browser and enter the code.
4. Sign in with the Google account added as a test user, review the requested permission, and approve it if you trust the app.
5. Return to Kaggle and wait for:

   ```text
   Google Drive connected for this session.
   ```

If the code expires, rerun the connection cell to obtain a new one. You need to authorize again in a new session.

Do not share your credentials, tokens, or verification codes. Clear sensitive notebook outputs before publishing or sharing a notebook.

## Start a new run

1. Import `TuluTalk_Kaggle_SFT.ipynb` into Kaggle.
2. Enable **GPU T4 x2** and **Internet**.
3. Run the installation cell. The notebook uses PyTorch and CUDA from the Kaggle environment.
4. In the settings cell, select `MODE = "new"` and choose a unique `RUN_ID`. For example:

   ```python
   MODE = "new"
   RUN_ID = "tulutalk_class_001"
   TRAIN_SAMPLES = 256
   EVAL_SAMPLES = 32
   SCHEDULE_STEPS = 100
   STOP_AT_STEP = 10
   SAVE_EVERY = 10
   ```

5. Connect to Google Drive and run the remaining cells in order.
6. The project files are prepared and backed up to Drive before training.
7. After each training segment, look for:

   ```text
   DRIVE BACKUP VERIFIED
   ```

A local checkpoint alone does not confirm a successful Drive backup.

The message `you may need to restart the kernel` after `%pip install` is a general notice. It does not by itself mean that a restart is required. Check the installation output for errors before continuing.

## Stop and resume

After a run reaches step 10, you can continue it by changing the settings to:

```python
MODE = "resume"
STOP_AT_STEP = 100
```

Keep the original `RUN_ID` and all fixed settings unchanged. In particular, do not change `TRAIN_SAMPLES`, `SCHEDULE_STEPS`, or `SAVE_EVERY` when resuming an existing run.

- Use the same Google account and OAuth client so that the app can access the run's files.
- Keep the same two-GPU setup and compatible package versions.
- Do not run two sessions with the same `RUN_ID` at the same time.
- `STOP_AT_STEP` may be increased, but it must not exceed `SCHEDULE_STEPS`.
- After a fresh session starts, install the packages and authorize Google Drive again before resuming.

The latest **verified Drive backup** is the recovery point. If a session is interrupted during training or upload, work after that backup may be lost.

If you want to change fixed settings, such as the number of training samples or the checkpoint interval, start a **new run** with a new `RUN_ID`.

## Main settings

| Setting | Purpose |
| --- | --- |
| `RUN_ID` | Identifies the run and names its Google Drive folder |
| `TRAIN_SAMPLES` | Number of selected training examples |
| `EVAL_SAMPLES` | Number of held-out examples |
| `SCHEDULE_STEPS` | Planned maximum number of training steps |
| `STOP_AT_STEP` | Step at which the current execution should stop |
| `SAVE_EVERY` | Number of steps between checkpoint backups |
| `MAX_LENGTH` | Maximum token length for the prompt and response |
| `LEARNING_RATE` | Learning rate used during training |
| `LORA_R` | LoRA adapter rank |
| `LORA_ALPHA` | LoRA scaling parameter |
| `LORA_DROPOUT` | Dropout applied to LoRA adapters |

With two GPUs, `BATCH_PER_GPU = 1`, and `GRADIENT_ACCUMULATION = 4`, the effective batch size is 8.

The number of selected training examples is not necessarily the number of unique examples seen during a run. For example, 100 steps with an effective batch size of 8 correspond to approximately 800 example presentations.

## Model and dataset

- **Base model:** [`unsloth/llama-3-8B`](https://huggingface.co/unsloth/llama-3-8B)
- **Dataset:** [`aladinDJ/tulutalk-annotated`](https://huggingface.co/datasets/aladinDJ/tulutalk-annotated)

The notebook pins specific model and dataset revisions.

From each conversation, the notebook uses the first user message and first assistant response, plus an initial system message when present. Examples that exceed the maximum length or have an incompatible token boundary are excluded rather than truncated.

Training loss is applied to the assistant response and the EOS token, not to the user prompt.

## Evaluation and limitations

The final cell compares the base model and the trained adapter on one question. This is a demonstration, not a comprehensive evaluation.

The notebook saves held-out evaluation examples, but it does **not** automatically calculate validation loss.

A generated answer may be incorrect, incomplete, or continue into a fabricated conversation. Training does not guarantee that the model will follow every instruction or stop correctly.

Each training segment starts a fresh process and reloads the model. Frequent backups therefore add overhead.

Checkpoint verification and checksums reduce the risk of unnoticed corruption, but they do not guarantee exact continuation, compatibility, or model quality. Only load checkpoints from trusted sources.

## Repository files

- `TuluTalk_Kaggle_SFT.ipynb` — the self-contained notebook to import into Kaggle. Its training and backup code is embedded in the notebook.
- `README.md` — this guide.

## Third-party licenses

The base model, dataset, and third-party libraries are subject to their own licenses and terms. Review those terms before using or redistributing them.

## References

- [Google: Enable Google Workspace APIs](https://developers.google.com/workspace/guides/enable-apis)
- [Google: Configure the OAuth consent screen](https://developers.google.com/workspace/guides/configure-oauth-consent)
- [Google: OAuth for limited-input devices](https://developers.google.com/identity/protocols/oauth2/limited-input-device)
- [Kaggle: User Secrets](https://www.kaggle.com/discussions/product-feedback/114053)
- [TuluTalk dataset](https://huggingface.co/datasets/aladinDJ/tulutalk-annotated)
- [Llama 3 8B model](https://huggingface.co/unsloth/llama-3-8B)
