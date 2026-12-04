<a id="top"></a>

# Running this repository on a Hyperstack GPU VM (clone, PuTTY, checks, results)

This guide is the step-by-step part. The runbook with the readiness checklist, pass criteria and troubleshooting is [HYPERSTACK.md](HYPERSTACK.md); the project overview is the [root README](../../README.md).

**Status:** nothing has been run on a GPU. The synthetic smoke test is prepared (`hyperstack/smoke_qlora.sh`) but the owner has decided **not** to run it. **Real-data training is not approved** (data residency, real-data transfer, Qwen revision SHA, dependency pins). Until it is, use `SKIP_DATA=1` for setup and checks: no `.env`, no Supabase access, no dataset on the VM.

## Contents

1. [1. Before you push this repository (on your machine)](#1-before-you-push-this-repository-on-your-machine)
2. [2. Create the VM and connect (Windows, PuTTY)](#2-create-the-vm-and-connect-windows-putty)
3. [3. On the VM: clone and check the clone](#3-on-the-vm-clone-and-check-the-clone)
4. [4. Set up and validate the GPU environment](#4-set-up-and-validate-the-gpu-environment)
5. [5. Next steps (only after the decisions above are made)](#5-next-steps-only-after-the-decisions-above-are-made)
6. [6. Collect results (PowerShell on your machine, PuTTY tools)](#6-collect-results-powershell-on-your-machine-putty-tools)
7. [7. Failure handling and deleting the VM](#7-failure-handling-and-deleting-the-vm)

Unfamiliar word? See the [glossary](../../README.md#17-glossary).

**The whole flow at a glance:**

```mermaid
sequenceDiagram
    participant Y as You with PuTTY
    participant V as GPU VM
    participant G as GitHub
    Y->>V: connect with the .ppk key on port 22
    V->>G: git clone with a deploy key or read-only token
    G-->>V: the repository
    Y->>V: SKIP_DATA=1 bash hyperstack/setup_vm.sh
    Y->>V: SKIP_DATA=1 bash hyperstack/check.sh --full
    V-->>Y: GPU, library and test results
    Note over Y,V: Stop here until training is approved, then delete the VM in the Hyperstack console
```

## 1. Before you push this repository (on your machine)
```bash
python check_repo_safety.py                 # expect: SAFE TO COMMIT
git status                                  # read the list; add named paths, not `git add .`
git diff --cached --stat                    # no .env, key, data, manifest or holdout file may appear
```
Keep the GitHub repository **private**. Commit and push only after you have checked it yourself.

[Back to top](#top)

## 2. Create the VM and connect (Windows, PuTTY)
1. In PuTTYgen, create a key pair. Paste the **public** key text into Hyperstack when you create the key pair or VM. Save the private key as a `.ppk` **outside** this repository (it is git-ignored, but never keep it in the folder).
2. VM: Ubuntu with the NVIDIA driver (CUDA 12.x), one Ampere-or-newer GPU with 16 GB or more, at least 15 GB free disk, inbound **port 22 only** (never open port 8000 in this stage).
3. PuTTY: Session > Host Name = the VM public IP (user `ubuntu` unless the console says otherwise); Connection > SSH > Auth > Credentials > private key = your `.ppk`. The first connection asks to trust the host key: compare it with the fingerprint Hyperstack shows if it offers one, then accept.

[Back to top](#top)

## 3. On the VM: clone and check the clone
Use a **deploy key or a read-only token** for the private repository, never a personal password, and never write a GitHub credential into the repository.
```bash
git clone https://github.com/emkays-codelabs/sentrix-llm-finetuning.git
cd sentrix-llm-finetuning
git status && git log -1 --oneline          # clean tree, the commit you pushed
python3 check_repo_safety.py                # expect: SAFE TO COMMIT (nothing forbidden arrived)
```

[Back to top](#top)

## 4. Set up and validate the GPU environment
```bash
SKIP_DATA=1 bash hyperstack/setup_vm.sh     # venv, CUDA torch, requirements.txt, caches public Qwen and tiny test weights; no data, no .env
SKIP_DATA=1 bash hyperstack/check.sh --full # GPU, CUDA, library versions, a 4-bit bitsandbytes layer, then the offline test suite
```
`check.sh` prints the installed versions, which are the evidence for the dependency pins. Stop on any failure (section 7).

[Back to top](#top)

## 5. Next steps (only after the decisions above are made)
- **Optional synthetic smoke test:** `bash hyperstack/smoke_qlora.sh` (30-step QLoRA run on generated synthetic data, writes `output/smoke_*` and `output/smoke-qlora-<time>/`). Not requested.
- **Real run:** `bash hyperstack/train.sh --method qlora` and nothing else (all other values are the frozen defaults). It needs the real-data approvals, `.env` with the Supabase values and the dataset manifest on the VM. Not approved.

[Back to top](#top)

## 6. Collect results (PowerShell on your machine, PuTTY tools)
```powershell
$KEY = "C:\path\to\your-key.ppk"; $VM = "ubuntu@<vm public ip>"
mkdir results
pscp -i $KEY -r "${VM}:/home/ubuntu/sentrix-llm-finetuning/output/*" results\
```
Check the files for credentials or real data before sharing them. Never commit `output/`.

[Back to top](#top)

## 7. Failure handling and deleting the VM
- Setup or a check fails: copy the logs, then **stop or delete the VM before debugging offline**; a running VM bills.
- No GPU or no 4-bit support: stop; QLoRA has no CPU fallback.
- Out of memory at batch 16: do not change the frozen settings on your own (the runbook's fallback `--batch-size 8 --grad-accum 2` needs approval).
- When the stage is finished, delete the VM in the Hyperstack console (or hibernate it if you will resume) and confirm that no volume keeps billing.

[Back to top](#top)
